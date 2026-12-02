use super::*;

impl Linter {
    // The class in `class`'s chain that defines `method`, if this file defines one.
    fn defining_class(&self, class: &str, method: &str) -> Option<String> {
        self.class_chain(class).into_iter().find(|c| {
            self.class_method_names
                .get(c)
                .is_some_and(|methods| methods.contains(method))
        })
    }

    // A `@staticmethod`/`@classmethod`, called through `class` or a subclass of the one defining it.
    pub(super) fn is_class_level_method(&self, class: &str, method: &str) -> bool {
        self.defining_class(class, method).is_some_and(|owner| {
            self.class_level_methods
                .contains(&(owner, method.to_string()))
        })
    }

    // `Class.method(instance, frame)`: an instance method called through its class, with the
    // instance as the first argument. The call as the bound method sees it, and its contract.
    pub(super) fn unbound_method_call(
        &self,
        call: &ast::ExprCall,
    ) -> Option<(ast::ExprCall, &call_contracts::FuncContract, &String)> {
        let Expr::Attribute(attr) = &*call.func else {
            return None;
        };
        let Expr::Name(class) = &*attr.value else {
            return None;
        };
        let (class, method) = (class.id.as_str(), attr.attr.as_str());
        if self.variables.contains_key(class)
            || call.arguments.args.is_empty()
            || self.is_class_level_method(class, method)
        {
            return None;
        }
        self.defining_class(class, method)?;
        let key = self.method_contract_key(class, method)?;
        let (contract, origin) = self.contracts.get(&key)?;
        let mut shifted = call.clone();
        shifted.arguments.args = shifted.arguments.args[1..].iter().cloned().collect();
        Some((shifted, contract, origin))
    }

    // An argument collected by an annotated `*args`/`**kwargs`: each must fit the schema.
    pub(super) fn check_star_argument(
        &self,
        star: &call_contracts::StarRequirement,
        argument: &Expr,
        origin: &str,
        at: (usize, usize),
        errors: &mut Vec<LintError>,
    ) {
        let label = match argument {
            Expr::Name(name) => name.id.to_string(),
            _ => "the frame".to_string(),
        };
        let fit = exact_frames::FrameFit {
            label: &label,
            target: format!("passed to {origin}"),
            at,
        };
        self.check_dtype_fit(argument, &star.dtypes, &fit, errors);
        let Some((available, _)) = self.expr_frame_columns(argument) else {
            return;
        };
        let missing: Vec<&str> = star
            .columns
            .iter()
            .filter(|c| !available.contains(c))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            errors.push(LintError {
                line: at.0,
                col: at.1,
                code: CODE_MISSING_COLUMN.to_string(),
                message: format!(
                    "'{label}' passed to {origin} is missing column(s) {{{}}} — available: {{{}}}, required: {{{}}}",
                    missing.join(", "),
                    available.join(", "),
                    star.columns.join(", ")
                ),
                severity: "error".to_string(),
            });
            return;
        }
        if let Some(order) = &star.exact {
            self.check_exact_fit(argument, &available, order, &fit, errors);
        }
    }
}
