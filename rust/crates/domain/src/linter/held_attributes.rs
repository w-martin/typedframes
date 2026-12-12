//! What a class's attributes hold, as its body and `__init__` say, and whether a function's
//! decorators may change what it is given.

use super::*;

pub(super) fn self_field(expr: &Expr) -> Option<&str> {
    let attr = expr.as_attribute_expr()?;
    matches!(&*attr.value, Expr::Name(n) if n.id.as_str() == "self").then(|| attr.attr.as_str())
}

pub(super) fn parameter_annotation<'a>(
    func: &'a ast::StmtFunctionDef,
    value: &Expr,
) -> Option<&'a Expr> {
    let name = value.as_name_expr()?.id.as_str();
    func.parameters
        .iter_non_variadic_params()
        .find(|p| p.parameter.name.as_str() == name)?
        .parameter
        .annotation
        .as_deref()
}

// The class each attribute of `class` holds an instance of: `members: Members` in its body, or
// what `__init__` stores.
pub(super) fn attribute_classes(class: &ast::StmtClassDef) -> HashMap<String, String> {
    let mut held = HashMap::new();
    for stmt in &class.body {
        match stmt {
            Stmt::AnnAssign(ann) => {
                if let (Expr::Name(field), Expr::Name(kind)) = (&*ann.target, &*ann.annotation) {
                    held.insert(field.id.to_string(), kind.id.to_string());
                }
            }
            Stmt::FunctionDef(func) if func.name.as_str() == "__init__" => {
                let mut init = init_attribute_classes(func);
                // `self.members = m`, then `if alt: self.members = alt`.
                init.retain(|attr, _| self_assignments(&func.body, attr) == 1);
                held.extend(init);
            }
            _ => {}
        }
    }
    held
}

// How often `body` binds `self.attr`, in any block.
pub(super) fn self_assignments(body: &[Stmt], attr: &str) -> usize {
    struct Count<'n>(&'n str, usize);
    impl<'a> ast_visitor::Visitor<'a> for Count<'_> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Attribute(a) = expr {
                let store = a.ctx.is_store() || a.ctx.is_del();
                if store && a.attr.as_str() == self.0 && self_field(expr).is_some() {
                    self.1 += 1;
                }
            }
            ast_visitor::walk_expr(self, expr);
        }
    }
    let mut count = Count(attr, 0);
    for stmt in body {
        ast_visitor::Visitor::visit_stmt(&mut count, stmt);
    }
    count.1
}

// `self.members = members` for `members: Members`, and `self.members = Members(..)`.
pub(super) fn init_attribute_classes(init: &ast::StmtFunctionDef) -> HashMap<String, String> {
    init.body
        .iter()
        .filter_map(|stmt| {
            let assign = stmt.as_assign_stmt()?;
            let [target] = assign.targets.as_slice() else {
                return None;
            };
            let class = match &*assign.value {
                Expr::Call(call) => call.func.as_name_expr(),
                value => parameter_annotation(init, value)?.as_name_expr(),
            }?;
            Some((self_field(target)?.to_string(), class.id.to_string()))
        })
        .collect()
}

// Decorators that hand a function exactly what its caller gave.
const PLAIN_DECORATORS: &[&str] = &[
    "abstractmethod",
    "cache",
    "cached_property",
    "classmethod",
    "deleter",
    "final",
    "getter",
    "lru_cache",
    "overload",
    "override",
    "property",
    "setter",
    "staticmethod",
    "wraps",
];

pub(super) fn decorated(func: &ast::StmtFunctionDef) -> bool {
    func.decorator_list.iter().any(|d| {
        let callee = match &d.expression {
            Expr::Call(c) => &*c.func,
            other => other,
        };
        let name = match callee {
            Expr::Name(n) => n.id.as_str(),
            Expr::Attribute(a) => a.attr.as_str(),
            _ => return true,
        };
        PLAIN_DECORATORS.binary_search(&name).is_err()
    })
}
