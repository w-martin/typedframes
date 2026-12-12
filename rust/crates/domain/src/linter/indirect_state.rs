//! What frames hand out, and what the module's callables do to the frames they are given.

use super::*;

#[derive(Default)]
pub(crate) struct IndirectState {
    // `g = df.groupby(..)`: names bound to what a tracked frame hands out, to the frame.
    pub(super) handed_out: HashMap<String, String>,
    // `f = lambda d: d.insert(..)`: names bound to a callable that may change what it is given.
    pub(super) changing_callables: std::collections::HashSet<String>,
    // Frames something they hand out was stored into another object (`box.g = df.groupby(..)`).
    pub(super) escaped_holders: std::collections::HashSet<String>,
    // Names `from .. import` brought in, which may be callables.
    pub(super) imported_callables: std::collections::HashSet<String>,
    // The file defines a hook (`__eq__`, `__instancecheck__`) that may change its operand.
    pub(super) operand_hooks: bool,
    // A callable that may change what it is given is kept in a container or on an object.
    pub(super) callables_at_large: bool,
    // Names bound to a frame's styler, whose methods give the styler back.
    pub(super) styled_holders: std::collections::HashSet<String>,
    // Names bound to a grouping, whose selections (`g[["a"]]`) are groupings too.
    pub(super) grouped_holders: std::collections::HashSet<String>,
    // `f = lambda d: d`: names bound to a callable that may give back what it is given.
    pub(super) returning_callables: std::collections::HashSet<String>,
    // The module's functions and the parameters they may hand straight back; `None` when that
    // is unknown (decorated, defined twice).
    pub(super) call_params: HashMap<String, Option<CallParams>>,
    // Hooks (`__setattr__`, a property's setter) by name: whether one of the project's may change
    // what it is given.
    pub(super) hooks: std::cell::RefCell<HashMap<String, bool>>,
}

// A function's positional parameters, and those a `return` hands straight back.
#[derive(Debug, PartialEq)]
pub(crate) struct CallParams {
    positional: Vec<String>,
    returned: Vec<String>,
}

impl CallParams {
    pub(super) fn of(def: &ast::StmtFunctionDef) -> Self {
        let parameters = &def.parameters;
        Self {
            positional: parameters
                .posonlyargs
                .iter()
                .chain(parameters.args.iter())
                .map(|p| p.parameter.name.to_string())
                .collect(),
            returned: returned_names(&def.body),
        }
    }

    // The frames `call` hands to a parameter the function may give straight back.
    fn given_back(&self, linter: &Linter, call: &ast::ExprCall) -> Vec<String> {
        let returned = |name: &str| self.returned.iter().any(|r| r == name);
        let positional = call
            .arguments
            .args
            .iter()
            .enumerate()
            .filter(|(i, _)| self.positional.get(*i).is_some_and(|n| returned(n)));
        let keywords = call
            .arguments
            .keywords
            .iter()
            .filter(|k| k.arg.as_ref().is_some_and(|a| returned(a.as_str())));
        positional
            .map(|(_, a)| a)
            .chain(keywords.map(|k| &k.value))
            .filter_map(|a| frame_name(linter, a))
            .collect()
    }
}

impl Linter {
    pub(super) fn styled_call(&self, expr: &Expr) -> bool {
        let Expr::Call(c) = expr else {
            return false;
        };
        match &*c.func {
            Expr::Attribute(f) => match &*f.value {
                Expr::Name(n) => self.indirect.styled_holders.contains(n.id.as_str()),
                inner => self.styled_call(inner),
            },
            _ => false,
        }
    }

    // `T.tag(df)`, `o.tag(df)`, `T(df)`, `tag(1, df)`, `T()(df)`: a callable of the project that
    // may change, keep or hand on a frame it is given, where no summary follows it. A callable
    // outside the project is taken not to change the frames it is given.
    pub(super) fn unresolved_project_call(
        &self,
        expr: &Expr,
        call: &ast::ExprCall,
        top: bool,
        kept: bool,
    ) -> bool {
        let args = &call.arguments;
        let frames = args.args.iter().any(|a| self.names_frame(a))
            || args.keywords.iter().any(|k| self.names_frame(&k.value));
        let nested = args
            .args
            .iter()
            .chain(args.keywords.iter().map(|k| &k.value))
            .any(|a| !self.names_frame(a) && !self.contained_frames(a).is_empty());
        if !frames && !nested {
            return false;
        }
        // `tag.__call__(df)` is `tag(df)`.
        let mut func = &*call.func;
        while let Expr::Attribute(f) = func {
            if f.attr.as_str() != "__call__" {
                break;
            }
            func = &f.value;
        }
        let callee = crate::sql_sources::callee_text(func, self.current_class_name.as_deref());
        if callee == "?"
            || self
                .project_callables(&self.sql_module, &callee, 0)
                .is_empty()
        {
            return self.unplaced_callee(func);
        }
        // `tag(*[df])`, `bump((df, 1))`: a frame given in a container may reach any parameter.
        if nested && self.project_callee_changes_any(&self.sql_module, &callee) {
            return true;
        }
        // A summary applies the edits made to the first argument of a statement's own call.
        let summarized = top && self.helper_call(expr).is_some();
        let forward =
            |position: Option<usize>, keyword: Option<String>| crate::sql_sources::Forward {
                callee: callee.clone(),
                position,
                keyword,
                // A result only named is followed by `given_back`.
                kept,
            };
        // `B.run(B(), df)`: through the class, a method's own object comes first.
        let unbound = matches!(&*call.func, Expr::Attribute(f)
            if matches!(&*f.value, Expr::Name(r) if self.class_bases.contains_key(r.id.as_str())));
        let positional = args.args.iter().enumerate().any(|(i, a)| {
            let at = |i: usize| forward((!a.is_starred_expr()).then_some(i), None);
            !(summarized && i == 0)
                && self.names_frame(a)
                && (self.project_callee_mutates(&self.sql_module, &at(i))
                    || unbound
                        && i > 0
                        && self.project_callee_mutates(&self.sql_module, &at(i - 1)))
        });
        positional
            || args.keywords.iter().any(|k| {
                self.names_frame(&k.value)
                    && self.project_callee_mutates(
                        &self.sql_module,
                        &forward(None, k.arg.as_ref().map(ToString::to_string)),
                    )
            })
    }

    // `ident(df)`, `f(df)` for `f = lambda d: d`: frames the call may give back as themselves.
    pub(super) fn given_back(&self, call: &ast::ExprCall) -> Vec<String> {
        let all = || {
            call.arguments
                .args
                .iter()
                .chain(call.arguments.keywords.iter().map(|k| &k.value))
                .filter_map(|a| frame_name(self, a))
                .collect()
        };
        match &*call.func {
            Expr::Name(f) if self.indirect.returning_callables.contains(f.id.as_str()) => all(),
            Expr::Name(f) => match self.indirect.call_params.get(f.id.as_str()) {
                // The file's own summary also sees `return locals()["d"]`.
                Some(Some(params)) => {
                    let mut frames = params.given_back(self, call);
                    if frames.is_empty() && self.project_escapes(call) {
                        frames = all();
                    }
                    frames
                }
                Some(None) => all(),
                // `from app.util import ident`: a function of another module.
                None if self.project_escapes(call) => all(),
                None => Vec::new(),
            },
            Expr::Lambda(l) if crate::frame_ops::gives_back_param(l) => all(),
            // `H().ident(df)`, `T.ident(df)`: a method of the project that may hand a parameter back.
            Expr::Attribute(_) if self.project_escapes(call) => all(),
            _ => Vec::new(),
        }
    }

    fn project_escapes(&self, call: &ast::ExprCall) -> bool {
        let callee =
            crate::sql_sources::callee_text(&call.func, self.current_class_name.as_deref());
        let unbound = matches!(&*call.func, Expr::Attribute(f)
            if matches!(&*f.value, Expr::Name(r) if self.class_bases.contains_key(r.id.as_str())));
        // Whether the callee may change, or hand back, what it is given at `position`/`keyword`.
        let handed_back = |position: Option<usize>, keyword: Option<String>| {
            let forward = crate::sql_sources::Forward {
                callee: callee.clone(),
                position,
                keyword,
                kept: true,
            };
            self.project_callee_mutates(&self.sql_module, &forward)
        };
        callee != "?"
            && (call.arguments.args.iter().enumerate().any(|(i, a)| {
                frame_name(self, a).is_some()
                    && (handed_back(Some(i), None)
                        || unbound && i > 0 && handed_back(Some(i - 1), None))
            }) || call.arguments.keywords.iter().any(|k| {
                frame_name(self, &k.value).is_some()
                    && handed_back(None, k.arg.as_ref().map(ToString::to_string))
            }))
    }

    pub(super) fn names_frame(&self, expr: &Expr) -> bool {
        let expr = match expr {
            Expr::Starred(s) => &*s.value,
            other => other,
        };
        matches!(expr, Expr::Name(n) if self.variables.contains_key(n.id.as_str()))
    }

    // `tag`, `T.tag`, `o.run`: a callable of the project that may change what it is given.
    pub(super) fn changing_project_callable(&self, expr: &Expr) -> bool {
        if !matches!(expr, Expr::Name(_) | Expr::Attribute(_)) || self.names_frame(expr) {
            return false;
        }
        let callee = crate::sql_sources::callee_text(expr, self.current_class_name.as_deref());
        callee != "?" && self.project_callee_changes_any(&self.sql_module, &callee)
    }

    // Whether evaluating `expr` calls anything but a looking builtin.
    // A callee that is neither imported nor a builtin, nor a method of an object: a local or
    // global name, `self.fn`, `make()`, `HOOKS[0]`, which may hold any code of the project.
    fn unplaced_callee(&self, func: &Expr) -> bool {
        match func {
            Expr::Name(n) => {
                let id = n.id.as_str();
                !(self.sql_exports.imports.contains_key(id)
                    || self.sql_exports.alternatives.contains_key(id)
                    || self.indirect.imported_callables.contains(id)
                    || crate::report_names::PYTHON.contains(&id))
            }
            // `self.fn(df)`, `h.fn(df)` for `h = H()`: an attribute that is no method.
            Expr::Attribute(a) => match &*a.value {
                Expr::Name(r) => {
                    matches!(r.id.as_str(), "self" | "cls")
                        || self
                            .instance_classes
                            .get(r.id.as_str())
                            .is_some_and(|class| self.class_bases.contains_key(class.as_str()))
                }
                // `P().fn(df)`.
                Expr::Call(c) => matches!(&*c.func, Expr::Name(k)
                    if self.class_bases.contains_key(k.id.as_str())),
                _ => false,
            },
            // `make()(df)`, `HOOKS[0](df)`, `(tag if c else read)(df)`.
            _ => true,
        }
    }

    pub(super) fn calls_code(&self, expr: &Expr) -> bool {
        struct Calls(bool);
        impl<'a> ruff_python_ast::visitor::Visitor<'a> for Calls {
            fn visit_expr(&mut self, expr: &'a Expr) {
                if let Expr::Call(c) = expr {
                    self.0 |= !plain_call(c);
                }
                ruff_python_ast::visitor::walk_expr(self, expr);
            }
        }
        let mut calls = Calls(false);
        ruff_python_ast::visitor::walk_expr(&mut calls, expr);
        calls.0
    }
}

// `len(d)`, `d.head()`: a call that runs no code of the project.
fn plain_call(c: &ast::ExprCall) -> bool {
    match &*c.func {
        Expr::Name(f) => matches!(
            f.id.as_str(),
            "len" | "print" | "repr" | "str" | "isinstance"
        ),
        Expr::Attribute(f) => reading_method(&f.attr, c),
        _ => false,
    }
}

// `d.head()`, `d.copy()`: a frame method that gives a new frame and runs no other code.
pub(super) fn reading_method(method: &str, call: &ast::ExprCall) -> bool {
    super::KEEPS_NAME.contains(&method)
        && call
            .arguments
            .keywords
            .iter()
            .all(|k| k.arg.as_ref().is_some_and(|a| a.as_str() != "inplace"))
}

fn frame_name(linter: &Linter, expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) if linter.variables.contains_key(n.id.as_str()) => Some(n.id.to_string()),
        _ => None,
    }
}

// The parameters `return x`, `return x if c else y`, `return x or y` may hand back.
fn returned_names(body: &[Stmt]) -> Vec<String> {
    struct Returns(Vec<String>);
    fn names(expr: &Expr, out: &mut Vec<String>) {
        match expr {
            Expr::Name(n) => out.push(n.id.to_string()),
            Expr::If(i) => {
                names(&i.body, out);
                names(&i.orelse, out);
            }
            Expr::BoolOp(b) => b.values.iter().for_each(|v| names(v, out)),
            Expr::Named(n) => names(&n.value, out),
            Expr::Call(c) if crate::frame_ops::proxies(c) => {
                c.arguments.args.iter().for_each(|a| names(a, out));
            }
            _ => {}
        }
    }
    impl<'a> Visitor<'a> for Returns {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::FunctionDef(_) | Stmt::ClassDef(_) => {}
                Stmt::Return(r) => {
                    if let Some(value) = &r.value {
                        names(value, &mut self.0);
                    }
                }
                other => ast_visitor::walk_stmt(self, other),
            }
        }
    }
    let mut returns = Returns(Vec::new());
    for stmt in body {
        returns.visit_stmt(stmt);
    }
    returns.0
}
