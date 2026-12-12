//! Names bound to a callable other than by `def`: `tag = staticmethod(lambda d: ..)` or
//! `tag = _tag` in a class, `tag = wrap(tag)` in a module. What they do to what they are given
//! is not followed, so they may change any of it.

use super::*;

impl StoreScope<'_, '_> {
    pub(super) fn note_rebound_callables(&mut self, assign: &ast::StmtAssign) {
        if self.place != Place::Module || !self.callable_value(&assign.value) {
            return;
        }
        for target in &assign.targets {
            let Expr::Name(n) = target else {
                continue;
            };
            let key = match self.class {
                Some(class) => format!("{class}.{}", n.id),
                None => n.id.to_string(),
            };
            let effects = ParamEffects {
                changed: std::iter::once("*".to_string()).collect(),
                ..ParamEffects::default()
            };
            self.out.effects.insert(key, effects);
        }
    }

    // A lambda, a function of the module, or a call given one (`staticmethod(f)`, `wrap(f)`,
    // `partial(f, 1)`).
    fn callable_value(&self, value: &Expr) -> bool {
        match value {
            Expr::Lambda(_) => true,
            Expr::Name(n) => self.module_function(n.id.as_str()),
            Expr::Call(c) => c
                .arguments
                .args
                .iter()
                .chain(c.arguments.keywords.iter().map(|k| &k.value))
                .any(|a| self.callable_value(a)),
            _ => false,
        }
    }

    fn module_function(&self, name: &str) -> bool {
        self.out.effects.contains_key(name)
            || self
                .module_body
                .iter()
                .any(|s| matches!(s, Stmt::FunctionDef(d) if d.name.as_str() == name))
    }
}
