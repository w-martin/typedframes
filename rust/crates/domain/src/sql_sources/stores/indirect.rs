//! Parameters a function may change other than by a store the walk follows.

use super::*;

impl StoreScope<'_, '_> {
    // `xs = [df]; xs[0]["c"] = ..`, a closure, a decorator's wrapper: changes no store shows.
    pub(super) fn note_indirect_changes(&mut self, def: &ast::StmtFunctionDef, effects_key: &str) {
        let decorated = def.decorator_list.iter().any(|d| {
            !matches!(
                ast_extract::decorator_name(&d.expression),
                Some("staticmethod" | "classmethod" | "abstractmethod" | "override" | "property")
            )
        });
        let Some(effects) = self.out.effects.get_mut(effects_key) else {
            return;
        };
        // `def tag(*args): inner(*args)`: frames given past the named parameters.
        let variadic: Vec<&str> = [&def.parameters.vararg, &def.parameters.kwarg]
            .into_iter()
            .flatten()
            .map(|p| p.name.as_str())
            .collect();
        let names: Vec<&str> = effects
            .params
            .iter()
            .map(String::as_str)
            .chain(variadic.iter().copied())
            .collect();
        let changes = if decorated {
            vec![true; names.len()]
        } else {
            let body = self.module_body;
            let resolve = |name: &str| module_callable(body, name);
            crate::frame_ops::params_may_change(def, &names, &resolve)
        };
        let named = effects.params.len();
        let changed: Vec<String> = names
            .iter()
            .zip(changes)
            .enumerate()
            .filter(|(_, (_, c))| *c)
            .map(|(i, (p, _))| {
                if i < named {
                    p.to_string()
                } else {
                    format!("*{p}")
                }
            })
            .collect();
        effects.changed.extend(changed);
    }
}

// What a module-level name handed to a frame as a callable is.
fn module_callable(module_body: &[Stmt], name: &str) -> crate::frame_ops::Callable {
    use crate::frame_ops::Callable;
    for stmt in module_body {
        match stmt {
            Stmt::FunctionDef(def) if def.name.as_str() == name => {
                return if crate::frame_ops::changes_first_param(def) {
                    Callable::Changes
                } else {
                    Callable::Looks
                };
            }
            Stmt::ImportFrom(i)
                if i.names
                    .iter()
                    .any(|a| a.asname.as_ref().unwrap_or(&a.name).as_str() == name) =>
            {
                return Callable::Unknown;
            }
            _ => {}
        }
    }
    Callable::Other
}
