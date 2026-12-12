//! Whether a call may change a frame handed to it, from what each function, method and
//! constructor of the project does to its parameters (see `sql_sources::ParamEffects`).

use super::*;
use crate::sql_sources::{Forward, ParamEffects, STORED};
use std::collections::HashSet;

impl Linter {
    pub(super) fn effects_in(&self, file: &str) -> Option<&HashMap<String, ParamEffects>> {
        if file == self.sql_module {
            return Some(self.own_param_effects());
        }
        Some(&self.project_index.as_ref()?.files.get(file)?.param_effects)
    }

    /// Whether the call `forward` names, made in `file`, may change the frame handed to it: a
    /// project callable that changes, keeps or hands on that parameter, a callee not spelled
    /// out, or one outside the project not known only to look at what it is given.
    pub(super) fn callee_mutates(&self, file: &str, forward: &Forward) -> bool {
        self.mutates(file, forward, true, &mut HashSet::new())
    }

    /// As `callee_mutates`, with callees outside the project taken not to change what they are
    /// given: how a local frame handed to a call is followed.
    pub(super) fn project_callee_mutates(&self, file: &str, forward: &Forward) -> bool {
        self.mutates(file, forward, false, &mut HashSet::new())
    }

    // `tag(*[df])`, `map(tag, xs)`: whether a project callable may change what any of its
    // parameters is given.
    pub(super) fn project_callee_changes_any(&self, file: &str, callee: &str) -> bool {
        let mut seen = HashSet::new();
        self.project_callables(file, callee, 0)
            .into_iter()
            .any(|(defined, key)| {
                let Some(effects) = self.effects_in(&defined).and_then(|e| e.get(&key)) else {
                    return false;
                };
                !effects.changed.is_empty()
                    || effects.reaches
                    || effects
                        .forwards
                        .iter()
                        .any(|(_, next)| self.mutates(&defined, next, false, &mut seen))
            })
    }

    fn mutates(
        &self,
        file: &str,
        forward: &Forward,
        outside: bool,
        seen: &mut HashSet<(String, String, String)>,
    ) -> bool {
        if forward.callee == STORED || forward.callee == "?" {
            return true;
        }
        let at = forward
            .keyword
            .clone()
            .or_else(|| forward.position.map(|p| p.to_string()))
            .unwrap_or_default();
        let callables = self.project_callables(file, &forward.callee, 0);
        // A call outside the project may do anything with the frame, unless it only looks.
        if callables.is_empty() {
            // `self.fn(d)`: an attribute of a class of the project that is no method of it.
            let class_attribute = forward.callee.split_once('.').is_some_and(|(class, _)| {
                self.effects_in(file).is_some_and(|e| {
                    e.keys()
                        .any(|k| k.strip_prefix(class).is_some_and(|m| m.starts_with('.')))
                })
            });
            return class_attribute || outside && !crate::sql_sources::is_pure(&forward.callee);
        }
        callables.into_iter().any(|(defined, key)| {
            if !seen.insert((defined.clone(), key.clone(), at.clone())) {
                return false;
            }
            let Some(effects) = self.effects_in(&defined).and_then(|e| e.get(&key)) else {
                return false;
            };
            self.effects_mutate(&defined, effects, forward, outside, seen)
        })
    }

    fn effects_mutate(
        &self,
        file: &str,
        effects: &ParamEffects,
        forward: &Forward,
        outside: bool,
        seen: &mut HashSet<(String, String, String)>,
    ) -> bool {
        if effects.changed.contains("*") {
            return true;
        }
        // An item of a container handed on: any parameter.
        let changed = |param: &String| {
            effects.changed.contains(param) || forward.kept && effects.returned.contains(param)
        };
        if forward.keyword.as_deref() == Some(crate::sql_sources::ANY_PARAMETER) {
            return !effects.changed.is_empty()
                || effects.reaches
                || forward.kept && !effects.returned.is_empty()
                || effects
                    .forwards
                    .iter()
                    .any(|(_, next)| self.mutates(file, next, outside, seen));
        }
        // A keyword not among the positional parameters may be keyword-only or go to `**kw`.
        let param = match &forward.keyword {
            Some(keyword) => effects.params.contains(keyword).then(|| keyword.clone()),
            None => forward
                .position
                .and_then(|i| effects.params.get(i).cloned()),
        };
        // Past the named parameters (`*args`, `**kwargs`, keyword-only): any of those.
        let Some(param) = param else {
            let unnamed = |p: &String| !effects.params.contains(p);
            return effects.changed.iter().any(unnamed)
                || effects.reaches
                || forward.kept && effects.returned.iter().any(unnamed)
                || effects
                    .forwards
                    .iter()
                    .filter(|(p, _)| unnamed(p))
                    .any(|(_, next)| self.mutates(file, next, outside, seen));
        };
        changed(&param)
            || effects
                .forwards
                .iter()
                .filter(|(p, _)| *p == param)
                .any(|(_, next)| self.mutates(file, next, outside, seen))
    }

    /// The project callables `callee` (see `sql_sources::callee_text`), as `file` spells it,
    /// may be: `(file, key)` in `param_effects`. None when it is outside the project.
    pub(super) fn project_callables(
        &self,
        file: &str,
        callee: &str,
        hops: usize,
    ) -> Vec<(String, String)> {
        let Some(effects) = self.effects_in(file) else {
            return Vec::new();
        };
        if hops > traced_sql::MAX_HOPS {
            return Vec::new();
        }
        if effects.contains_key(callee) {
            let mut found = vec![(file.to_string(), callee.to_string())];
            // `self.enrich(df)`: a subclass's `enrich` may be the one that runs.
            if let Some((_, method)) = callee.split_once('.') {
                found.extend(self.methods_named(method));
                found.sort();
                found.dedup();
            }
            return found;
        }
        let imports = self.sql_exports_of(file).map(|e| &e.imports);
        let (receiver, method) = match callee.split_once('.') {
            None => {
                let Some((level, module, original)) = imports.and_then(|i| i.get(callee)) else {
                    return self.alternative_callables(file, callee, None, hops);
                };
                return match self.resolve_sql_module(file, *level, module) {
                    Some(target) if !original.is_empty() => {
                        self.project_callables(&target, original, hops + 1)
                    }
                    _ => Vec::new(),
                };
            }
            Some(parts) => parts,
        };
        let alternatives = self.alternative_callables(file, receiver, Some(method), hops);
        if !alternatives.is_empty() {
            return alternatives;
        }
        // `from app import h` then `h.tag`: `h` may be a module of the package.
        if let Some((level, module, original)) = imports.and_then(|i| i.get(receiver)) {
            // `from . import helpers`: no module before the name.
            let submodule = if module.is_empty() {
                original.clone()
            } else {
                format!("{module}.{original}")
            };
            if let Some(target) = (!original.is_empty())
                .then(|| self.resolve_sql_module(file, *level, &submodule))
                .flatten()
            {
                return self.project_callables(&target, method, hops + 1);
            }
        }
        match imports.and_then(|i| i.get(receiver)) {
            // `module.f`: the module's function, or nothing outside the project.
            Some((level, module, original)) if original.is_empty() => {
                match self.resolve_sql_module(file, *level, module) {
                    Some(target) => self.project_callables(&target, method, hops + 1),
                    None => Vec::new(),
                }
            }
            Some((level, module, _)) if self.resolve_sql_module(file, *level, module).is_none() => {
                Vec::new()
            }
            // An object or class of the project, a local of unknown class, or a module reached
            // through others (`app.a.helpers.tag`): any method or function of the name.
            _ => self.callables_named(method),
        }
    }

    // Every project method called `method`.
    // `try: from fast import tag` / `except ImportError: from app.slow import tag`: what any of
    // the imports of `name` may be.
    fn alternative_callables(
        &self,
        file: &str,
        name: &str,
        method: Option<&str>,
        hops: usize,
    ) -> Vec<(String, String)> {
        let Some(alternatives) = self
            .sql_exports_of(file)
            .and_then(|e| e.alternatives.get(name))
        else {
            return Vec::new();
        };
        let mut found = Vec::new();
        for (level, module, original) in alternatives {
            let (module, callee) = match (method, original.is_empty()) {
                (None, false) => (module.clone(), original.clone()),
                (Some(method), true) => (module.clone(), method.to_string()),
                (Some(method), false) if module.is_empty() => {
                    (original.clone(), method.to_string())
                }
                (Some(method), false) => (format!("{module}.{original}"), method.to_string()),
                (None, true) => continue,
            };
            if let Some(target) = self.resolve_sql_module(file, *level, &module) {
                found.extend(self.project_callables(&target, &callee, hops + 1));
            } else if let (Some(method), false) = (method, original.is_empty()) {
                // `from app.svc import Svc` then `Svc.tag`: a class of the module.
                if let Some(target) = self.resolve_sql_module(
                    file,
                    *level,
                    module.rsplit_once('.').map_or("", |(m, _)| m),
                ) {
                    found.extend(self.project_callables(
                        &target,
                        &format!("{original}.{method}"),
                        hops + 1,
                    ));
                }
            }
        }
        found
    }

    fn callables_named(&self, name: &str) -> Vec<(String, String)> {
        let mut found = self.methods_named(name);
        if self.own_param_effects().contains_key(name) {
            found.push((self.sql_module.clone(), name.to_string()));
        }
        found.extend(self.project_index.iter().flat_map(|index| {
            index
                .method_owners
                .get_or_init(|| method_owners(index))
                .get(name)
                .into_iter()
                .flatten()
                .filter(|(file, key)| *file != self.sql_module && !key.contains('.'))
                .cloned()
        }));
        found
    }

    fn methods_named(&self, method: &str) -> Vec<(String, String)> {
        let suffix = format!(".{method}");
        let own = self
            .own_param_effects()
            .keys()
            .filter(|key| key.ends_with(&suffix))
            .map(|key| (self.sql_module.clone(), key.clone()));
        let others = self.project_index.iter().flat_map(|index| {
            index
                .method_owners
                .get_or_init(|| method_owners(index))
                .get(method)
                .into_iter()
                .flatten()
                .filter(|(file, key)| *file != self.sql_module && key.contains('.'))
                .cloned()
        });
        own.chain(others).collect()
    }
}

fn method_owners(index: &crate::index::ProjectIndex) -> HashMap<String, Vec<(String, String)>> {
    let mut owners: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for (file, entry) in &index.files {
        for key in entry.param_effects.keys() {
            // Methods by their name, and functions by theirs.
            let name = key
                .rsplit_once('.')
                .map_or(key.as_str(), |(_, method)| method);
            owners
                .entry(name.to_string())
                .or_default()
                .push((file.clone(), key.clone()));
        }
    }
    owners
}
