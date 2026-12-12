//! What made a stored frame, as the linter reads it later: the call as written, and the other
//! calls the local it was made in is handed to.

use super::*;

impl StoreScope<'_, '_> {
    // What made the frame `value` is, and the other calls it was handed to (not `at`, the
    // call storing it): a call, or a local bound once to one, never changed in place or
    // let escape.
    pub(super) fn origin_of(
        &self,
        value: &Expr,
        at: Option<TextSize>,
    ) -> Option<(String, Vec<Forward>)> {
        let (expr, passes) = match value {
            Expr::Name(n) if self.params.contains(&n.id.as_str()) => return None,
            Expr::Name(n) => {
                let name = n.id.as_str();
                let bound = *self.bound().values.get(name)?;
                let passes = bindings::passes_of(self.body, name).into_iter();
                // `MemberFrame(frame=df, raw=df)`: only this argument is the store itself.
                let mut own = at;
                let passes = passes.filter(|pass| {
                    let this = own.is_some() && Some(pass.at) == own;
                    own = own.filter(|_| !this);
                    !this
                });
                let mut passes: Vec<Forward> =
                    passes.map(|pass| pass.forward(self.class)).collect();
                // Kept or changed other than by this store (`other = df`, `return df`).
                let own = value.range().start();
                let escapes = uses::escapes_of(self.body, name).iter().any(|e| *e != own);
                // Also changed wherever a nested function or lambda that refers to it runs.
                if escapes || bindings::captured(self.body, name) {
                    passes.push(Forward {
                        callee: "?".to_string(),
                        position: None,
                        keyword: None,
                        kept: true,
                    });
                }
                (bound, passes)
            }
            Expr::Call(_) => (value, Vec::new()),
            _ => return None,
        };
        if self.shadows_module(expr) {
            return None;
        }
        let range = expr.range();
        let text = self
            .source
            .get(usize::from(range.start())..usize::from(range.end()))?;
        Some((text.to_string(), passes))
    }

    // `self.frame = frame` in `__init__`, with `frame` also kept, aliased or handed on there:
    // what the field holds may change through the other.
    pub(super) fn param_kept_elsewhere(
        &self,
        name: &str,
        store: TextSize,
        value: TextSize,
    ) -> bool {
        bindings::passes_of(self.body, name)
            .iter()
            .any(|pass| pass.at != store)
            || uses::escapes_of(self.body, name)
                .iter()
                .any(|e| *e != value)
            || bindings::captured(self.body, name)
            || bindings::aliased_to_other(self.body, name)
    }

    // `def load(MEMBERS_SQL): ..read_sql(MEMBERS_SQL, ..)`: not the module's `MEMBERS_SQL`.
    fn shadows_module(&self, expr: &Expr) -> bool {
        if self.place == Place::Module {
            return false;
        }
        let reads = shadows::read_names(expr);
        let module_names = self
            .module_names
            .get_or_init(|| shadows::ModuleNames::of(self.module_body));
        let reads = reads.into_iter().filter(|n| module_names.has(n));
        let mut local: Option<FastSet<&str>> = None;
        for name in reads {
            let local = local.get_or_insert_with(|| bindings::touched_names(self.body));
            if self.params.contains(&name) || self.enclosing.contains(name) || local.contains(name)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn origin(&self, value: &Expr) -> Option<String> {
        self.origin_of(value, None).map(|(text, _)| text)
    }
}
