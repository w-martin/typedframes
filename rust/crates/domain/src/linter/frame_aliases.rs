//! Names that may be a tracked frame itself rather than a frame derived from it.

use super::*;

// Calls whose result is, or holds, what they are given.
const ITEM_KEEPING: &[&str] = &[
    "chain",
    "copy",
    "dict",
    "enter_context",
    "enumerate",
    "filter",
    "fromkeys",
    "get",
    "heappop",
    "iter",
    "items",
    "list",
    "next",
    "nullcontext",
    "pop",
    "proxy",
    "ref",
    "reversed",
    "set",
    "setdefault",
    "sorted",
    "tuple",
    "values",
    "zip",
];

// `(e := df)`: walrus targets and values in a statement.
pub(super) struct Walruses<'a>(pub(super) Vec<(&'a Expr, &'a Expr)>);

impl<'a> ruff_python_ast::visitor::Visitor<'a> for Walruses<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Named(n) = expr {
            self.0.push((&n.target, &n.value));
        }
        ruff_python_ast::visitor::walk_expr(self, expr);
    }
}

impl Linter {
    // `e = f = df`, `e: T = df`, `(e := df)`, `e, n = df, 1`, `e = df if c else other`,
    // `e = ident(df)`: names that may be the frame itself. After the statement's own writes.
    pub(super) fn bind_other_aliases(&mut self, stmt: &Stmt) {
        if self.variables.is_empty() && self.open_frames.is_empty() {
            return;
        }
        let mut pairs: Vec<(&Expr, &Expr)> = match stmt {
            Stmt::Assign(a) => a.targets.iter().map(|t| (t, &*a.value)).collect(),
            Stmt::AnnAssign(a) => a.value.iter().map(|v| (&*a.target, &**v)).collect(),
            _ => Vec::new(),
        };
        let mut walrus = Walruses(Vec::new());
        for expr in own_expressions(stmt) {
            ruff_python_ast::visitor::Visitor::visit_expr(&mut walrus, expr);
        }
        pairs.extend(walrus.0);
        while let Some((target, value)) = pairs.pop() {
            match (target, value) {
                (Expr::Tuple(t), Expr::Tuple(v)) if t.elts.len() == v.elts.len() => {
                    pairs.extend(t.elts.iter().zip(&v.elts));
                }
                (Expr::Name(target), value) => {
                    let mut frames = self.aliased_frames(value);
                    frames.extend(self.loose_frames(value).into_iter().filter(|_| {
                        !value.is_list_expr()
                            && !value.is_tuple_expr()
                            && !value.is_set_expr()
                            && !value.is_dict_expr()
                    }));
                    for source in frames {
                        self.join_alias_group(&source, target.id.as_str());
                    }
                }
                // `[e, n] = df, 1`, `*r, e = 1, 2, df`: any of the names may be the frame.
                (Expr::Tuple(_) | Expr::List(_) | Expr::Starred(_), value) => {
                    let frames = self.loose_frames(value);
                    self.bind_all(target, &frames);
                }
                _ => {}
            }
        }
    }

    // `for e in reversed([df])`, `for e, n in [(df, 1)]`, `with nullcontext(df) as e`: names
    // the block's body may reach the frame through. Before the body is visited.
    pub(super) fn bind_block_aliases(&mut self, stmt: &Stmt) {
        if self.variables.is_empty() && self.open_frames.is_empty() {
            return;
        }
        match stmt {
            // `for k, sub in df.groupby(..)`: the groups are copies.
            Stmt::For(f) if self.held_frame(&f.iter).is_some() => {}
            Stmt::For(f) => {
                let frames = self.loose_frames(&f.iter);
                self.bind_all(&f.target, &frames);
            }
            // `match df: case e:`, `case [e, *rest]:`.
            Stmt::Match(m) => {
                let frames = self.loose_frames(&m.subject);
                if frames.is_empty() {
                    return;
                }
                let mut names = Vec::new();
                for case in &m.cases {
                    captured_names(&case.pattern, &mut names);
                }
                for name in names {
                    for frame in &frames {
                        self.join_alias_group(frame, &name);
                    }
                }
            }
            Stmt::With(w) => {
                for item in &w.items {
                    if let Some(target) = item.optional_vars.as_deref() {
                        let mut frames = self.loose_frames(&item.context_expr);
                        frames.extend(self.aliased_frames(&item.context_expr));
                        self.bind_all(target, &frames);
                    }
                }
            }
            _ => {}
        }
    }

    fn bind_all(&mut self, target: &Expr, frames: &[String]) {
        let mut names = super::escape_reach::Mentions::default();
        ruff_python_ast::visitor::Visitor::visit_expr(&mut names, target);
        for name in names.0 {
            for frame in frames {
                self.join_alias_group(frame, &name);
            }
        }
    }

    // The tracked frames an item of `value` or `value` itself may be: `[df][0]`,
    // `next(iter([df]))`, `[df] + []`, `{"a": df}.values()`, `xs[0]` for `xs = [df]`,
    // `locals()["df"]`, `(lambda: df)()`, `nullcontext(df)`.
    pub(super) fn loose_frames(&self, value: &Expr) -> Vec<String> {
        let mut frames = self.contained_frames(value);
        match value {
            Expr::Name(n) => {
                frames.extend(self.escapes.stored_in(n.id.as_str()));
                // `it = iter([df])`: a name bound to something that may be the frame.
                if let Some(group) = self.alias_groups.get(n.id.as_str()) {
                    frames.extend(
                        self.alias_groups
                            .iter()
                            .filter(|(name, g)| {
                                *g == group && self.variables.contains_key(name.as_str())
                            })
                            .map(|(name, _)| name.clone()),
                    );
                }
            }
            Expr::Subscript(s) => match &*s.value {
                Expr::Call(c)
                    if matches!(&*c.func, Expr::Name(f)
                    if matches!(f.id.as_str(), "locals" | "vars" | "globals")) =>
                {
                    frames.extend(self.variables.keys().cloned());
                }
                inner if !self.aliased_frames(inner).is_empty() => {}
                inner => frames.extend(self.loose_frames(inner)),
            },
            Expr::BinOp(b) => {
                frames.extend(self.loose_frames(&b.left));
                frames.extend(self.loose_frames(&b.right));
            }
            Expr::Await(a) => frames.extend(self.loose_frames(&a.value)),
            Expr::Call(c) => match &*c.func {
                Expr::Lambda(l) => frames.extend(self.loose_frames(&l.body)),
                Expr::Name(f) if ITEM_KEEPING.contains(&f.id.as_str()) => {
                    for a in c
                        .arguments
                        .args
                        .iter()
                        .chain(c.arguments.keywords.iter().map(|k| &k.value))
                    {
                        frames.extend(self.loose_frames(a));
                    }
                }
                Expr::Attribute(f) if ITEM_KEEPING.contains(&f.attr.as_str()) => {
                    if self.aliased_frames(&f.value).is_empty() {
                        frames.extend(self.loose_frames(&f.value));
                    }
                    for a in &c.arguments.args {
                        frames.extend(self.loose_frames(a));
                    }
                }
                _ => {}
            },
            _ => {}
        }
        frames
    }

    // The tracked frames `value` may be as themselves: `df`, either side of `df if c else x`
    // or `a or df`, `ident(df)`, `cast(T, df)`, `S.validate(df, inplace=True)`,
    // `df.pandera.add_schema(S)`.
    pub(super) fn aliased_frames(&self, value: &Expr) -> Vec<String> {
        match value {
            Expr::Name(n)
                if self.variables.contains_key(n.id.as_str())
                    || self.open_frames.contains_key(n.id.as_str()) =>
            {
                vec![n.id.to_string()]
            }
            Expr::If(i) => {
                let mut frames = self.aliased_frames(&i.body);
                frames.extend(self.aliased_frames(&i.orelse));
                frames
            }
            Expr::BoolOp(b) => b
                .values
                .iter()
                .flat_map(|v| self.aliased_frames(v))
                .collect(),
            Expr::Named(n) => self.aliased_frames(&n.value),
            Expr::Await(a) => self.aliased_frames(&a.value),
            Expr::Call(call) => {
                let mut frames = self.given_back(call);
                // `pick(*[df])`: a frame given in a container to a callable of the project.
                let callee =
                    crate::sql_sources::callee_text(&call.func, self.current_class_name.as_deref());
                if call.arguments.args.iter().any(Expr::is_starred_expr)
                    && callee != "?"
                    && !self
                        .project_callables(&self.sql_module, &callee, 0)
                        .is_empty()
                {
                    frames.extend(
                        call.arguments
                            .args
                            .iter()
                            .flat_map(|a| self.contained_frames(a)),
                    );
                }
                // A project's own `cast` is followed by `given_back`.
                let own = matches!(&*call.func, Expr::Name(f)
                    if !self.project_callables(&self.sql_module, f.id.as_str(), 0).is_empty());
                if let Some(frame) = crate::frame_ops::identity_operand(call).filter(|_| !own) {
                    frames.extend(self.aliased_frames(frame));
                }
                // `from typing import cast as c`.
                if let Expr::Name(f) = &*call.func {
                    let typing_cast =
                        self.sql_exports
                            .imports
                            .get(f.id.as_str())
                            .is_some_and(|(_, m, n)| {
                                n == "cast" && matches!(m.as_str(), "typing" | "typing_extensions")
                            });
                    if let Some(frame) = call.arguments.args.get(1).filter(|_| typing_cast) {
                        frames.extend(self.aliased_frames(frame));
                    }
                }
                frames
            }
            _ => Vec::new(),
        }
    }
}

fn captured_names(pattern: &ast::Pattern, out: &mut Vec<String>) {
    match pattern {
        ast::Pattern::MatchAs(p) => {
            out.extend(p.name.iter().map(ToString::to_string));
            if let Some(inner) = &p.pattern {
                captured_names(inner, out);
            }
        }
        ast::Pattern::MatchStar(p) => out.extend(p.name.iter().map(ToString::to_string)),
        ast::Pattern::MatchSequence(p) => p.patterns.iter().for_each(|q| captured_names(q, out)),
        ast::Pattern::MatchOr(p) => p.patterns.iter().for_each(|q| captured_names(q, out)),
        ast::Pattern::MatchMapping(p) => {
            p.patterns.iter().for_each(|q| captured_names(q, out));
            out.extend(p.rest.iter().map(ToString::to_string));
        }
        ast::Pattern::MatchClass(p) => {
            p.arguments
                .patterns
                .iter()
                .for_each(|q| captured_names(q, out));
            p.arguments
                .keywords
                .iter()
                .for_each(|k| captured_names(&k.pattern, out));
        }
        ast::Pattern::MatchValue(_) | ast::Pattern::MatchSingleton(_) => {}
    }
}
