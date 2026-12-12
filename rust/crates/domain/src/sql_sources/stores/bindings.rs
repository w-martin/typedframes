//! The locals of a function and what they were bound to.

use super::*;
use crate::fast_hash::{FastMap, FastSet};

/// The locals of a function bound by one plain assignment, never changed in place nor let
/// escape, to their values; and the attributes of objects each local was bound to
/// (`df = members.frame`), however often.
pub(super) struct Bound<'a> {
    pub(super) values: FastMap<&'a str, &'a Expr>,
    pub(super) attributes: FastMap<&'a str, Vec<&'a ast::ExprAttribute>>,
}

pub(super) fn single_bindings(body: &[Stmt]) -> Bound<'_> {
    let collector = collect(body, None);
    let values = collector
        .values
        .into_iter()
        .filter(|(name, _)| {
            collector.counts.get(name) == Some(&1) && !collector.changed.contains(name)
        })
        .collect();
    Bound {
        values,
        attributes: collector.attributes,
    }
}

/// The calls the local `name` is handed to, and the stores of it into other objects or
/// containers: worked out only for a local a field store names, seldom.
pub(super) fn passes_of<'a>(body: &'a [Stmt], name: &'a str) -> Vec<Pass<'a>> {
    collect(body, Some(name)).passes
}

/// Whether a function, lambda or class inside `body` refers to the local `name`.
pub(super) fn captured(body: &[Stmt], name: &str) -> bool {
    struct Captured<'n> {
        name: &'n str,
        nested: usize,
        found: bool,
    }
    impl<'a> ast_visitor::Visitor<'a> for Captured<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            let nested = matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_));
            self.nested += usize::from(nested);
            ast_visitor::walk_stmt(self, stmt);
            self.nested -= usize::from(nested);
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Name(n) if self.nested > 0 && n.id.as_str() == self.name => {
                    self.found = true;
                }
                Expr::Lambda(_) => {
                    self.nested += 1;
                    ast_visitor::walk_expr(self, expr);
                    self.nested -= 1;
                    return;
                }
                _ => {}
            }
            ast_visitor::walk_expr(self, expr);
        }
    }
    let mut captured = Captured {
        name,
        nested: 0,
        found: false,
    };
    for stmt in body {
        ast_visitor::Visitor::visit_stmt(&mut captured, stmt);
    }
    captured.found
}

/// Whether `body` binds another local to `name` itself (`df = frame`).
pub(super) fn aliased_to_other(body: &[Stmt], name: &str) -> bool {
    collect(body, None)
        .values
        .values()
        .any(|v| matches!(v, Expr::Name(n) if n.id.as_str() == name))
}

/// Every value `body` binds the local `name` to by a plain `=`.
pub(super) fn values_of<'a>(body: &'a [Stmt], name: &str) -> Vec<&'a Expr> {
    struct Values<'a, 'n>(&'n str, Vec<&'a Expr>);
    impl<'a> ast_visitor::Visitor<'a> for Values<'a, '_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::FunctionDef(_) | Stmt::ClassDef(_) => return,
                Stmt::Assign(a)
                    if a.targets
                        .iter()
                        .any(|t| matches!(t, Expr::Name(n) if n.id.as_str() == self.0)) =>
                {
                    self.1.push(&a.value);
                }
                _ => {}
            }
            ast_visitor::walk_stmt(self, stmt);
        }
    }
    let mut values = Values(name, Vec::new());
    for stmt in body {
        ast_visitor::Visitor::visit_stmt(&mut values, stmt);
    }
    values.1
}

// The names a function binds or changes anywhere.
pub(super) fn touched_names(body: &[Stmt]) -> FastSet<&str> {
    let collector = collect(body, None);
    let mut touched = collector.changed;
    touched.extend(collector.counts.into_keys());
    touched
}

/// A local handed to a call (`None`: stored into an object or container), by position or
/// keyword, and where that call or store starts.
#[derive(Clone, Copy)]
pub(super) struct Pass<'a> {
    pub(super) call: Option<&'a ast::ExprCall>,
    pub(super) position: Option<usize>,
    pub(super) keyword: Option<&'a str>,
    pub(super) at: TextSize,
}

impl Pass<'_> {
    pub(super) fn forward(&self, class: Option<&str>) -> Forward {
        Forward {
            callee: self
                .call
                .map_or_else(|| STORED.to_string(), |c| callee_text(&c.func, class)),
            position: self.position,
            keyword: self.keyword.map(str::to_string),
            kept: true,
        }
    }
}

fn collect<'a>(body: &'a [Stmt], passes_of: Option<&'a str>) -> Bindings<'a> {
    let mut collector = Bindings {
        passes_of,
        ..Bindings::default()
    };
    for stmt in body {
        ast_visitor::Visitor::visit_stmt(&mut collector, stmt);
    }
    collector
}

#[derive(Default)]
struct Bindings<'a> {
    values: FastMap<&'a str, &'a Expr>,
    attributes: FastMap<&'a str, Vec<&'a ast::ExprAttribute>>,
    counts: FastMap<&'a str, usize>,
    // Changed in place, or let escape: returned, yielded or stored in another object.
    changed: FastSet<&'a str>,
    // The local whose handings on are noted, if any.
    passes_of: Option<&'a str>,
    passes: Vec<Pass<'a>>,
}

impl<'a> ast_visitor::Visitor<'a> for Bindings<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => return,
            Stmt::Assign(a) => {
                for target in &a.targets {
                    match target {
                        Expr::Name(n) => self.bind(n.id.as_str(), &a.value),
                        Expr::Subscript(s) => {
                            self.change(&s.value);
                            self.stored(target, &a.value);
                        }
                        Expr::Attribute(_) => {
                            self.rebind(target);
                            self.stored(target, &a.value);
                        }
                        other => self.rebind(other),
                    }
                }
            }
            Stmt::AnnAssign(a) => {
                self.rebind(&a.target);
                if let Some(value) = &a.value {
                    if !a.target.is_name_expr() {
                        self.stored(&a.target, value);
                    }
                }
            }
            Stmt::AugAssign(a) => self.rebind(&a.target),
            Stmt::For(f) => self.rebind(&f.target),
            Stmt::Delete(d) => d.targets.iter().for_each(|t| match t {
                Expr::Subscript(s) => self.change(&s.value),
                other => self.rebind(other),
            }),
            Stmt::With(w) => {
                for item in &w.items {
                    if let Some(vars) = &item.optional_vars {
                        self.rebind(vars);
                    }
                }
            }
            Stmt::Return(r) => {
                if let Some(value) = &r.value {
                    self.change(value);
                }
            }
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Call(call) => self.call(call),
            Expr::Named(named) => self.rebind(&named.target),
            Expr::Yield(y) => {
                if let Some(value) = &y.value {
                    self.change(value);
                }
            }
            // Names a lambda or comprehension binds are not the function's.
            Expr::Lambda(l) => {
                for param in l.parameters.iter().flat_map(|p| p.iter()) {
                    *self.counts.entry(param.name().as_str()).or_default() += 2;
                }
            }
            Expr::ListComp(c) => c.generators.iter().for_each(|g| self.rebind(&g.target)),
            Expr::SetComp(c) => c.generators.iter().for_each(|g| self.rebind(&g.target)),
            Expr::DictComp(c) => c.generators.iter().for_each(|g| self.rebind(&g.target)),
            Expr::Generator(c) => c.generators.iter().for_each(|g| self.rebind(&g.target)),
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }

    fn visit_except_handler(&mut self, handler: &'a ast::ExceptHandler) {
        let ast::ExceptHandler::ExceptHandler(h) = handler;
        if let Some(name) = &h.name {
            *self.counts.entry(name.as_str()).or_default() += 2;
        }
        ast_visitor::walk_except_handler(self, handler);
    }

    // `case df:`, `case [*rest]`, `case {**rest}`: names a match binds.
    fn visit_pattern(&mut self, pattern: &'a ast::Pattern) {
        let name = match pattern {
            ast::Pattern::MatchAs(p) => p.name.as_ref(),
            ast::Pattern::MatchStar(p) => p.name.as_ref(),
            ast::Pattern::MatchMapping(p) => p.rest.as_ref(),
            _ => None,
        };
        if let Some(name) = name {
            *self.counts.entry(name.as_str()).or_default() += 2;
        }
        ast_visitor::walk_pattern(self, pattern);
    }
}

impl<'a> Bindings<'a> {
    fn bind(&mut self, name: &'a str, value: &'a Expr) {
        *self.counts.entry(name).or_default() += 1;
        self.values.insert(name, value);
        if let Expr::Attribute(attr) = value {
            self.attributes.entry(name).or_default().push(attr);
        }
    }

    fn call(&mut self, call: &'a ast::ExprCall) {
        if let Expr::Attribute(method) = &*call.func {
            let in_place = MUTATORS.contains(&method.attr.as_str())
                || call
                    .arguments
                    .keywords
                    .iter()
                    .any(|k| k.arg.as_ref().is_none_or(|a| a.as_str() == IN_PLACE));
            if in_place {
                self.change(&method.value);
            }
        }
        let Some(name) = self.passes_of else {
            return;
        };
        let at = call.range().start();
        let positional = call.arguments.args.iter().enumerate();
        let positional = positional.map(|(i, a)| (Some(i), None, a));
        let keywords = call.arguments.keywords.iter();
        let keywords = keywords.map(|k| (None, k.arg.as_ref().map(|a| a.as_str()), &k.value));
        for (position, keyword, argument) in positional.chain(keywords) {
            if matches!(argument, Expr::Name(n) if n.id.as_str() == name) {
                self.passes.push(Pass {
                    call: Some(call),
                    position,
                    keyword,
                    at,
                });
            }
        }
    }

    // `obj.attr = df`, `d[k] = df`: `df` held by something else too, a handing on noted at the
    // store, so that one store does not count against itself.
    fn stored(&mut self, target: &'a Expr, value: &'a Expr) {
        if matches!(value, Expr::Name(n) if Some(n.id.as_str()) == self.passes_of) {
            self.passes.push(Pass {
                call: None,
                position: None,
                keyword: None,
                at: target.range().start(),
            });
        }
    }

    fn rebind(&mut self, target: &'a Expr) {
        match target {
            Expr::Name(n) => *self.counts.entry(n.id.as_str()).or_default() += 2,
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.rebind(e)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.rebind(e)),
            Expr::Starred(s) => self.rebind(&s.value),
            Expr::Subscript(s) => self.change(&s.value),
            // `df.columns = ..`.
            Expr::Attribute(a) => self.change(&a.value),
            _ => {}
        }
    }

    // `df["c"] = ..`, `df.loc[..] = ..`, `df.drop(.., inplace=True)`, `return df`: the frame
    // `df` names.
    fn change(&mut self, value: &'a Expr) {
        match value {
            Expr::Name(n) => {
                self.changed.insert(n.id.as_str());
            }
            Expr::Attribute(a) => self.change(&a.value),
            _ => {}
        }
    }
}
