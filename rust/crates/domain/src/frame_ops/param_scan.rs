//! A frame given to a function as a parameter reaching a name, container or closure the
//! function then works through, which no edit of the parameter shows.

use super::param_uses::{
    indirectly_changed_by, may_change_through, unresolved, Resolve, ACCESSORS, BACK_REFERENCES,
    CHANGING, HANDING_SELF,
};
use super::*;

mod holds;

/// Whether `def` may change the columns of the frame it is given as `param` other than by the
/// edits `summarize_helper` follows (`param["c"] = ..`, `param.insert(..)`, `del param["c"]`,
/// `inplace=True`, `g(param)`): `param` bound to another name, put in a container, a loop or
/// a comprehension, picked by `if`/`else`, `or` or `case`, captured by a nested function or
/// lambda, or changed as `indirectly_changed` finds.
pub(crate) fn columns_may_change(def: &ast::StmtFunctionDef, param: &str) -> bool {
    params_may_change(def, &[param], &unresolved)[0]
}

/// `columns_may_change` for each of `params`, in one pass over `def`, `resolve` saying what
/// the names it hands frames to are.
pub(crate) fn params_may_change(
    def: &ast::StmtFunctionDef,
    params: &[&str],
    resolve: Resolve,
) -> Vec<bool> {
    let mut scan = ParamScan {
        params,
        changed: vec![false; params.len()],
        holding: Vec::new(),
        resolve,
    };
    for stmt in &def.body {
        if scan.changed.iter().all(|c| *c) {
            break;
        }
        scan.stmt(stmt);
    }
    scan.changed
}

struct Mentions<'p>(&'p [&'p str], Vec<bool>);

impl<'a> Visitor<'a> for Mentions<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Name(n) = expr {
            if let Some(i) = self.0.iter().position(|p| *p == n.id.as_str()) {
                self.1[i] = true;
            }
        }
        ast_visitor::walk_expr(self, expr);
    }
}

struct ParamScan<'p> {
    params: &'p [&'p str],
    changed: Vec<bool>,
    // Names that may hold a parameter (`e = ident(d)`, `xs.append(d)`, `g = d.groupby(..)`),
    // with its index: changing what they hold changes the parameter.
    holding: Vec<(String, usize)>,
    resolve: Resolve<'p>,
}

#[derive(Clone, Copy, PartialEq)]
enum Ctx {
    // Only looked at, or given to a call.
    Read,
    // The value itself goes somewhere: a name, a container, a loop.
    Flows,
}

impl ParamScan<'_> {
    fn index(&self, expr: &Expr) -> Option<usize> {
        let Expr::Name(n) = expr else {
            return None;
        };
        self.params.iter().position(|p| *p == n.id.as_str())
    }

    fn is_param(&self, expr: &Expr) -> bool {
        self.index(expr).is_some()
    }

    fn mark(&mut self, expr: &Expr) {
        if let Some(i) = self.index(expr) {
            self.changed[i] = true;
        }
    }

    // Marks each parameter `stmt` or `expr` refers to.
    fn mark_mentioned(&mut self, stmt: Option<&Stmt>, expr: Option<&Expr>) {
        let mut mentions = Mentions(self.params, vec![false; self.params.len()]);
        if let Some(stmt) = stmt {
            mentions.visit_stmt(stmt);
        }
        if let Some(expr) = expr {
            mentions.visit_expr(expr);
        }
        for (changed, mentioned) in self.changed.iter_mut().zip(mentions.1) {
            *changed |= mentioned;
        }
    }

    fn stmts(&mut self, body: &[Stmt]) {
        body.iter().for_each(|s| self.stmt(s));
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => self.mark_mentioned(Some(stmt), None),
            Stmt::Assign(a) => {
                let direct = a.targets.iter().all(|t| self.edits_param(t));
                for target in &a.targets {
                    self.target(target);
                }
                let ctx = if direct { Ctx::Read } else { Ctx::Flows };
                self.expr(&a.value, ctx);
                for target in &a.targets {
                    self.bind_target(target, &a.value);
                }
            }
            Stmt::AnnAssign(a) => {
                self.target(&a.target);
                if let Some(value) = &a.value {
                    self.expr(value, Ctx::Flows);
                    self.bind_target(&a.target, value);
                }
            }
            Stmt::AugAssign(a) => {
                self.mark(&a.target);
                self.target(&a.target);
                self.expr(&a.value, Ctx::Flows);
            }
            Stmt::Delete(d) => d.targets.iter().for_each(|t| self.target(t)),
            Stmt::Return(r) => {
                if let Some(value) = &r.value {
                    self.returned(value);
                }
            }
            Stmt::Raise(r) => r.exc.iter().for_each(|e| self.expr(e, Ctx::Flows)),
            Stmt::Expr(e) => {
                self.stored_by_call(&e.value);
                self.expr(&e.value, Ctx::Read);
            }
            Stmt::Assert(a) => self.expr(&a.test, Ctx::Read),
            other => self.block(other),
        }
    }

    // Loops, branches, `with`, `match` and `try`.
    fn block(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::For(f) => {
                self.target(&f.target);
                if !self.is_param(&f.iter) {
                    self.expr(&f.iter, Ctx::Flows);
                    self.bind_target(&f.target, &f.iter);
                }
                self.stmts(&f.body);
                self.stmts(&f.orelse);
            }
            Stmt::While(w) => {
                self.expr(&w.test, Ctx::Read);
                self.stmts(&w.body);
                self.stmts(&w.orelse);
            }
            Stmt::If(i) => {
                self.expr(&i.test, Ctx::Read);
                self.stmts(&i.body);
                for clause in &i.elif_else_clauses {
                    if let Some(test) = &clause.test {
                        self.expr(test, Ctx::Read);
                    }
                    self.stmts(&clause.body);
                }
            }
            Stmt::With(w) => {
                for item in &w.items {
                    self.expr(&item.context_expr, Ctx::Flows);
                    if let Some(target) = &item.optional_vars {
                        self.bind_target(target, &item.context_expr);
                    }
                }
                self.stmts(&w.body);
            }
            Stmt::Match(m) => {
                self.expr(&m.subject, Ctx::Flows);
                for case in &m.cases {
                    if let Some(guard) = &case.guard {
                        self.expr(guard, Ctx::Read);
                    }
                    self.stmts(&case.body);
                }
            }
            Stmt::Try(t) => {
                self.stmts(&t.body);
                for handler in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    self.stmts(&h.body);
                }
                self.stmts(&t.orelse);
                self.stmts(&t.finalbody);
            }
            _ => {}
        }
    }

    // `return param`, `return g(param) if n else param`: handed back as it is.
    fn returned(&mut self, value: &Expr) {
        match value {
            _ if self.is_param(value) => {}
            Expr::If(i) => {
                self.expr(&i.test, Ctx::Read);
                self.returned(&i.body);
                self.returned(&i.orelse);
            }
            Expr::BoolOp(b) => b.values.iter().for_each(|v| self.returned(v)),
            other => {
                // `return d.groupby(..)`: what it hands back refers to the parameter.
                let held = self.holds(other);
                self.mark_held(&held);
                self.expr(other, Ctx::Flows);
            }
        }
    }

    // `[d for d in (param,)]`: an element of what is iterated over, as a loop's target.
    fn comprehension(
        &mut self,
        elt: Option<&Expr>,
        value: Option<&Expr>,
        generators: &[ast::Comprehension],
    ) {
        for generator in generators {
            if !self.is_param(&generator.iter) {
                self.expr(&generator.iter, Ctx::Flows);
            }
            generator.ifs.iter().for_each(|i| self.expr(i, Ctx::Read));
        }
        for part in elt.into_iter().chain(value) {
            self.expr(part, Ctx::Flows);
        }
    }

    // `param["c"] = ..`, `param.loc[..] = ..`, `param.columns = ..`: edits the summary follows.
    fn edits_param(&self, target: &Expr) -> bool {
        match target {
            Expr::Subscript(s) => self.is_param(&s.value) || self.edits_param(&s.value),
            Expr::Attribute(a) => {
                self.is_param(&a.value)
                    && (a.attr.as_str() == "columns" || ACCESSORS.contains(&a.attr.as_str()))
            }
            _ => false,
        }
    }

    fn target(&mut self, target: &Expr) {
        // `e["c"] = ..` with `e` holding a parameter, `ident(d)["c"] = ..`.
        if !matches!(target, Expr::Name(_)) {
            let held = self.holds(target);
            self.mark_held(&held);
        }
        if self.edits_param(target) {
            if let Expr::Subscript(s) = target {
                self.expr(&s.slice, Ctx::Read);
            }
            return;
        }
        match target {
            Expr::Name(_) => {}
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.target(e)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.target(e)),
            Expr::Starred(s) => self.target(&s.value),
            other => self.expr(other, Ctx::Read),
        }
    }

    fn attribute(&mut self, a: &ast::ExprAttribute) {
        match () {
            // `param._df`, `param.obj`: the frame's own internals, or what a grouping holds.
            _ if (self.is_param(&a.value) || self.held(&a.value).is_some())
                && (a.attr.starts_with('_') && !a.attr.starts_with("__")
                    || BACK_REFERENCES.contains(&a.attr.as_str())) =>
            {
                self.mark(&a.value);
                let held = self.holds(&a.value);
                self.mark_held(&held);
            }
            // `ins = param.insert`: a changing method taken off it, called elsewhere.
            _ if self.is_param(&a.value)
                && (CHANGING.contains(&a.attr.as_str())
                    || HANDING_SELF.contains(&a.attr.as_str())) =>
            {
                self.mark(&a.value);
            }
            _ => self.expr(&a.value, Ctx::Read),
        }
    }

    fn expr(&mut self, expr: &Expr, ctx: Ctx) {
        if let Some(frame) = indirectly_changed_by(expr, self.resolve) {
            self.mark(frame);
            if let Some(i) = self.held(frame) {
                self.changed[i] = true;
            }
        }
        match expr {
            Expr::Name(_) if ctx == Ctx::Flows => {
                self.mark(expr);
                if let Some(i) = self.held(expr) {
                    self.changed[i] = true;
                }
            }
            Expr::List(l) => l.elts.iter().for_each(|e| self.expr(e, Ctx::Flows)),
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.expr(e, Ctx::Flows)),
            Expr::Set(s) => s.elts.iter().for_each(|e| self.expr(e, Ctx::Flows)),
            Expr::Dict(d) => d.items.iter().for_each(|item| {
                if let Some(key) = &item.key {
                    self.expr(key, Ctx::Flows);
                }
                self.expr(&item.value, Ctx::Flows);
            }),
            Expr::Starred(s) => self.expr(&s.value, Ctx::Flows),
            Expr::Named(n) => self.expr(&n.value, Ctx::Flows),
            Expr::If(i) => {
                self.expr(&i.test, Ctx::Read);
                self.expr(&i.body, Ctx::Flows);
                self.expr(&i.orelse, Ctx::Flows);
            }
            Expr::BoolOp(b) => b.values.iter().for_each(|v| self.expr(v, ctx)),
            Expr::Await(a) => self.expr(&a.value, ctx),
            Expr::Yield(y) => y.value.iter().for_each(|v| self.expr(v, Ctx::Flows)),
            Expr::YieldFrom(y) => self.expr(&y.value, Ctx::Flows),
            // `lambda: param.insert(..)`: changes it when called; `lambda: param`: gives it out.
            Expr::Lambda(l)
                if may_change_through(expr, self.resolve) || self.gives_out(&l.body) =>
            {
                self.mark_mentioned(None, Some(expr));
            }
            Expr::ListComp(c) => self.comprehension(Some(&c.elt), None, &c.generators),
            Expr::SetComp(c) => self.comprehension(Some(&c.elt), None, &c.generators),
            Expr::Generator(c) => self.comprehension(Some(&c.elt), None, &c.generators),
            Expr::DictComp(c) => {
                self.comprehension(c.key.as_deref(), Some(&c.value), &c.generators);
            }
            Expr::Call(c) => {
                self.call(c);
                // `pd.concat([d, d])`: a container written out for a call that only reads it.
                let reads = self.reading_call(c);
                for argument in &c.arguments.args {
                    match argument {
                        Expr::List(l) if reads => {
                            l.elts.iter().for_each(|e| self.expr(e, Ctx::Read))
                        }
                        Expr::Tuple(t) if reads => {
                            t.elts.iter().for_each(|e| self.expr(e, Ctx::Read))
                        }
                        other => self.expr(other, Ctx::Read),
                    }
                }
                for keyword in &c.arguments.keywords {
                    self.expr(&keyword.value, Ctx::Read);
                }
            }
            Expr::Attribute(a) => self.attribute(a),
            Expr::Subscript(s) => {
                self.expr(&s.value, Ctx::Read);
                self.expr(&s.slice, Ctx::Read);
            }
            _ => {
                struct Children<'s, 'p>(&'s mut ParamScan<'p>);
                impl<'a> Visitor<'a> for Children<'_, '_> {
                    fn visit_expr(&mut self, expr: &'a Expr) {
                        self.0.expr(expr, Ctx::Read);
                    }
                }
                ast_visitor::walk_expr(&mut Children(self), expr);
            }
        }
    }
}
