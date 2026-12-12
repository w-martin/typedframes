//! Frames changed through what they hand out or a callable they hand themselves to.

use super::indirect_scan::{followed_call, summarized_call, Scan};
use super::*;
use crate::frame_ops::{
    changes_operand, gives_back_param, grouping, holder_of, may_change_through, styled, Callable,
};

impl Linter {
    // `df.groupby(..).obj["c"] = ..`, `df.where(lambda d: d.insert(..))`, `df._df.insert_column(..)`,
    // `g = df.groupby(..)` then `g.obj` or `helper(g)`, `f = lambda d: d.insert(..)` then `f(df)`,
    // `k == df` with a hook that changes its operand: the frame's columns are unknown from here.
    pub(super) fn forget_frames_changed_indirectly(&mut self, stmt: &Stmt) {
        self.note_names(stmt);
        if self.variables.is_empty() {
            self.note_handed_out(stmt);
            return;
        }
        let mut scan = Scan {
            linter: self,
            forget: Vec::new(),
            escaped: Vec::new(),
            summarized: summarized_call(stmt),
            followed: followed_call(stmt),
        };
        scan.stmt(stmt);
        let Scan {
            forget, escaped, ..
        } = scan;
        self.indirect.escaped_holders.extend(escaped);
        // `df = df.pipe(g)`: rebinding the name is followed as such.
        let rebound: Vec<&str> = match stmt {
            Stmt::Assign(a) => a
                .targets
                .iter()
                .filter_map(Expr::as_name_expr)
                .map(|n| n.id.as_str())
                .collect(),
            Stmt::AnnAssign(a) => a
                .target
                .as_name_expr()
                .map(|n| n.id.as_str())
                .into_iter()
                .collect(),
            _ => Vec::new(),
        };
        for name in forget {
            if rebound.contains(&name.as_str()) {
                continue;
            }
            self.open_frames.remove(&name);
            self.variables.remove(&name);
            self.indirect.handed_out.retain(|_, frame| *frame != name);
        }
        self.note_handed_out(stmt);
    }

    // Imported names, operand hooks that change what they are handed, and names bound to a
    // callable that may change what it is given.
    fn note_names(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::ImportFrom(i) => {
                for alias in &i.names {
                    let local = alias.asname.as_ref().unwrap_or(&alias.name);
                    self.indirect.imported_callables.insert(local.to_string());
                }
            }
            Stmt::FunctionDef(def) if changes_operand(def) || changing_setter(def) => {
                self.indirect.operand_hooks = true;
            }
            _ => {}
        }
        let (targets, value): (Vec<&Expr>, Option<&Expr>) = match stmt {
            Stmt::Assign(a) => (a.targets.iter().collect(), Some(&a.value)),
            Stmt::AnnAssign(a) => (vec![&*a.target], a.value.as_deref()),
            _ => return,
        };
        let changing = value.is_some_and(|v| self.callable_value(v));
        let returning = matches!(value, Some(Expr::Lambda(l)) if gives_back_param(l));
        for target in &targets {
            if let Expr::Name(n) = target {
                if returning {
                    self.indirect.returning_callables.insert(n.id.to_string());
                } else {
                    self.indirect.returning_callables.remove(n.id.as_str());
                }
            }
        }
        for target in targets {
            match target {
                Expr::Name(n) if changing => {
                    self.indirect.changing_callables.insert(n.id.to_string());
                }
                Expr::Name(n) => {
                    self.indirect.changing_callables.remove(n.id.as_str());
                }
                // `fs = [lambda d: d.insert(..)]`, `box.f = add`: called from where it is kept.
                _ if changing => self.indirect.callables_at_large = true,
                _ => {}
            }
        }
        if let Some(Expr::List(_) | Expr::Tuple(_) | Expr::Dict(_) | Expr::Set(_)) = value {
            let mut lambdas = LambdaFinder(self, false);
            lambdas.visit_expr(value.expect("matched"));
            if lambdas.1 {
                self.indirect.callables_at_large = true;
            }
        }
    }

    // Whether `value`, bound to a name, is a callable that may change what it is given.
    pub(super) fn callable_value(&self, value: &Expr) -> bool {
        let resolve = |name: &str| self.callable(name);
        match value {
            Expr::Lambda(_) => may_change_through(value, &resolve),
            Expr::Name(n) => matches!(self.callable(n.id.as_str()), Callable::Changes),
            Expr::Call(c) => match &*c.func {
                Expr::Name(f) if f.id.as_str() == "partial" => c
                    .arguments
                    .args
                    .first()
                    .is_none_or(|a| self.callable_value(a)),
                Expr::Name(f) => f.id.chars().next().is_some_and(char::is_uppercase),
                _ => false,
            },
            _ => false,
        }
    }

    // What `name`, used as a callable, is.
    pub(super) fn callable(&self, name: &str) -> Callable {
        if self.indirect.changing_callables.contains(name) {
            return Callable::Changes;
        }
        let key = (None, name.to_string());
        if let Some(summary) = self
            .helper_summaries
            .get(&key)
            .or_else(|| self.imported_summaries.get(&key))
        {
            return if summary.in_place.is_empty() {
                Callable::Looks
            } else {
                Callable::Changes
            };
        }
        if self.indirect.imported_callables.contains(name) {
            Callable::Unknown
        } else {
            Callable::Other
        }
    }

    // `g = df.groupby(..)`, `h = g`, `g: object = df.style`: names bound to what a tracked
    // frame hands out, to the frame.
    fn note_handed_out(&mut self, stmt: &Stmt) {
        let (targets, value): (Vec<&Expr>, &Expr) = match stmt {
            Stmt::Assign(a) => (a.targets.iter().collect(), &a.value),
            Stmt::AnnAssign(a) => match &a.value {
                Some(value) => (vec![&*a.target], value),
                None => return,
            },
            _ => return,
        };
        let frame = self.held_frame(value);
        let styled = styled(value) || self.styled_call(value);
        let grouped = grouping(value) || self.grouped_selection(value);
        for target in targets {
            let Expr::Name(target) = target else {
                continue;
            };
            let name = target.id.to_string();
            self.indirect.handed_out.remove(&name);
            self.indirect.styled_holders.remove(&name);
            self.indirect.grouped_holders.remove(&name);
            // A grouping or styler, not a frame, wherever its frame is: `g[["a"]]` selects
            // within the grouping.
            let holder = frame.as_ref().is_some_and(|f| *f != name);
            if holder || styled || grouped || holder_of(value).is_some() {
                self.variables.remove(&name);
                self.open_frames.remove(&name);
            }
            if styled {
                self.indirect.styled_holders.insert(name.clone());
            }
            if grouped {
                self.indirect.grouped_holders.insert(name.clone());
            }
            if let Some(frame) = frame.as_ref().filter(|_| holder) {
                self.indirect.handed_out.insert(name, frame.clone());
            }
        }
    }

    // The tracked frame `expr` holds a reference back to: `df.groupby(..)`, `g` for a name
    // bound to one, `g[["a"]]`, `df.style.format(..)`.
    pub(super) fn held_frame(&self, expr: &Expr) -> Option<String> {
        if let Expr::Name(n) = expr {
            return self.indirect.handed_out.get(n.id.as_str()).cloned();
        }
        // `t = s.format(..)`: a styler's methods give the styler back.
        if self.styled_call(expr) {
            let Expr::Call(c) = expr else { return None };
            let Expr::Attribute(f) = &*c.func else {
                return None;
            };
            return self.held_frame(&f.value);
        }
        if let Expr::If(i) = expr {
            return self
                .held_frame(&i.body)
                .or_else(|| self.held_frame(&i.orelse));
        }
        if self.grouped_selection(expr) {
            let Expr::Subscript(s) = expr else {
                return None;
            };
            return self.held_frame(&s.value);
        }
        match holder_of(expr)? {
            Expr::Name(frame) if self.variables.contains_key(frame.id.as_str()) => {
                Some(frame.id.to_string())
            }
            Expr::Name(holder) => self.indirect.handed_out.get(holder.id.as_str()).cloned(),
            _ => None,
        }
    }
}

impl Linter {
    fn grouped_selection(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Subscript(s) => match &*s.value {
                Expr::Name(n) => self.indirect.grouped_holders.contains(n.id.as_str()),
                inner => self.grouped_selection(inner),
            },
            _ => false,
        }
    }
}

// A property setter (`@p.setter`) that may change the value it is given.
fn changing_setter(def: &ast::StmtFunctionDef) -> bool {
    let setter = def
        .decorator_list
        .iter()
        .any(|d| matches!(&d.expression, Expr::Attribute(a) if a.attr.as_str() == "setter"));
    let Some(value) = def.parameters.args.get(1) else {
        return false;
    };
    setter
        && (crate::frame_ops::columns_may_change(def, value.parameter.name.as_str())
            || crate::frame_ops::summarize_helper(def).is_some_and(|s| !s.in_place.is_empty())
            || crate::frame_ops::changes_operand_body(def, value.parameter.name.as_str()))
}

struct LambdaFinder<'l>(&'l Linter, bool);

impl<'a> Visitor<'a> for LambdaFinder<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if self.0.callable_value(expr) {
            self.1 = true;
        }
        ast_visitor::walk_expr(self, expr);
    }
}
