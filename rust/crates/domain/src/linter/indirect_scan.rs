//! One statement's ways of changing a tracked frame without naming it in an edit.

use super::*;
use crate::frame_ops::{indirectly_changed_by, Callable, BACK_REFERENCES};
use ruff_text_size::TextRange;

// Calls that only look at what they are given, a holder included.
pub(super) const LOOKING: &[&str] = &["id", "isinstance", "len", "print", "repr", "str", "type"];

// A frame's dunders that only look at it.
pub(super) const READING_DUNDERS: &[&str] = &[
    "__array__",
    "__contains__",
    "__eq__",
    "__getitem__",
    "__iter__",
    "__len__",
    "__repr__",
    "__str__",
];

// Frame methods that change it, or hand it to a callable, wherever the bound method is called.
pub(super) const BOUND_CHANGING: &[&str] = &[
    "__delitem__",
    "__setitem__",
    "drop_in_place",
    "insert",
    "insert_column",
    "mask",
    "pipe",
    "pop",
    "replace_column",
    "update",
    "where",
];

pub(super) struct Scan<'l> {
    pub(super) linter: &'l Linter,
    // Frames whose columns are unknown after the statement.
    pub(super) forget: Vec<String>,
    // Frames something they hand out was stored into another object (`box.g = g`).
    pub(super) escaped: Vec<String>,
    // The call a helper summary is applied to: the statement's own value.
    pub(super) summarized: Option<TextRange>,
    // The call whose result is dropped or bound to plain names (followed by `given_back`).
    pub(super) followed: Option<TextRange>,
}

// `f(df)`, `e = f(df)`, `e: T = await f(df)`: a call whose result is dropped or only named.
pub(super) fn followed_call(stmt: &Stmt) -> Option<TextRange> {
    let mut value = match stmt {
        Stmt::Expr(e) => &*e.value,
        Stmt::Assign(a) if a.targets.iter().all(Expr::is_name_expr) => &*a.value,
        Stmt::AnnAssign(a) if a.target.is_name_expr() => a.value.as_deref()?,
        _ => return None,
    };
    loop {
        match value {
            Expr::Await(a) => value = &a.value,
            // `pick(df).copy()`: the result is only read.
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(f)
                    if f.value.is_call_expr()
                        && super::indirect_state::reading_method(&f.attr, c) =>
                {
                    value = &f.value;
                }
                _ => break,
            },
            _ => break,
        }
    }
    value.is_call_expr().then(|| value.range())
}

// `f(df)`, `x = f(df)`, `return await f(df)`: where a helper's summary is applied.
pub(super) fn summarized_call(stmt: &Stmt) -> Option<TextRange> {
    let mut value = match stmt {
        Stmt::Expr(e) => &*e.value,
        Stmt::Assign(a) => &*a.value,
        Stmt::AnnAssign(a) => a.value.as_deref()?,
        Stmt::Return(r) => r.value.as_deref()?,
        _ => return None,
    };
    while let Expr::Await(a) = value {
        value = &a.value;
    }
    value.is_call_expr().then(|| value.range())
}

impl Scan<'_> {
    pub(super) fn tracked(&self, name: &str) -> bool {
        self.linter.variables.contains_key(name)
    }

    pub(super) fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Assign(a) => {
                for target in &a.targets {
                    self.target(target, &a.value);
                }
                let plain = a.targets.iter().all(Expr::is_name_expr);
                // `box.g = g`: followed as an escaped holder.
                if plain || !a.value.is_name_expr() || self.linter.held_frame(&a.value).is_none() {
                    self.expr(&a.value, !plain);
                }
            }
            Stmt::AnnAssign(a) => {
                if let Some(value) = &a.value {
                    self.target(&a.target, value);
                    self.expr(value, !a.target.is_name_expr());
                }
            }
            Stmt::AugAssign(a) => {
                self.target(&a.target, &a.value);
                self.expr(&a.value, true);
            }
            Stmt::Delete(d) => {
                for target in &d.targets {
                    self.edited_through(target);
                }
            }
            // `for k, sub in g:` iterates groups, copies of the frame's rows.
            Stmt::For(f) if self.linter.held_frame(&f.iter).is_some() => self.expr(&f.iter, false),
            Stmt::For(f) => self.expr(&f.iter, true),
            Stmt::Return(_) => {}
            Stmt::With(w) => w
                .items
                .iter()
                .for_each(|i| self.expr(&i.context_expr, true)),
            other => {
                for expr in own_expressions(other) {
                    self.expr(expr, false);
                }
            }
        }
    }

    // A store into `target` of `value`.
    fn target(&mut self, target: &Expr, value: &Expr) {
        match target {
            Expr::Name(_) => {}
            Expr::Attribute(_) | Expr::Subscript(_) => {
                self.edited_through(target);
                if let Some(frame) = self.linter.held_frame(value) {
                    self.escaped.push(frame);
                }
                // `k[0] = df`, `k.p = df` with a hook that may change what it is handed.
                if self.linter.indirect.operand_hooks {
                    self.operand(value);
                }
            }
            _ => {
                if let Some(frame) = self.linter.held_frame(value) {
                    self.forget.push(frame);
                }
            }
        }
        self.expr(target, false);
    }

    // `ix[..] = ..` for `ix = df.loc`, `g.obj[..] = ..`, `box.g.obj[..] = ..`.
    fn edited_through(&mut self, target: &Expr) {
        let mut base = target;
        loop {
            if let Some(frame) = self.linter.held_frame(base) {
                self.forget.push(frame);
                return;
            }
            // `ident(df)["c"] = ..`, `(e := df)["c"] = ..`, `xs[0]["c"] = ..` for `xs = [df]`,
            // `next(it)["c"] = ..`: the frame itself.
            if !base.is_name_expr() {
                self.forget.extend(self.linter.aliased_frames(base));
                self.forget.extend(self.linter.loose_frames(base));
            }
            base = match base {
                Expr::Subscript(s) => &s.value,
                Expr::Attribute(a) => &a.value,
                Expr::Call(c) => &c.func,
                _ => return,
            };
        }
    }

    fn operand(&mut self, expr: &Expr) {
        if let Expr::Name(n) = expr {
            if self.tracked(n.id.as_str()) {
                self.forget.push(n.id.to_string());
            }
        }
    }

    fn attribute(&mut self, a: &ast::ExprAttribute) {
        let attr = a.attr.as_str();
        let private = attr.starts_with('_') && !attr.starts_with("__");
        let reaches = private || BACK_REFERENCES.contains(&attr);
        // `df._mgr`, `df._df.insert_column(..)`: the frame's own internals.
        if let Expr::Name(frame) = &*a.value {
            if private && self.tracked(frame.id.as_str()) {
                self.forget.push(frame.id.to_string());
            }
        }
        if reaches {
            match self.linter.held_frame(&a.value) {
                Some(frame) => self.forget.push(frame),
                // `box.g.obj` once a holder was stored on another object.
                None if !a.value.is_name_expr() => {
                    self.forget
                        .extend(self.linter.indirect.escaped_holders.iter().cloned());
                }
                None => {}
            }
        }
        // `ins = df.insert`, `partial(df.where, ..)`: called elsewhere.
        if let Expr::Name(frame) = &*a.value {
            if BOUND_CHANGING.contains(&attr) && self.tracked(frame.id.as_str()) {
                self.forget.push(frame.id.to_string());
            }
        }
        self.expr(&a.value, false);
    }

    // `escaping`: the value goes somewhere this scan does not follow.
    fn expr(&mut self, expr: &Expr, escaping: bool) {
        let linter = self.linter;
        let resolve = |name: &str| linter.callable(name);
        if let Some(Expr::Name(frame)) = indirectly_changed_by(expr, &resolve) {
            let name = frame.id.as_str();
            if self.tracked(name) {
                self.forget.push(name.to_string());
            }
            self.forget
                .extend(self.linter.indirect.handed_out.get(name).cloned());
        }
        if escaping {
            if let Some(frame) = self.linter.held_frame(expr) {
                self.forget.push(frame);
            }
        }
        match expr {
            Expr::Attribute(a) => self.attribute(a),
            Expr::Call(c) => self.call(expr, c),
            Expr::Subscript(s) => {
                self.expr(&s.value, false);
                self.expr(&s.slice, false);
            }
            Expr::Compare(c) => {
                if self.linter.indirect.operand_hooks {
                    c.operands.iter().for_each(|e| self.operand(e));
                }
                c.operands.iter().for_each(|e| self.expr(e, false));
            }
            Expr::BinOp(b) => {
                if self.linter.indirect.operand_hooks {
                    self.operand(&b.left);
                    self.operand(&b.right);
                }
                self.expr(&b.left, false);
                self.expr(&b.right, false);
            }
            Expr::Lambda(l) => {
                // `lambda: g`: a holder captured, given out when called.
                let mut captured = Captured(self.linter, Vec::new());
                captured.visit_expr(&l.body);
                self.forget.extend(captured.1);
            }
            Expr::Named(n) => self.expr(&n.value, true),
            // `[tag(d) for d in [df]]`: frames the items may be, handed to code the element runs.
            Expr::ListComp(_) | Expr::SetComp(_) | Expr::DictComp(_) | Expr::Generator(_)
                if self.linter.calls_code(expr) =>
            {
                self.forget.extend(self.comprehended_frames(expr));
                let mut children = Children(self, true);
                ast_visitor::walk_expr(&mut children, expr);
            }
            _ => {
                let children_escape = matches!(
                    expr,
                    Expr::List(_)
                        | Expr::Tuple(_)
                        | Expr::Set(_)
                        | Expr::Dict(_)
                        | Expr::Starred(_)
                        | Expr::If(_)
                        | Expr::BoolOp(_)
                        | Expr::Yield(_)
                        | Expr::YieldFrom(_)
                        | Expr::Await(_)
                        | Expr::ListComp(_)
                        | Expr::SetComp(_)
                        | Expr::DictComp(_)
                        | Expr::Generator(_)
                );
                let mut children = Children(self, children_escape || escaping);
                ast_visitor::walk_expr(&mut children, expr);
            }
        }
    }

    // `df.rename(**kw)` may be in place; `df.__init__(..)` remakes the frame.
    pub(super) fn remade(&self, call: &ast::ExprCall) -> Option<String> {
        let Expr::Attribute(f) = &*call.func else {
            return None;
        };
        let Expr::Name(frame) = &*f.value else {
            return None;
        };
        let unpacked = call.arguments.keywords.iter().any(|k| k.arg.is_none())
            || call.arguments.args.iter().any(Expr::is_starred_expr);
        let dunder = f.attr.starts_with("__") && !READING_DUNDERS.contains(&f.attr.as_str());
        (self.tracked(frame.id.as_str()) && (unpacked || dunder)).then(|| frame.id.to_string())
    }

    fn call(&mut self, expr: &Expr, call: &ast::ExprCall) {
        self.forget.extend(self.changed_by_call(call));
        let summarized = self.summarized == Some(call.range());
        let given = || {
            call.arguments
                .args
                .iter()
                .chain(call.arguments.keywords.iter().map(|k| &k.value))
                .flat_map(|a| self.linter.contained_frames(a))
                .collect::<Vec<_>>()
        };
        // `map(tag, [df])`, `Thread(target=tag, args=(df,))`, `partial(tag, df)`: a callable of
        // the project handed on with frames may be called with them.
        let handed_callable = call
            .arguments
            .args
            .iter()
            .chain(call.arguments.keywords.iter().map(|k| &k.value))
            .any(|a| self.linter.changing_project_callable(a));
        if handed_callable
            || self.linter.unresolved_project_call(
                expr,
                call,
                summarized,
                self.followed != Some(call.range()),
            )
        {
            self.forget.extend(given());
        }
        let looking = matches!(&*call.func, Expr::Name(f) if LOOKING.contains(&f.id.as_str()));
        let frames_given = || {
            call.arguments
                .args
                .iter()
                .map(|a| match a {
                    Expr::Starred(s) => &*s.value,
                    other => other,
                })
                .chain(call.arguments.keywords.iter().map(|k| &k.value))
                .flat_map(|a| match a {
                    Expr::List(l) => l.elts.iter().collect::<Vec<_>>(),
                    Expr::Tuple(t) => t.elts.iter().collect(),
                    other => vec![other],
                })
                .filter_map(|a| a.as_name_expr().map(|n| n.id.to_string()))
                .collect::<Vec<_>>()
        };
        // `f(df)`, `f(d=df)`, `f(*[df])` for `f = lambda d: d.insert(..)`; `(lambda d: ..)(df)`;
        // `fs[0](df)` once a changing callable is kept in a container.
        // `isinstance(df, T)` with a metaclass hook that may change what it checks.
        let hooked = self.linter.indirect.operand_hooks
            && matches!(&*call.func, Expr::Name(f) if matches!(f.id.as_str(), "isinstance" | "issubclass"));
        let changes = hooked
            || match &*call.func {
                // A direct call of a helper is followed through its summary, or through what the
                // module's function does to each parameter (`unresolved_project_call`).
                Expr::Name(f) => {
                    let name = f.id.as_str();
                    self.linter.indirect.changing_callables.contains(name)
                        || !summarized
                            && !self.linter.indirect.call_params.contains_key(name)
                            && self.linter.callable(name) == Callable::Changes
                }
                Expr::Lambda(_) => self.linter.callable_value(&call.func),
                Expr::Attribute(_) => false,
                _ => self.linter.indirect.callables_at_large,
            };
        if changes {
            for name in frames_given() {
                if self.tracked(&name) {
                    self.forget.push(name);
                }
            }
        }
        match &*call.func {
            Expr::Attribute(f) => self.expr(&f.value, false),
            func => self.expr(func, false),
        }
        for argument in &call.arguments.args {
            self.expr(argument, !looking);
        }
        for keyword in &call.arguments.keywords {
            self.expr(&keyword.value, !looking);
        }
    }
}

struct Children<'s, 'l>(&'s mut Scan<'l>, bool);

impl<'a> Visitor<'a> for Children<'_, '_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        self.0.expr(expr, self.1);
    }
}

struct Captured<'l>(&'l Linter, Vec<String>);

impl<'a> Visitor<'a> for Captured<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        self.1.extend(self.0.held_frame(expr));
        ast_visitor::walk_expr(self, expr);
    }
}
