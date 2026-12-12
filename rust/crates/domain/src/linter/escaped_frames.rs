//! Frames stored on an object or in a container (`box.d = df`, `self.df = df`, `xs = [df]`,
//! `ns = SimpleNamespace(d=df)`): code that reaches that object may change them.

use super::escape_reach::{
    container_maker, is_literal_container, statement_expressions, store_root, uses_root, Keys,
    RunsCode,
};
use super::*;
use ruff_python_ast::visitor::Visitor;

// Calls that build a container of what they are given.
pub(super) const CONTAINER_MAKERS: &[&str] = &[
    "ChainMap",
    "OrderedDict",
    "SimpleNamespace",
    "defaultdict",
    "deque",
    "dict",
    "frozenset",
    "list",
    "set",
    "tuple",
];

// Methods that put what they are given in their object.
pub(super) const STORING: &[&str] = &[
    "add",
    "append",
    "appendleft",
    "extend",
    "insert",
    "push",
    "put",
    "put_nowait",
    "set",
    "setdefault",
    "update",
];

// Builtins that run no code of the project when given frames, strings and numbers.
pub(super) const PLAIN_BUILTINS: &[&str] = &["isinstance", "len", "print", "repr", "str", "type"];

// Where frames are stored.
#[derive(Default)]
pub(crate) struct Escapes {
    // The name each store is reached through, whether it is a list, tuple, set or dict the
    // function made itself (iterating it runs no code), and the frame.
    pub(super) stores: Vec<(String, bool, String)>,
    // Names the function being visited bound itself: only code they are handed to reaches them.
    pub(super) local: std::collections::HashSet<String>,
    // Names it declares `global` or `nonlocal`: any code may reach them.
    shared: std::collections::HashSet<String>,
}

impl Escapes {
    // The frames stored in `root`.
    pub(super) fn stored_in(&self, root: &str) -> Vec<String> {
        self.stores
            .iter()
            .filter(|(r, _, _)| r == root)
            .map(|(_, _, f)| f.clone())
            .collect()
    }
}

impl Linter {
    // Forgets frames stored where this statement may reach them, then notes what it stores.
    pub(super) fn follow_escaped_frames(&mut self, stmt: &Stmt) {
        if self.escapes.stores.is_empty()
            && self.variables.is_empty()
            && self.open_frames.is_empty()
        {
            return;
        }
        let in_function = self.current_function.is_some();
        let runs_code = !self.escapes.stores.is_empty() && self.may_run_code(stmt);
        let forget: Vec<String> = self
            .escapes
            .stores
            .iter()
            .filter(|(root, container, _)| {
                let reachable = !in_function || !self.escapes.local.contains(root);
                reachable && runs_code || uses_root(stmt, root, *container)
            })
            .map(|(_, _, frame)| frame.clone())
            .collect();
        for frame in &forget {
            self.variables.remove(frame);
            self.open_frames.remove(frame);
        }
        self.escapes.stores.retain(|(_, _, f)| !forget.contains(f));
        for frame in self.hooked_frames(stmt) {
            self.variables.remove(&frame);
            self.open_frames.remove(&frame);
        }
        if let Stmt::Global(ast::StmtGlobal { names, .. })
        | Stmt::Nonlocal(ast::StmtNonlocal { names, .. }) = stmt
        {
            self.escapes
                .shared
                .extend(names.iter().map(ToString::to_string));
        }
        self.note_stores(stmt, in_function);
    }

    fn hook_changes(&self, name: &str) -> bool {
        if let Some(changes) = self.indirect.hooks.borrow().get(name) {
            return *changes;
        }
        let changes = self.project_callee_changes_any(&self.sql_module, &format!(".{name}"));
        self.indirect
            .hooks
            .borrow_mut()
            .insert(name.to_string(), changes);
        changes
    }

    // `k.p = df`, `k += df`, `K()[df]`: frames handed to a setter or operator of the project
    // that may change what it is given.
    fn hooked_frames(&self, stmt: &Stmt) -> Vec<String> {
        let (hooks, frames): (Vec<String>, Vec<String>) = match stmt {
            Stmt::Assign(a) => {
                let hooks = a
                    .targets
                    .iter()
                    .filter_map(Expr::as_attribute_expr)
                    .flat_map(|t| [t.attr.to_string(), "__setattr__".into(), "__set__".into()])
                    .collect();
                (hooks, self.contained_frames(&a.value))
            }
            Stmt::AugAssign(a)
                if !a
                    .target
                    .as_name_expr()
                    .is_some_and(|n| self.tracked(n.id.as_str())) =>
            {
                let op =
                    a.op.dunder()
                        .trim_start_matches("__")
                        .trim_end_matches("__")
                        .to_string();
                let hooks = [
                    format!("__i{op}__"),
                    format!("__{op}__"),
                    format!("__r{op}__"),
                ]
                .into();
                (hooks, self.contained_frames(&a.value))
            }
            _ if !self.hook_changes("__getitem__")
                && !self.hook_changes("__setitem__")
                && !self.hook_changes("__delitem__")
                && !self.hook_changes("__class_getitem__") =>
            {
                return Vec::new();
            }
            _ => {
                let mut keys = Keys(self, Vec::new());
                for expr in statement_expressions(stmt) {
                    keys.visit_expr(expr);
                }
                (
                    vec![
                        "__getitem__".into(),
                        "__setitem__".into(),
                        "__delitem__".into(),
                        "__class_getitem__".into(),
                    ],
                    keys.1,
                )
            }
        };
        if frames.is_empty() || !hooks.iter().any(|h| self.hook_changes(h)) {
            return Vec::new();
        }
        frames
    }

    fn note_stores(&mut self, stmt: &Stmt, in_function: bool) {
        let (targets, value): (Vec<&Expr>, Option<&Expr>) = match stmt {
            Stmt::Assign(a) => (a.targets.iter().collect(), Some(&a.value)),
            Stmt::AnnAssign(a) => (vec![&*a.target], a.value.as_deref()),
            Stmt::AugAssign(a) => (vec![&*a.target], Some(&a.value)),
            Stmt::Expr(e) => {
                self.note_stored_by_call(&e.value);
                return;
            }
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) if in_function => {
                self.note_nested_code(stmt);
                return;
            }
            _ => return,
        };
        let held = value.map(|v| self.contained_frames(v)).unwrap_or_default();
        // `box.d = pick(df)` for a `pick` that may give the frame back.
        let mut frames = held.clone();
        frames.extend(value.map(|v| self.aliased_frames(v)).unwrap_or_default());
        for target in targets {
            match target {
                // `global LAST; LAST = df`: any code may reach it.
                Expr::Name(n) if self.escapes.shared.contains(n.id.as_str()) => {
                    for frame in &held {
                        self.escapes
                            .stores
                            .push((n.id.to_string(), false, frame.clone()));
                    }
                }
                Expr::Name(n) => {
                    let name = n.id.to_string();
                    if in_function {
                        self.escapes.local.insert(name.clone());
                    }
                    // `xs = [df]`: the container holds the frame, not a frame itself.
                    let container = value.is_some_and(|v| !v.is_name_expr());
                    let literal = value.is_some_and(plain_container);
                    for frame in held.iter().filter(|_| container) {
                        self.escapes
                            .stores
                            .push((name.clone(), literal, frame.clone()));
                    }
                }
                Expr::Attribute(_) | Expr::Subscript(_) => match store_root(target) {
                    // `df["c"] = ..` is an edit of the frame, not a store elsewhere.
                    Some(root) if !self.tracked(root) => {
                        for frame in &frames {
                            self.escapes
                                .stores
                                .push((root.to_string(), false, frame.clone()));
                        }
                    }
                    Some(_) => {}
                    None => {
                        for frame in &frames {
                            self.variables.remove(frame);
                            self.open_frames.remove(frame);
                        }
                    }
                },
                _ => {}
            }
        }
    }

    // `xs.append(df)`, `box.items.extend([df])`, `setattr(box, "d", df)`.
    fn note_stored_by_call(&mut self, expr: &Expr) {
        let Expr::Call(call) = expr else {
            return;
        };
        let receiver = match &*call.func {
            Expr::Attribute(f) if STORING.contains(&f.attr.as_str()) => &*f.value,
            // `heapq.heappush(h, df)`.
            Expr::Attribute(f)
                if matches!(f.attr.as_str(), "heappush" | "heappushpop" | "insort") =>
            {
                match call.arguments.args.first() {
                    Some(object) => object,
                    None => return,
                }
            }
            // `setattr(box, "d", df)`, `heappush(h, df)`.
            Expr::Name(f)
                if matches!(
                    f.id.as_str(),
                    "setattr" | "heappush" | "heappushpop" | "insort"
                ) =>
            {
                match call.arguments.args.first() {
                    Some(object) => object,
                    None => return,
                }
            }
            _ => return,
        };
        let Some(root) =
            store_root(receiver).or_else(|| receiver.as_name_expr().map(|n| n.id.as_str()))
        else {
            // `setattr(K(), "p", df)`: an object only the call's own code reaches.
            let frames: Vec<String> = call
                .arguments
                .args
                .iter()
                .flat_map(|a| self.contained_frames(a))
                .collect();
            self.forget_now(&frames);
            return;
        };
        if self.tracked(root) {
            return;
        }
        let container = self.escapes.stores.iter().any(|(r, c, _)| r == root && *c)
            || self.escapes.local.contains(root);
        let frames: Vec<String> = call
            .arguments
            .args
            .iter()
            .chain(call.arguments.keywords.iter().map(|k| &k.value))
            .flat_map(|a| self.contained_frames(a))
            .collect();
        for frame in frames {
            self.escapes
                .stores
                .push((root.to_string(), container, frame));
        }
    }

    // The tracked frames `value` holds: itself, the items of a container written out or built
    // by `dict(..)`/`SimpleNamespace(..)`, either side of `if`/`else`.
    pub(super) fn contained_frames(&self, value: &Expr) -> Vec<String> {
        match value {
            Expr::Name(n) if self.tracked(n.id.as_str()) => vec![n.id.to_string()],
            // `g = df.groupby(..)`: what a frame hands out holds the frame.
            Expr::Name(_) => self.held_frame(value).into_iter().collect(),
            Expr::List(l) => l
                .elts
                .iter()
                .flat_map(|e| self.contained_frames(e))
                .collect(),
            Expr::Tuple(t) => t
                .elts
                .iter()
                .flat_map(|e| self.contained_frames(e))
                .collect(),
            Expr::Set(s) => s
                .elts
                .iter()
                .flat_map(|e| self.contained_frames(e))
                .collect(),
            Expr::Dict(d) => d
                .items
                .iter()
                .flat_map(|i| self.contained_frames(&i.value))
                .collect(),
            Expr::Starred(s) => self.contained_frames(&s.value),
            Expr::If(i) => {
                let mut frames = self.contained_frames(&i.body);
                frames.extend(self.contained_frames(&i.orelse));
                frames
            }
            Expr::BoolOp(b) => b
                .values
                .iter()
                .flat_map(|v| self.contained_frames(v))
                .collect(),
            Expr::Named(n) => self.contained_frames(&n.value),
            // `lambda: df.insert(..)`, `lambda d=df: ..`: the frames its code may reach.
            Expr::Lambda(_) => self.mentioned_frames_in(value),
            Expr::ListComp(c) => self.generated_frames(&c.elt, &c.generators),
            Expr::SetComp(c) => self.generated_frames(&c.elt, &c.generators),
            Expr::Generator(c) => self.generated_frames(&c.elt, &c.generators),
            Expr::DictComp(c) => self.generated_frames(&c.value, &c.generators),
            Expr::Call(c) if container_maker(c) => c
                .arguments
                .args
                .iter()
                .chain(c.arguments.keywords.iter().map(|k| &k.value))
                .flat_map(|a| self.contained_frames(a))
                .collect(),
            _ => Vec::new(),
        }
    }

    // `[d for d in [df]]`: the frames the comprehension's items may be.
    fn generated_frames(&self, elt: &Expr, generators: &[ast::Comprehension]) -> Vec<String> {
        let mut frames = self.contained_frames(elt);
        frames.extend(
            generators
                .iter()
                .flat_map(|g| self.contained_frames(&g.iter)),
        );
        frames
    }

    // Whether the statement may run code of the project: a call other than a frame's method, a
    // reading module's function or a plain builtin given frames and constants, an attribute of
    // another object (a property), an operator, `with`, a loop over something else, `del`.
    fn may_run_code(&self, stmt: &Stmt) -> bool {
        if matches!(
            stmt,
            Stmt::With(_) | Stmt::Delete(_) | Stmt::FunctionDef(_) | Stmt::ClassDef(_)
        ) {
            return true;
        }
        let mut finder = RunsCode {
            linter: self,
            found: false,
        };
        for expr in statement_expressions(stmt) {
            finder.visit_expr(expr);
        }
        finder.found
    }

    pub(super) fn plain_value(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Name(n) => self.tracked(n.id.as_str()),
            Expr::Subscript(s) => self.plain_value(&s.value),
            Expr::Attribute(a) => self.plain_value(&a.value),
            Expr::StringLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_)
            | Expr::FString(_) => true,
            // `len(df)`, `df.head(3)`: what a looking builtin or a frame's method gives.
            Expr::Call(c) => {
                let known = match &*c.func {
                    Expr::Name(f) => PLAIN_BUILTINS.contains(&f.id.as_str()),
                    func => self.frame_rooted(func),
                };
                known
                    && c.arguments
                        .args
                        .iter()
                        .chain(c.arguments.keywords.iter().map(|k| &k.value))
                        .all(|a| self.plain_value(a))
            }
            Expr::List(l) => l.elts.iter().all(|e| self.plain_value(e)),
            Expr::Tuple(t) => t.elts.iter().all(|e| self.plain_value(e)),
            Expr::Dict(d) => d.items.iter().all(|i| {
                i.key.as_ref().is_some_and(|k| self.plain_value(k)) && self.plain_value(&i.value)
            }),
            _ => false,
        }
    }

    pub(super) fn tracked(&self, name: &str) -> bool {
        self.variables.contains_key(name) || self.open_frames.contains_key(name)
    }

    pub(super) fn frame_rooted(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Name(n) => {
                self.tracked(n.id.as_str())
                    || crate::frame_ops::READING_MODULES.contains(&n.id.as_str())
            }
            Expr::Attribute(a) => self.frame_rooted(&a.value),
            Expr::Subscript(s) => self.frame_rooted(&s.value),
            Expr::Call(c) => self.frame_rooted(&c.func),
            // `{"x": df}.items()`: a container written out runs no code of the project.
            Expr::List(_) | Expr::Tuple(_) | Expr::Set(_) | Expr::Dict(_) => true,
            _ => false,
        }
    }
}

// A list, tuple, set or dict written out with no lambda in it: iterating it runs no code.
fn plain_container(value: &Expr) -> bool {
    is_literal_container(value)
        && !ruff_python_ast::helpers::any_over_expr(value, &Expr::is_lambda_expr)
}
