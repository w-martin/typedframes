//! Following a block of statements: what its names stand for, what it returns, and what a
//! loop over a folder fills.

use super::*;
use std::collections::HashSet;

/// What a loop over a folder's files fills, keyed by file name: the module's globals, or the
/// instance's attributes.
pub(super) enum Fill {
    Globals,
    SelfAttrs,
}

pub(super) struct Walk<'a> {
    module_path: &'a Path,
    pub(super) names: HashMap<String, Sym>,
    returns: Vec<Sym>,
    pub(super) fills: Vec<(Fill, Keyed)>,
    // Files written, moved or removed.
    pub(super) written: Vec<PathBuf>,
    // Names a nested function sets (`global`, `nonlocal`): whenever it runs.
    pinned: HashSet<String>,
    // Tables filled from a folder's files, in order.
    filled: Vec<String>,
}

impl<'a> Walk<'a> {
    pub(super) fn new(module_path: &'a Path, names: HashMap<String, Sym>) -> Self {
        Walk {
            module_path,
            names,
            returns: Vec::new(),
            fills: Vec::new(),
            written: Vec::new(),
            pinned: HashSet::new(),
            filled: Vec::new(),
        }
    }

    /// Follows `body`, the module's or a function's.
    pub(super) fn run(&mut self, body: &[Stmt]) {
        self.pinned = super::rebinds::set_from_inside(body);
        for name in &self.pinned {
            self.names.insert(name.clone(), Sym::Unknown);
        }
        self.stmts(body);
    }

    fn eval(&self, expr: &Expr) -> Sym {
        Env {
            module_path: self.module_path,
            names: &self.names,
        }
        .eval(expr)
    }

    pub(super) fn stmts(&mut self, body: &[Stmt]) {
        for stmt in body {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        for name in super::rebinds::walrus_targets(stmt) {
            self.unbind(name);
        }
        match stmt {
            Stmt::FunctionDef(f) => self.unbind(f.name.as_str()),
            Stmt::ClassDef(c) => self.unbind(c.name.as_str()),
            Stmt::Import(_) | Stmt::ImportFrom(_) => self.imported(stmt),
            Stmt::Assign(a) => {
                for target in &a.targets {
                    self.assign(target, &a.value);
                }
            }
            Stmt::AnnAssign(a) => {
                if let Some(value) = &a.value {
                    self.assign(&a.target, value);
                }
            }
            Stmt::Expr(e) => self.call_stmt(&e.value),
            // Changed after it was bound: no longer what it was bound to.
            Stmt::AugAssign(a) => self.forget(&a.target),
            Stmt::Delete(d) => d.targets.iter().for_each(|t| self.forget(t)),
            Stmt::Return(r) => {
                let sym = r.value.as_ref().map_or(Sym::Unknown, |v| self.eval(v));
                self.returns.push(sym);
            }
            Stmt::For(f) => self.for_loop(f),
            Stmt::With(w) => {
                for item in &w.items {
                    if let Some(vars) = &item.optional_vars {
                        let sym = self.eval(&item.context_expr);
                        self.bind(vars, sym);
                    }
                }
                self.stmts(&w.body);
            }
            Stmt::If(i) => {
                let mut branches = vec![i.body.as_slice()];
                branches.extend(i.elif_else_clauses.iter().map(|c| c.body.as_slice()));
                let exhaustive = i.elif_else_clauses.last().is_some_and(|c| c.test.is_none());
                self.branches(&branches, exhaustive);
            }
            // A handler, a loop's body or a case may run or not: each is a branch.
            Stmt::Try(t) => {
                let handlers = t.handlers.iter().map(|h| {
                    let ast::ExceptHandler::ExceptHandler(h) = h;
                    h.body.as_slice()
                });
                let mut branches = vec![t.body.as_slice()];
                branches.extend(handlers);
                self.branches(&branches, false);
                // Deleted when its handler ends.
                for handler in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    if let Some(name) = &h.name {
                        self.unbind(name.as_str());
                    }
                }
                self.stmts(&t.orelse);
                self.stmts(&t.finalbody);
            }
            Stmt::While(_) | Stmt::Match(_) => {
                self.branches(&super::refs::nested_bodies(stmt), false);
                for name in super::rebinds::captured_by_cases(stmt) {
                    self.unbind(name);
                }
            }
            _ => {}
        }
    }

    // Each branch runs from the same names; a name the branches leave differently stands for
    // none of the things they bound it to.
    fn branches(&mut self, branches: &[&[Stmt]], exhaustive: bool) {
        let before = self.names.clone();
        let mut outcomes = Vec::new();
        for body in branches {
            self.names = before.clone();
            self.stmts(body);
            outcomes.push(std::mem::take(&mut self.names));
        }
        if !exhaustive {
            outcomes.push(before);
        }
        let mut merged = outcomes.pop().unwrap_or_default();
        for outcome in outcomes {
            for (name, sym) in &mut merged {
                if outcome.get(name) != Some(sym) {
                    *sym = Sym::Unknown;
                }
            }
            for name in outcome.keys() {
                merged.entry(name.clone()).or_insert(Sym::Unknown);
            }
        }
        self.names = merged;
    }

    fn assign(&mut self, target: &Expr, value: &Expr) {
        let sym = self.eval(value);
        match target {
            Expr::Subscript(sub) => {
                let key = self.eval(&sub.slice);
                if !self.fill(&sub.value, key, sym) {
                    self.forget(&sub.value);
                }
            }
            _ => self.bind(target, sym),
        }
    }

    // `target`, or the container whose item it is, stands for nothing it was bound to.
    fn forget(&mut self, target: &Expr) {
        let name = match target {
            Expr::Subscript(sub) => return self.forget(&sub.value),
            Expr::Name(n) => n.id.to_string(),
            Expr::Attribute(a) => match paths::dotted(a) {
                Some(dotted) => {
                    self.unbind_root(&dotted);
                    dotted
                }
                None => return,
            },
            _ => return,
        };
        if self.names.contains_key(&name) {
            self.names.insert(name, Sym::Unknown);
        }
    }

    fn bind(&mut self, target: &Expr, sym: Sym) {
        let name = match target {
            Expr::Name(n) => n.id.to_string(),
            Expr::Attribute(a) => match paths::dotted(a) {
                Some(dotted) => {
                    self.unbind_root(&dotted);
                    dotted
                }
                None => return,
            },
            Expr::Tuple(t) => {
                for element in &t.elts {
                    self.bind(element, Sym::Unknown);
                }
                return;
            }
            Expr::List(l) => {
                for element in &l.elts {
                    self.bind(element, Sym::Unknown);
                }
                return;
            }
            Expr::Starred(s) => return self.bind(&s.value, Sym::Unknown),
            _ => return,
        };
        if self.pinned.contains(&name) {
            self.names.insert(name, Sym::Unknown);
            return;
        }
        // Unknown is what a missing name stands for; it only needs storing to shadow one.
        if sym != Sym::Unknown || self.names.contains_key(&name) {
            self.names.insert(name, sym);
        }
    }

    fn for_loop(&mut self, for_stmt: &ast::StmtFor) {
        let iterated = self.eval(&for_stmt.iter);
        let element = match iterated {
            paths @ Sym::Paths { .. } => paths,
            _ => Sym::Unknown,
        };
        // The body runs any number of times, and leaves the target bound to the last element.
        let before = self.names.clone();
        let filled_before = self.filled.len();
        self.bind(&for_stmt.target, element);
        self.stmts(&for_stmt.body);
        // `for p in folder.glob(..): Q[p.stem] = p.read_text()`: a table of every file.
        let filled: HashSet<String> = self.filled.drain(filled_before..).collect();
        if let Expr::Name(n) = &*for_stmt.target {
            if !before.contains_key(n.id.as_str()) {
                self.names.remove(n.id.as_str());
            }
        }
        for (name, sym) in &mut self.names {
            if before.get(name) != Some(sym) && !filled.contains(name) {
                *sym = Sym::Unknown;
            }
        }
        for name in before.keys() {
            self.names.entry(name.clone()).or_insert(Sym::Unknown);
        }
        self.stmts(&for_stmt.orelse);
    }

    // `env.loader = ..` sets `a.b.c`: `a` and `a.b` are no longer what they were made as.
    fn unbind_root(&mut self, dotted: &str) {
        let ends = dotted.match_indices('.').map(|(at, _)| at);
        for end in ends.collect::<Vec<_>>() {
            self.unbind(&dotted[..end]);
        }
    }

    // A name no longer what it was bound to.
    fn unbind(&mut self, name: &str) {
        if self.names.contains_key(name) {
            self.names.insert(name.to_string(), Sym::Unknown);
        }
    }

    // `import x as NAME`, `from m import *`: may bind any name again.
    fn imported(&mut self, stmt: &Stmt) {
        let names: Vec<&str> = match stmt {
            Stmt::Import(i) => i
                .names
                .iter()
                .map(|a| match &a.asname {
                    Some(asname) => asname.as_str(),
                    None => a.name.as_str().split('.').next().unwrap_or_default(),
                })
                .collect(),
            Stmt::ImportFrom(i) => i
                .names
                .iter()
                .map(|a| a.asname.as_ref().unwrap_or(&a.name).as_str())
                .collect(),
            _ => Vec::new(),
        };
        if names.contains(&"*") {
            self.names.values_mut().for_each(|sym| *sym = Sym::Unknown);
        }
        names.into_iter().for_each(|name| self.unbind(name));
    }

    // `setattr(self, key, text)`, `self.__dict__.update(table)`, `globals().update(table)`.
    fn call_stmt(&mut self, expr: &Expr) {
        let Expr::Call(call) = expr else {
            return;
        };
        let args = &call.arguments.args;
        match &*call.func {
            Expr::Name(f) if f.id.as_str() == "setattr" && args.len() == 3 => {
                let (key, value) = (self.eval(&args[1]), self.eval(&args[2]));
                self.fill(&args[0], key, value);
            }
            Expr::Attribute(m) if m.attr.as_str() == "update" && args.len() == 1 => {
                match self.eval(&args[0]) {
                    Sym::Table(keyed) => self.fill_table(&m.value, keyed),
                    _ => self.forget(&m.value),
                }
            }
            Expr::Attribute(m)
                if matches!(
                    m.attr.as_str(),
                    "update" | "pop" | "popitem" | "setdefault" | "clear" | "__setitem__"
                ) =>
            {
                self.forget(&m.value);
            }
            Expr::Attribute(m)
                if matches!(
                    m.attr.as_str(),
                    "write_text"
                        | "write_bytes"
                        | "unlink"
                        | "rename"
                        | "replace"
                        | "touch"
                        | "symlink_to"
                        | "hardlink_to"
                ) =>
            {
                if let Sym::Path(path) = self.eval(&m.value) {
                    self.written.push(path);
                }
            }
            _ => {}
        }
    }

    // Whether `container[key] = value` fills it from a folder.
    fn fill(&mut self, container: &Expr, key: Sym, value: Sym) -> bool {
        let (
            Sym::Key {
                prefix,
                suffix,
                hole,
            },
            Sym::Text {
                files,
                hole: Some(filled),
            },
        ) = (key, value)
        else {
            return false;
        };
        if hole != filled {
            return false;
        }
        let keyed = Keyed {
            files,
            key_prefix: prefix,
            key_suffix: suffix,
        };
        self.fill_table(container, keyed);
        true
    }

    fn fill_table(&mut self, container: &Expr, keyed: Keyed) {
        match container {
            Expr::Name(n) if n.id.as_str() == "self" => self.fills.push((Fill::SelfAttrs, keyed)),
            Expr::Name(n) => {
                self.names.insert(n.id.to_string(), Sym::Table(keyed));
                self.filled.push(n.id.to_string());
            }
            Expr::Call(c) if matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "globals") => {
                self.fills.push((Fill::Globals, keyed));
            }
            Expr::Attribute(a) if a.attr.as_str() == "__dict__" => {
                if matches!(&*a.value, Expr::Name(n) if n.id.as_str() == "self") {
                    self.fills.push((Fill::SelfAttrs, keyed));
                }
            }
            Expr::Attribute(a) => {
                if let Some(dotted) = paths::dotted(a) {
                    self.names.insert(dotted, Sym::Table(keyed));
                }
            }
            _ => {}
        }
    }

    /// The SQL every return gives, when they agree: its files, and the hole naming the file.
    pub(super) fn returned_text(&self) -> Option<(Files, Option<String>)> {
        let first = self.returns.first()?;
        if self.returns.iter().any(|r| r != first) {
            return None;
        }
        match first {
            Sym::Text { files, hole } => Some((files.clone(), hole.clone())),
            _ => None,
        }
    }
}
