//! Statements: what each does with the expressions it holds.

use super::*;

impl<'a> Uses<'a> {
    pub(super) fn stmts(&mut self, body: &'a [Stmt]) {
        for stmt in body {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(def) => self.function(def),
            Stmt::ClassDef(class) => self.class_def(class),
            Stmt::Assign(a) => match a.targets.as_slice() {
                [Expr::Name(n)] => self.bind(n.id.as_str(), &a.value),
                targets => {
                    let plain = targets.len() == 1;
                    targets.iter().for_each(|t| self.target(t, plain));
                    self.expr(&a.value, How::Escape);
                }
            },
            Stmt::AnnAssign(a) => match (&*a.target, &a.value) {
                (Expr::Name(n), Some(value)) => self.bind(n.id.as_str(), value),
                (target, Some(value)) => {
                    self.target(target, true);
                    self.expr(value, How::Escape);
                }
                _ => {}
            },
            Stmt::AugAssign(a) => {
                self.target(&a.target, false);
                self.expr(&a.value, How::Escape);
            }
            Stmt::Delete(d) => d.targets.iter().for_each(|t| self.target(t, false)),
            Stmt::Return(r) => {
                if let Some(value) = &r.value {
                    self.expr(value, How::Escape);
                }
            }
            Stmt::Raise(r) => {
                for e in r.exc.iter().chain(&r.cause) {
                    self.expr(e, How::Escape);
                }
            }
            Stmt::Assert(a) => {
                self.expr(&a.test, How::Read);
                if let Some(msg) = &a.msg {
                    self.expr(msg, How::Read);
                }
            }
            Stmt::Expr(e) => self.expr(&e.value, How::Read),
            Stmt::ImportFrom(i) => self.import_from(i),
            other => self.compound(other),
        }
    }

    fn class_def(&mut self, class: &'a ast::StmtClassDef) {
        for decorator in &class.decorator_list {
            self.expr(&decorator.expression, How::Escape);
        }
        for base in class.bases() {
            self.expr(base, How::Read);
        }
        for keyword in class.keywords() {
            self.expr(&keyword.value, How::Read);
        }
        let outer = (self.class, self.receiver);
        self.class = Some(class.name.as_str());
        self.receiver = None;
        self.stmts(&class.body);
        (self.class, self.receiver) = outer;
    }

    // Loops, branches, `with`, `match` and `try`: their parts, and the statements they hold.
    fn compound(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::For(f) => {
                self.target(&f.target, false);
                self.expr(&f.iter, How::Escape);
                self.stmts(&f.body);
                self.stmts(&f.orelse);
            }
            Stmt::While(w) => {
                self.expr(&w.test, How::Read);
                self.stmts(&w.body);
                self.stmts(&w.orelse);
            }
            Stmt::If(i) => {
                self.expr(&i.test, How::Read);
                self.stmts(&i.body);
                for clause in &i.elif_else_clauses {
                    if let Some(test) = &clause.test {
                        self.expr(test, How::Read);
                    }
                    self.stmts(&clause.body);
                }
            }
            Stmt::With(w) => {
                for item in &w.items {
                    self.expr(&item.context_expr, How::Escape);
                    if let Some(vars) = &item.optional_vars {
                        self.target(vars, false);
                    }
                }
                self.stmts(&w.body);
            }
            Stmt::Match(m) => {
                self.expr(&m.subject, How::Escape);
                for case in &m.cases {
                    self.pattern(&case.pattern);
                    if let Some(guard) = &case.guard {
                        self.expr(guard, How::Read);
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

    // `from dataclasses import replace as r`: a call of `r` rebuilds an object. `from pickle
    // import loads`: a call of `loads` makes objects with whatever fields they were saved with.
    fn import_from(&mut self, i: &'a ast::StmtImportFrom) {
        for alias in &i.names {
            self.imported
                .insert(alias.asname.as_ref().unwrap_or(&alias.name).as_str());
        }
        let module = i.module.as_ref().map_or("", |m| m.as_str());
        let unpickler = matches!(
            module.split('.').next().unwrap_or(module),
            "pickle" | "joblib" | "dill" | "cloudpickle" | "shelve" | "torch" | "marshal"
        );
        for alias in &i.names {
            if unpickler && matches!(alias.name.as_str(), "load" | "loads" | "open" | "Unpickler") {
                let local = alias.asname.as_ref().unwrap_or(&alias.name);
                self.dynamic.insert(local.as_str());
            }
            if let Some(asname) = &alias.asname {
                if matches!(alias.name.as_str(), "replace" | "evolve" | "setattr") {
                    self.dynamic.insert(asname.as_str());
                }
            }
        }
    }

    fn function(&mut self, def: &'a ast::StmtFunctionDef) {
        // `def add(d): ..` inside a function, handed to `m.frame.where(add)`: of a name defined
        // more than once, the one that may change what it is given.
        for stmt in &def.body {
            if let Stmt::FunctionDef(nested) = stmt {
                let changing = |d: &ast::StmtFunctionDef| frame_ops::changes_first_param(d);
                let keep = self
                    .functions
                    .get(nested.name.as_str())
                    .is_some_and(|known| changing(known) && !changing(nested));
                if !keep {
                    self.changing.borrow_mut().remove(nested.name.as_str());
                    self.functions.insert(nested.name.as_str(), nested);
                }
            }
        }
        // `isinstance(m.frame, C)`, `k == m.frame`, `m.frame in k`, `k + m.frame`: a hook
        // handed the frame that may change it.
        if frame_ops::changes_operand(def) {
            self.mark(None, ANY_FIELD, def.range().start());
        }
        for decorator in &def.decorator_list {
            self.expr(&decorator.expression, How::Escape);
        }
        let defaults = def.parameters.iter_non_variadic_params();
        for default in defaults.filter_map(|p| p.default()) {
            self.expr(default, How::Escape);
        }
        // A method's first parameter is its instance; nested functions see it too.
        let outer = self.receiver;
        if self.class.is_some() && self.receiver.is_none() && !held::is_static(def) {
            let mut params = def.parameters.iter_non_variadic_params();
            self.receiver = params.next().map(|p| p.parameter.name.as_str());
        }
        self.stmts(&def.body);
        self.receiver = outer;
    }

    // `name = value`: a local bound to an attribute is followed to its uses.
    fn bind(&mut self, name: &'a str, value: &'a Expr) {
        // `e = m.frame.pandera.add_schema(S)`: `e` is `m.frame`.
        if let Some(frame) = value.as_call_expr().and_then(frame_ops::identity_operand) {
            return self.bind(name, frame);
        }
        self.back_reference(value);
        // `g = m.frame.groupby("a")`, `s = m.frame.style`: `g` refers back to `m.frame`.
        let held = frame_ops::holder_of(value).and_then(|frame| frame.as_attribute_expr());
        if held.is_some() {
            self.holders.insert(name);
        }
        // `h = g[["a"]]`, `t = s.format(..)`: what a holder gives back refers to the same frame.
        let base = match value {
            Expr::Subscript(s) => Some(&*s.value),
            Expr::Call(c) => c.func.as_attribute_expr().map(|f| &*f.value),
            _ => None,
        };
        if let Some(Expr::Name(base)) = base {
            if self.holders.contains(base.id.as_str()) {
                self.holders.insert(name);
                if let Some(keys) = self.aliases.get(base.id.as_str()).cloned() {
                    self.aliases.entry(name).or_default().extend(keys);
                }
                self.expr(value, How::Read);
                return;
            }
        }
        if matches!(
            value,
            Expr::Lambda(_) | Expr::Name(_) | Expr::Attribute(_) | Expr::Call(_)
        ) {
            self.bound.insert(name, value);
        }
        let attribute = match value {
            _ if held.is_some() => held.map(|a| (a.attr.as_str(), &*a.value)),
            // `ins = df.insert`: a method that changes `df` wherever `ins` is called.
            Expr::Attribute(a)
                if !INDEXERS.contains(&a.attr.as_str())
                    && !listed(CHANGING_METHODS, a.attr.as_str()) =>
            {
                Some((a.attr.as_str(), &*a.value))
            }
            Expr::Call(c) => got_attribute(c),
            _ => None,
        };
        match attribute {
            Some((attr, receiver)) => {
                let key = (self.owner(receiver), attr);
                self.aliases
                    .entry(name)
                    .or_default()
                    .push((key, value.range().start()));
                self.expr(receiver, How::Read);
            }
            None => self.expr(value, How::Escape),
        }
    }

    // A target bound or deleted; `plain` for the only target of an `=`.
    pub(super) fn target(&mut self, target: &'a Expr, plain: bool) {
        match target {
            Expr::Name(_) => {}
            Expr::Attribute(a) => {
                if !plain {
                    self.mark(self.owner(&a.value), a.attr.as_str(), a.range().start());
                }
                self.expr(&a.value, How::Escape);
            }
            // `obj.frame["c"] = ..`, `df["c"] = ..`: a column added, as the stores note.
            Expr::Subscript(s) => {
                let column = ast_extract::extract_string_literal(&s.slice).is_some();
                let direct = match &*s.value {
                    Expr::Attribute(a) => !INDEXERS.contains(&a.attr.as_str()),
                    Expr::Name(_) => true,
                    _ => false,
                };
                let how = if plain && column && direct {
                    How::Read
                } else {
                    How::Escape
                };
                self.expr(&s.value, how);
                self.expr(&s.slice, How::Read);
            }
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.target(e, false)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.target(e, false)),
            Expr::Starred(s) => self.target(&s.value, false),
            other => self.expr(other, How::Escape),
        }
    }

    // `case MemberFrame(frame=f)`: the attribute bound to a name the checker does not follow.
    pub(super) fn pattern(&mut self, pattern: &'a ast::Pattern) {
        if let ast::Pattern::MatchClass(p) = pattern {
            if !p.arguments.patterns.is_empty() {
                self.mark(None, ANY_FIELD, p.range().start());
            }
            for keyword in &p.arguments.keywords {
                self.mark(None, keyword.attr.as_str(), keyword.range().start());
            }
        }
        let mut children = Children(self);
        ast_visitor::walk_pattern(&mut children, pattern);
    }
}
