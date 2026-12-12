//! Expressions: whether each use only looks at a value, hands it to a call, or lets it go.

use super::*;

fn is_literal(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::List(_) | Expr::Tuple(_) | Expr::Set(_) | Expr::Dict(_)
    )
}

impl<'a> Uses<'a> {
    pub(super) fn expr(&mut self, expr: &'a Expr, how: How) {
        // `m.frame.groupby(..).obj["c"] = ..`, `m.frame.where(lambda d: d.insert(..))`,
        // `g.obj` for `g = m.frame.groupby(..)`.
        self.back_reference(expr);
        // `[m.frame.groupby("a")]`: what refers back to the frame kept elsewhere.
        if how == How::Escape {
            if let Some(frame) = frame_ops::holder_of(expr) {
                self.expr(frame, How::Escape);
            }
        }
        match expr {
            Expr::Attribute(a) => self.attribute(a, how),
            Expr::Name(n) => self.name(n, how),
            Expr::Call(call) => {
                // `{"a": m.frame}.items()`: the items of a container written out, handed out.
                if let Expr::Attribute(f) = &*call.func {
                    if is_literal(&f.value) {
                        self.expr(&f.value, How::Escape);
                    }
                }
                self.call(call, how);
            }
            // `[m.frame] * 2`, `[m.frame] + xs`: a container holding the frame.
            Expr::BinOp(b) if is_literal(&b.left) || is_literal(&b.right) => {
                self.expr(&b.left, How::Escape);
                self.expr(&b.right, How::Escape);
            }
            Expr::Subscript(s) => {
                // `(m.frame,)[0]`: an item of a container written out is what it was given.
                let literal = matches!(&*s.value, Expr::List(_) | Expr::Tuple(_) | Expr::Dict(_));
                self.expr(&s.value, if literal { how } else { How::Read });
                self.expr(&s.slice, How::Read);
            }
            Expr::BoolOp(b) => b.values.iter().for_each(|v| self.expr(v, how)),
            Expr::List(l) => self.elements(&l.elts, how),
            Expr::Tuple(t) => self.elements(&t.elts, how),
            Expr::Set(s) => self.elements(&s.elts, how),
            Expr::Dict(d) => {
                for item in &d.items {
                    if let Some(key) = &item.key {
                        self.expr(key, How::Read);
                    }
                    self.expr(&item.value, contained(how));
                }
            }
            Expr::If(i) => {
                self.expr(&i.test, How::Read);
                self.expr(&i.body, how);
                self.expr(&i.orelse, how);
            }
            Expr::Starred(s) => self.expr(&s.value, How::Escape),
            Expr::Named(n) => self.expr(&n.value, How::Escape),
            Expr::Lambda(l) => {
                let defaults = l
                    .parameters
                    .iter()
                    .flat_map(|p| p.iter_non_variadic_params());
                for default in defaults.filter_map(|p| p.default()) {
                    self.expr(default, How::Escape);
                }
                self.expr(&l.body, How::Escape);
            }
            Expr::ListComp(c) => self.comprehension(&c.elt, &c.generators),
            Expr::SetComp(c) => self.comprehension(&c.elt, &c.generators),
            Expr::Generator(c) => self.comprehension(&c.elt, &c.generators),
            Expr::DictComp(c) => {
                if let Some(key) = &c.key {
                    self.expr(key, How::Read);
                }
                self.comprehension(&c.value, &c.generators);
            }
            Expr::Await(a) => self.expr(&a.value, How::Escape),
            Expr::Yield(y) => {
                if let Some(value) = &y.value {
                    self.expr(value, How::Escape);
                }
            }
            Expr::YieldFrom(y) => self.expr(&y.value, How::Escape),
            // Comparisons, arithmetic, f-strings and the like only look at their operands.
            other => {
                let mut children = Children(self);
                ast_visitor::walk_expr(&mut children, other);
            }
        }
    }

    fn attribute(&mut self, a: &'a ast::ExprAttribute, how: How) {
        let attr = a.attr.as_str();
        let owner = self.owner(&a.value);
        if how == How::Escape {
            self.mark(owner, attr, a.range().start());
        }
        if attr == "__dict__" {
            self.mark(owner, ANY_FIELD, a.range().start());
        }
        // `df.loc`, `df.columns`, `df.values`: changing these changes `df`.
        let part = (INDEXERS.contains(&attr) || FRAME_PARTS.contains(&attr)) && how != How::Read;
        // `df.insert`, `df.__setitem__` taken off the frame, not called here: called elsewhere.
        let inner = if part || listed(CHANGING_METHODS, attr) {
            How::Escape
        } else {
            How::Read
        };
        self.expr(&a.value, inner);
    }

    fn name(&mut self, n: &'a ast::ExprName, how: How) {
        // `reduce(getattr, ["frame"], m)`: reaches attributes by computed name.
        if matches!(n.id.as_str(), "getattr" | "setattr" | "delattr") {
            self.mark(None, ANY_FIELD, n.range().start());
        }
        if how == How::Escape {
            let name = n.id.as_str();
            if self.positions_of == Some(name) {
                self.positions.push(n.range().start());
            }
            self.escaped_names.insert(name);
        }
    }

    fn elements(&mut self, elements: &'a [Expr], how: How) {
        for element in elements {
            self.expr(element, contained(how));
        }
    }

    fn comprehension(&mut self, element: &'a Expr, generators: &'a [ast::Comprehension]) {
        self.expr(element, How::Escape);
        for generator in generators {
            self.target(&generator.target, false);
            self.expr(&generator.iter, How::Escape);
            for condition in &generator.ifs {
                self.expr(condition, How::Read);
            }
        }
    }

    // What `name`, handed to a frame as a callable, is.
    pub(super) fn callable(&self, name: &str, depth: usize) -> frame_ops::Callable {
        use frame_ops::Callable;
        if let Some(value) = self.bound.get(name).filter(|_| depth < 4) {
            return match value {
                Expr::Lambda(_) => {
                    let resolve = |n: &str| self.callable(n, depth + 1);
                    if frame_ops::may_change_through(value, &resolve) {
                        Callable::Changes
                    } else {
                        Callable::Looks
                    }
                }
                Expr::Name(n) => self.callable(n.id.as_str(), depth + 1),
                Expr::Attribute(_) | Expr::Call(_) => Callable::Unknown,
                _ => Callable::Other,
            };
        }
        if let Some((name, def)) = self.functions.get_key_value(name) {
            let changes = *self
                .changing
                .borrow_mut()
                .entry(name)
                .or_insert_with(|| frame_ops::changes_first_param(def));
            return if changes {
                Callable::Changes
            } else {
                Callable::Looks
            };
        }
        if self.imported.contains(name) {
            Callable::Unknown
        } else {
            Callable::Other
        }
    }

    // `getattr(g, "obj")`, `getattr(m.frame.groupby(..), "obj")`.
    fn got_back_reference(&mut self, c: &'a ast::ExprCall) {
        if !matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "getattr") {
            return;
        }
        let [held, Expr::StringLiteral(s), ..] = c.arguments.args.as_ref() else {
            return;
        };
        let attr = s.value.to_str();
        if !attr.starts_with('_') && !frame_ops::BACK_REFERENCES.contains(&attr) {
            return;
        }
        if let Some(frame) = frame_ops::holder_of(held) {
            self.expr(frame, How::Escape);
        }
        if let Expr::Name(n) = held {
            if self.aliases.contains_key(n.id.as_str()) {
                self.name(n, How::Escape);
            }
        }
    }

    pub(super) fn back_reference(&mut self, expr: &'a Expr) {
        if let Expr::Call(c) = expr {
            self.got_back_reference(c);
        }
        let resolve = |name: &str| self.callable(name, 0);
        if let Some(frame) = frame_ops::indirectly_changed_by(expr, &resolve) {
            self.expr(frame, How::Escape);
        }
        if let Expr::Attribute(a) = expr {
            let attr = a.attr.as_str();
            let back = attr.starts_with('_') && !attr.starts_with("__")
                || frame_ops::BACK_REFERENCES.contains(&attr);
            if let (true, Expr::Name(n)) = (back, &*a.value) {
                if self.aliases.contains_key(n.id.as_str()) {
                    self.name(n, How::Escape);
                }
            }
        }
    }

    // `how`: what is done with the call's result.
    fn call(&mut self, call: &'a ast::ExprCall, how: How) {
        self.dynamic_marks(call, how);
        if self.by_name(call, how) {
            return;
        }
        let pure = match &*call.func {
            Expr::Name(f) => listed(PURE_CALLS, f.id.as_str()),
            Expr::Attribute(f) => listed(PURE_CALLS, f.attr.as_str()),
            _ => false,
        };
        match &*call.func {
            Expr::Attribute(method) => {
                // `**options` may hold `inplace=True`.
                let read_only = listed(READ_ONLY_METHODS, method.attr.as_str())
                    && !call.arguments.keywords.iter().any(|k| match &k.arg {
                        Some(a) => {
                            a.as_str() == IN_PLACE
                                && !matches!(k.value, Expr::BooleanLiteral(ref b) if !b.value)
                        }
                        None => true,
                    });
                // `g.size()` for `g = m.frame.groupby(..)`: the grouping's own methods leave
                // the frame be; `g.obj` and a changing callable handed on are caught apart.
                let held = (matches!(&*method.value, Expr::Name(n) if self.holders.contains(n.id.as_str()))
                    || frame_ops::holder_of(&method.value).is_some())
                    && !listed(CHANGING_METHODS, method.attr.as_str());
                let how = if read_only || held {
                    How::Read
                } else {
                    How::Escape
                };
                self.expr(&method.value, how);
            }
            func => self.expr(func, How::Read),
        }
        for argument in &call.arguments.args {
            self.argument(argument, pure);
        }
        // `"..".format(**locals())`: the mapping only read.
        let formats = matches!(&*call.func, Expr::Attribute(f) if matches!(f.attr.as_str(), "format" | "format_map"));
        for keyword in &call.arguments.keywords {
            match &keyword.arg {
                Some(_) => self.argument(&keyword.value, pure),
                None if formats => self.expr(&keyword.value, How::Read),
                None => self.expr(&keyword.value, How::Escape),
            }
        }
    }

    fn argument(&mut self, argument: &'a Expr, pure: bool) {
        // `gtag(g)`: what the frame hands out, handed on.
        if !pure {
            if let Expr::Name(n) = argument {
                if self.holders.contains(n.id.as_str()) {
                    self.name(n, How::Escape);
                }
            }
        }
        // A container written out in the call may come back from it (`sorted([df])[0]`).
        let how = match argument {
            Expr::Attribute(_) | Expr::Name(_) if pure => How::Read,
            Expr::Attribute(_) | Expr::Name(_) => How::Pass,
            _ => How::Escape,
        };
        self.expr(argument, how);
    }

    // `exec(..)`, `vars(obj)`, `m.__init__(df)`, `type(m)(..)`, `importlib.import_module(..)`:
    // attributes reached or set by name, on objects of any class unless the call says.
    fn dynamic_marks(&mut self, call: &'a ast::ExprCall, how: How) {
        let at = call.range().start();
        let args = &call.arguments.args;
        // `type("T", (MemberFrame,), {..})`: a class made at run time.
        let made_class =
            matches!(&*call.func, Expr::Name(t) if t.id.as_str() == "type") && args.len() == 3;
        let type_of = matches!(&*call.func, Expr::Call(inner)
            if matches!(&*inner.func, Expr::Name(t) if t.id.as_str() == "type"));
        if is_unpickled(call) || made_class || type_of {
            return self.mark(None, ANY_FIELD, at);
        }
        let (name, receiver) = match &*call.func {
            Expr::Name(f) => (f.id.as_str(), None),
            Expr::Attribute(f) => (f.attr.as_str(), Some(&*f.value)),
            _ => return,
        };
        match (name, receiver) {
            // `"..".format(**locals())`: the namespace only looked at.
            ("locals" | "globals", None) if how == How::Read => {}
            // `vars(parser.parse_args())`: an argparse namespace.
            ("vars", None) if args.first().is_some_and(parsed_arguments) => {}
            ("vars", None) => {
                let owner = args.first().and_then(|a| self.owner(a));
                self.mark(owner, ANY_FIELD, at);
            }
            // `attrgetter("name")`: only the attributes named; `methodcaller("upper")`: only a
            // method that changes its object.
            ("attrgetter" | "methodcaller", _)
                if args.iter().all(|a| a.is_string_literal_expr()) =>
            {
                for attr in args.iter().filter_map(ast_extract::extract_string_literal) {
                    let attr = attr.split('.').next().unwrap_or(attr);
                    match name {
                        "attrgetter" => self.mark(None, attr, at),
                        _ if listed(CHANGING_METHODS, attr) || attr.starts_with("__") => {
                            self.mark(None, ANY_FIELD, at);
                        }
                        _ => {}
                    }
                }
            }
            // `object.__getattribute__(m, "frame")`, `inspect.getattr_static(m, name)`: an
            // attribute fetched by name, as `getattr` does.
            ("__getattribute__" | "__getattr__" | "getattr_static", _) => {
                let named = args.iter().find_map(ast_extract::extract_string_literal);
                self.mark(None, named.unwrap_or(ANY_FIELD), at);
            }
            // `inspect.getmembers(m)`, `m.__getstate__()`, `m.__reduce_ex__(2)`: every field.
            ("getmembers" | "__getstate__" | "__reduce__" | "__reduce_ex__", _) => {
                self.mark(None, ANY_FIELD, at);
            }
            // `super().__init__(..)`, `Base.__init__(self, ..)`: this object's own construction.
            ("__init__", Some(r)) if calls_super(r) || is_self(args.first()) => {}
            // `Model.model_validate(data)`: an object of that class, with any fields.
            (
                "model_validate"
                | "model_validate_json"
                | "model_construct"
                | "parse_obj"
                | "_make",
                Some(Expr::Name(class)),
            ) if class.id.starts_with(|c: char| c.is_ascii_uppercase()) => {
                self.mark(Some(class.id.as_str()), ANY_FIELD, at);
            }
            // A copy without changes holds the same frames, whose uses are followed anyway; with
            // `update={"n": ..}`, only the fields named change.
            ("model_copy", Some(_)) => self.copy_updates(call, at),
            // `object.__setattr__(self, k, v)`: only this object's attributes.
            ("__setattr__" | "__delattr__", Some(_)) => {
                let owner = args.first().and_then(|a| self.owner(a));
                self.mark(owner, ANY_FIELD, at);
            }
            (name, None) if listed(DYNAMIC_NAMES, name) || self.dynamic.contains(name) => {
                self.mark(None, ANY_FIELD, at);
            }
            (name, Some(_)) if listed(DYNAMIC_METHODS, name) => self.mark(None, ANY_FIELD, at),
            _ => {}
        }
    }

    // `getattr(obj, "frame")`, `setattr(obj, name, ..)`, `delattr(obj, "frame")`: the attribute
    // the call names, or any when it is computed.
    fn by_name(&mut self, call: &'a ast::ExprCall, how: How) -> bool {
        let Expr::Name(f) = &*call.func else {
            return false;
        };
        let function = f.id.as_str();
        if !matches!(function, "getattr" | "setattr" | "delattr") {
            return false;
        }
        let at = call.range().start();
        let args = &call.arguments.args;
        let owner = args.first().and_then(|a| self.owner(a));
        // `setattr(obj, "frame", ..)` is a store; `getattr(obj, "frame")` is the attribute.
        match (
            function,
            args.get(1).and_then(ast_extract::extract_string_literal),
        ) {
            ("getattr", Some(attr)) if how == How::Escape => self.mark(owner, attr, at),
            ("delattr", Some(attr)) => self.mark(owner, attr, at),
            (_, Some(_)) => {}
            // `getattr(obj, key)` only looked at.
            ("getattr", None) if how == How::Read => {}
            (_, None) => self.mark(owner, ANY_FIELD, at),
        }
        for (i, argument) in args.iter().enumerate() {
            let how = if i == 2 { How::Escape } else { How::Read };
            self.expr(argument, how);
        }
        true
    }
}

// `pickle.loads(..)`, `joblib.load(..)`: an object with whatever fields it was saved with.
fn is_unpickled(call: &ast::ExprCall) -> bool {
    let Expr::Attribute(f) = &*call.func else {
        return false;
    };
    let module = matches!(&*f.value, Expr::Name(m)
        if matches!(m.id.as_str(), "pickle" | "joblib" | "dill" | "cloudpickle" | "shelve" | "torch"));
    module && matches!(f.attr.as_str(), "load" | "loads" | "open")
}

impl<'a> Uses<'a> {
    fn copy_updates(&mut self, call: &'a ast::ExprCall, at: TextSize) {
        for keyword in &call.arguments.keywords {
            if keyword.arg.as_ref().is_some_and(|a| a.as_str() != "update") {
                continue;
            }
            let keys: Option<Vec<&'a str>> = match &keyword.value {
                Expr::Dict(d) => d
                    .items
                    .iter()
                    .map(|item| {
                        item.key
                            .as_ref()
                            .and_then(ast_extract::extract_string_literal)
                    })
                    .collect(),
                _ => None,
            };
            match keys {
                Some(keys) => keys.into_iter().for_each(|k| self.mark(None, k, at)),
                None => self.mark(None, ANY_FIELD, at),
            }
        }
    }
}

fn calls_super(receiver: &Expr) -> bool {
    matches!(receiver, Expr::Call(c) if matches!(&*c.func, Expr::Name(s) if s.id.as_str() == "super"))
}

fn is_self(argument: Option<&Expr>) -> bool {
    matches!(argument, Some(Expr::Name(n)) if n.id.as_str() == "self")
}

fn parsed_arguments(argument: &Expr) -> bool {
    matches!(argument, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(f)
        if matches!(f.attr.as_str(), "parse_args" | "parse_known_args" | "parse_intermixed_args")))
}
