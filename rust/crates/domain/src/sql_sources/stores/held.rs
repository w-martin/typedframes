//! Frames held in an object's field, or given as a parameter, and what the code does to them:
//! changes them in place, hands them to a call, or lets them escape to be changed elsewhere.

use super::*;

// Identity calls followed through bound names, which may refer to each other.
const MAX_IDENTITY_DEPTH: usize = 4;

// Accessors whose items are the frame's own: `df.loc[..] = ..` changes `df`.
pub(super) const INDEXERS: &[&str] = &["loc", "iloc", "at", "iat"];

// Calls that only look at a class handed to them.
pub(super) const LOOKS_AT_CLASS: &[&str] = &[
    "isinstance",
    "issubclass",
    "cast",
    "type",
    "NewType",
    "repr",
    "str",
    "print",
    "id",
    "hash",
    "hasattr",
    "getattr",
    "super",
    "fields",
    "is_dataclass",
];

/// Where a frame is held: an object's field, as the module names the object's class (empty
/// when unknown), or a parameter of the function being walked.
pub(super) enum Held<'a> {
    Field(String, String),
    Param(&'a str),
}

/// A call's callee, for `Forward`: `f`, `C.m` for a method of the enclosing class `C` called
/// through `self` or `cls`, `x.m` for a method or function reached through a name, `.m` through
/// anything else, and `?` when not spelled out.
pub(crate) fn callee_text(func: &Expr, class: Option<&str>) -> String {
    match func {
        Expr::Name(n) => n.id.to_string(),
        Expr::Attribute(a) => match (&*a.value, class) {
            (Expr::Name(n), Some(class)) if matches!(n.id.as_str(), "self" | "cls") => {
                format!("{class}.{}", a.attr)
            }
            (Expr::Name(n), _) => format!("{}.{}", n.id, a.attr),
            _ => format!(".{}", a.attr),
        },
        _ => "?".to_string(),
    }
}

pub(super) fn is_static(def: &ast::StmtFunctionDef) -> bool {
    def.decorator_list.iter().any(|d| match &d.expression {
        Expr::Name(n) => n.id.as_str() == "staticmethod",
        Expr::Attribute(a) => a.attr.as_str() == "staticmethod",
        _ => false,
    })
}

// `df.loc`, `df.iloc[..]`: `df`.
fn strip_indexers(expr: &Expr) -> (&Expr, bool) {
    match expr {
        Expr::Attribute(a) if INDEXERS.contains(&a.attr.as_str()) => (&a.value, true),
        _ => (expr, false),
    }
}

impl<'a> StoreScope<'a, '_> {
    // Where the frame `expr` stands for is held, when it is a field or parameter, directly
    // or through a local bound to one.
    pub(super) fn held(&self, expr: &'a Expr) -> Vec<Held<'a>> {
        self.held_at(expr, 0)
    }

    // `depth`: identity calls followed so far (`a = cast(T, b)`, `b = cast(T, a)` loop).
    fn held_at(&self, expr: &'a Expr, depth: usize) -> Vec<Held<'a>> {
        let identity = |value: &'a Expr| {
            let frame = value
                .as_call_expr()
                .and_then(crate::frame_ops::identity_operand);
            frame.filter(|_| depth < MAX_IDENTITY_DEPTH)
        };
        let (expr, _) = strip_indexers(expr);
        if let Some(held) = self.got_attribute(expr) {
            return vec![held];
        }
        // `m.frame.pandera.add_schema(S)`, `cast(T, m.frame)`: the frame itself.
        if let Some(frame) = identity(expr) {
            return self.held_at(frame, depth + 1);
        }
        match expr {
            // `rest[0]`, `kw["df"]`: an item of a parameter (`*rest`, `**kw`) is the caller's.
            Expr::Subscript(s) => match &*s.value {
                Expr::Name(n) => self
                    .variadic
                    .iter()
                    .find(|p| **p == n.id.as_str())
                    .map(|p| Held::Param(p))
                    .into_iter()
                    .collect(),
                _ => Vec::new(),
            },
            // `kw.get("d")`, `kw.pop("d")`: an item of `**kw`.
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(f) if matches!(f.attr.as_str(), "get" | "pop" | "setdefault") => {
                    match &*f.value {
                        Expr::Name(n) => self
                            .variadic
                            .iter()
                            .find(|p| **p == n.id.as_str())
                            .map(|p| Held::Param(p))
                            .into_iter()
                            .collect(),
                        _ => Vec::new(),
                    }
                }
                _ => Vec::new(),
            },
            Expr::Attribute(a) => self
                .class_of(&a.value)
                .map(|class| Held::Field(class, a.attr.to_string()))
                .into_iter()
                .collect(),
            Expr::Name(n) => {
                let name = n.id.as_str();
                let mut held: Vec<Held> = self
                    .aliased(expr)
                    .into_iter()
                    .filter_map(|a| Some(Held::Field(self.class_of(&a.value)?, a.attr.to_string())))
                    .collect();
                if let Some(param) = self.params.iter().find(|p| **p == name) {
                    held.push(Held::Param(param));
                }
                // `for f in frames:`: an item of a parameter.
                held.extend(
                    self.loop_items
                        .iter()
                        .filter(|(item, _)| *item == name)
                        .map(|(_, param)| Held::Param(param)),
                );
                match self.bound().values.get(name) {
                    Some(Expr::Name(bound)) => {
                        if let Some(param) = self.params.iter().find(|p| **p == bound.id.as_str()) {
                            held.push(Held::Param(param));
                        }
                    }
                    Some(value) => {
                        held.extend(self.got_attribute(value));
                        if let Some(frame) = identity(value) {
                            held.extend(self.held_at(frame, depth + 1));
                        }
                    }
                    None => {}
                }
                held
            }
            _ => Vec::new(),
        }
    }

    // `getattr(obj, "frame")`: `obj.frame`; `getattr(obj, name)`: any of its fields.
    fn got_attribute(&self, expr: &Expr) -> Option<Held<'a>> {
        let Expr::Call(call) = expr else {
            return None;
        };
        if !matches!(&*call.func, Expr::Name(f) if f.id.as_str() == "getattr") {
            return None;
        }
        let [receiver, field, ..] = &call.arguments.args[..] else {
            return None;
        };
        let field = ast_extract::extract_string_literal(field).unwrap_or(ANY_FIELD);
        Some(Held::Field(self.class_of(receiver)?, field.to_string()))
    }

    // The frame `expr` stands for changed in place, its field as `slot` gives.
    pub(super) fn changed(
        &mut self,
        expr: &'a Expr,
        slot: &dyn Fn(String) -> Slot,
        at: &impl Ranged,
    ) {
        let (base, indexed) = strip_indexers(expr);
        let mut held = self.held(expr);
        // `t[0]["c"] = ..`: an edit of an item of any parameter is an edit of the caller's.
        if let Expr::Subscript(s) = base {
            if let Expr::Name(n) = &*s.value {
                let param = self.params.iter().find(|p| **p == n.id.as_str());
                if !self.variadic.contains(&n.id.as_str()) {
                    held.extend(param.map(|p| Held::Param(p)));
                }
            }
        }
        for held in held {
            match held {
                Held::Field(class, field) if indexed => {
                    self.push(class, Slot::Changes(field), at, None);
                }
                Held::Field(class, field) => self.push(class, slot(field), at, None),
                Held::Param(param) => self.param_changed(param),
            }
        }
    }

    // Held by something else too, or handed back to the caller: may be changed anywhere.
    pub(super) fn escaped(&mut self, expr: &'a Expr, at: &impl Ranged) {
        self.changed(expr, &Slot::Changes, at);
    }

    // `return d`, `return d if n else d.head()`, `return (d, 1)`: each part that may be the
    // frame. A parameter is the caller's own again; a field escapes.
    pub(super) fn returned(&mut self, expr: &'a Expr, at: &impl Ranged) {
        match expr {
            Expr::If(i) => {
                self.returned(&i.body, at);
                self.returned(&i.orelse, at);
            }
            Expr::BoolOp(b) => b.values.iter().for_each(|v| self.returned(v, at)),
            Expr::Named(n) => self.returned(&n.value, at),
            Expr::Await(a) => self.returned(&a.value, at),
            Expr::Starred(s) => self.returned(&s.value, at),
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.returned(e, at)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.returned(e, at)),
            Expr::Set(s) => s.elts.iter().for_each(|e| self.returned(e, at)),
            Expr::Dict(d) => d.items.iter().for_each(|i| self.returned(&i.value, at)),
            // `return weakref.proxy(d)`: the parameter itself, reached through the proxy.
            Expr::Call(c) if crate::frame_ops::proxies(c) => {
                c.arguments.args.iter().for_each(|a| self.returned(a, at))
            }
            // `return locals()["d"]`: any parameter.
            Expr::Subscript(s)
                if matches!(&*s.value, Expr::Call(c) if matches!(&*c.func,
                Expr::Name(f) if matches!(f.id.as_str(), "locals" | "vars"))) =>
            {
                if let Some(effects) = self.own_effects() {
                    let params = effects.params.clone();
                    effects.returned.extend(params);
                }
            }
            _ => {
                let (base, indexed) = strip_indexers(expr);
                let whole = !indexed && base.is_name_expr();
                for held in self.held(expr) {
                    match held {
                        Held::Param(param) if whole => self.param_returned(param),
                        Held::Param(param) => self.param_changed(param),
                        Held::Field(class, field) => {
                            self.push(class, Slot::Changes(field), at, None)
                        }
                    }
                }
            }
        }
    }

    pub(super) fn handed(&mut self, held: Vec<Held<'a>>, forward: &Forward, at: &impl Ranged) {
        for held in held {
            match held {
                Held::Field(class, field) => {
                    self.push(class, Slot::Passed(field, forward.clone()), at, None);
                }
                Held::Param(param) => {
                    if let Some(effects) = self.own_effects() {
                        effects.forwards.push((param.to_string(), forward.clone()));
                    }
                }
            }
        }
    }

    // The frames held in the items of a container written out: `(obj.frame, 1)`, `*[d]`.
    pub(super) fn contained(&self, expr: &'a Expr) -> Vec<Held<'a>> {
        let items: Vec<&'a Expr> = match expr {
            Expr::Starred(s) => return self.contained(&s.value),
            Expr::Tuple(t) => t.elts.iter().collect(),
            Expr::List(l) => l.elts.iter().collect(),
            Expr::Set(s) => s.elts.iter().collect(),
            Expr::Dict(d) => d.items.iter().map(|i| &i.value).collect(),
            _ => return Vec::new(),
        };
        items
            .into_iter()
            .flat_map(|item| {
                let mut held = self.held(item);
                held.extend(self.contained(item));
                held
            })
            .collect()
    }

    pub(super) fn binds_locally(&self, name: &str) -> bool {
        self.place != Place::Module
            && (self.params.contains(&name)
                || self.bound().values.contains_key(name)
                || self
                    .locally_bound
                    .get_or_init(|| bindings::touched_names(self.body))
                    .contains(name))
    }

    fn param_returned(&mut self, param: &str) {
        if let Some(effects) = self.own_effects() {
            effects.returned.insert(param.to_string());
        }
    }

    fn param_changed(&mut self, param: &str) {
        if let Some(effects) = self.own_effects() {
            effects.changed.insert(param.to_string());
        }
    }

    fn own_effects(&mut self) -> Option<&mut ParamEffects> {
        self.out.effects.get_mut(self.effects_key.as_deref()?)
    }

    // A class referred to other than to construct it (`partial(C, ..)`, `klass = C`,
    // `[C, D]`): it may be constructed anywhere, with any fields.
    pub(super) fn class_escapes(&mut self, expr: &Expr) {
        if let Expr::Name(n) = expr {
            self.class_named(n.id.as_str(), expr);
        }
    }

    // `name` may be a class handed on (see `class_escapes`).
    pub(super) fn class_named(&mut self, name: &str, at: &impl Ranged) {
        let class = match self.class_alias(name) {
            Some(class) => class,
            // Only a class the project could know as one (see `push_param`), spelled as one:
            // `MEMBERS_SQL` is a constant.
            None if name.starts_with(|c: char| c.is_ascii_uppercase())
                && name.contains(|c: char| c.is_ascii_lowercase())
                && !self.out.escaped_classes.contains(name)
                && ((self.relevant)(name) || self.out.local_imports.contains(name)) =>
            {
                name.to_string()
            }
            None => return,
        };
        if self.out.escaped_classes.insert(class.clone()) {
            self.push(class, Slot::Unpacked, at, None);
        }
    }
}

impl<'a> Finder<'_, 'a, '_> {
    // A call's arguments: frames handed on, and classes handed over.
    pub(super) fn handed_arguments(&mut self, call: &'a ast::ExprCall) {
        let kept = self.discarded != Some(call.range());
        let positional = call.arguments.args.iter().enumerate();
        let positional = positional.map(|(i, a)| (Some(i), None, a));
        let keywords = call.arguments.keywords.iter();
        let keywords = keywords.map(|k| (None, k.arg.as_ref().map(ToString::to_string), &k.value));
        for (position, keyword, argument) in positional.chain(keywords) {
            // `tag((obj.frame, 1))`, `tag(*[obj.frame])`: an item of a container, for any
            // parameter.
            let (held, keyword) = match self.scope.contained(argument) {
                held if held.is_empty() => (self.scope.held(argument), keyword),
                held => (held, Some(ANY_PARAMETER.to_string())),
            };
            if held.is_empty() {
                continue;
            }
            let callee = match &*call.func {
                // A name the function binds itself (`tag = lambda d: ..`, a parameter) is not
                // the module's function of that name.
                Expr::Name(n) if self.scope.binds_locally(n.id.as_str()) => "?".to_string(),
                func => callee_text(func, self.scope.class),
            };
            // `B.run(B(), obj.frame)`: through the class, the method's own object comes first.
            let unbound = matches!(&*call.func, Expr::Attribute(f) if matches!(&*f.value,
                Expr::Name(r) if r.id.starts_with(|c: char| c.is_ascii_uppercase())));
            if let (true, Some(i @ 1..)) = (unbound, position) {
                let forward = Forward {
                    callee: callee.clone(),
                    position: Some(i - 1),
                    keyword: keyword.clone(),
                    kept,
                };
                self.scope
                    .handed(self.scope.held(argument), &forward, argument);
            }
            let forward = Forward {
                callee,
                position,
                keyword,
                kept,
            };
            self.scope.handed(held, &forward, argument);
        }
    }
}

// Methods giving a new frame, independent of the one they are called on.
const COPYING: &[&str] = &[
    "assign",
    "astype",
    "clone",
    "copy",
    "drop",
    "dropna",
    "fillna",
    "head",
    "merge",
    "query",
    "rename",
    "reset_index",
    "select",
    "set_index",
    "sort_values",
    "tail",
    "with_columns",
];

// `d = d.copy()`, `d = d.assign(..)`: a parameter rebound to a new frame made from it.
pub(super) fn copied_param<'p>(stmt: &Stmt, params: &[&'p str]) -> Option<&'p str> {
    let Stmt::Assign(assign) = stmt else {
        return None;
    };
    let [Expr::Name(target)] = assign.targets.as_slice() else {
        return None;
    };
    let Expr::Call(call) = &*assign.value else {
        return None;
    };
    let Expr::Attribute(method) = &*call.func else {
        return None;
    };
    let in_place = call
        .arguments
        .keywords
        .iter()
        .any(|k| k.arg.is_none() || k.arg.as_ref().is_some_and(|a| a.as_str() == "inplace"));
    let param = params.iter().find(|p| **p == target.id.as_str())?;
    (COPYING.contains(&method.attr.as_str())
        && !in_place
        && matches!(&*method.value, Expr::Name(n) if n.id.as_str() == *param))
    .then_some(*param)
}
