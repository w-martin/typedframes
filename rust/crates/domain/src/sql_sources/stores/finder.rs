//! The walk over a function or class body that finds stores into fields, changes to the frames
//! they hold, and calls the frames and classes are handed to.

use super::class_refs::builds_objects;
use super::*;

pub(super) struct Finder<'s, 'a, 'o> {
    pub(super) scope: &'s mut StoreScope<'a, 'o>,
    // Inside the arguments of a call that only looks at a class (`isinstance`), or a comparison.
    pub(super) looking: bool,
    // The call a statement makes only for its effect: what it gives back is dropped.
    pub(super) discarded: Option<ruff_text_size::TextRange>,
}

impl<'a> ast_visitor::Visitor<'a> for Finder<'_, 'a, '_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(def) => return self.function_def(def),
            Stmt::ClassDef(class) => {
                self.class_def(class);
                return;
            }
            Stmt::Import(_) | Stmt::ImportFrom(_) if self.scope.place != Place::Module => {
                self.local_import(stmt);
            }
            // `__all__ = ["MemberFrame"]` names what a star import brings, and a docstring says.
            Stmt::Assign(a) if matches!(&a.targets[..], [Expr::Name(n)] if n.id.as_str() == "__all__") =>
            {
                return;
            }
            Stmt::AugAssign(a) if matches!(&*a.target, Expr::Name(n) if n.id.as_str() == "__all__") =>
            {
                return;
            }
            Stmt::Expr(e) if e.value.is_string_literal_expr() => return,
            // `Members = MemberFrame` at module level: followed as the class (`class_aliases`).
            Stmt::Assign(a)
                if self.scope.place == Place::Module
                    && self.scope.class.is_none()
                    && matches!(
                        (&a.targets[..], &*a.value),
                        ([Expr::Name(_)], Expr::Name(_))
                    ) =>
            {
                self.scope.note_rebound_callables(a);
                self.target(&a.targets[0], Some(&a.value));
                return;
            }
            // `Members: TypeAlias = MemberFrame`.
            Stmt::AnnAssign(a)
                if self.scope.place == Place::Module
                    && self.scope.class.is_none()
                    && a.target.is_name_expr()
                    && a.value.as_deref().is_some_and(Expr::is_name_expr) =>
            {
                return;
            }
            Stmt::Assign(a) => {
                self.scope.note_rebound_callables(a);
                for target in &a.targets {
                    self.target(target, Some(&a.value));
                }
            }
            Stmt::AnnAssign(a) => {
                if let Some(value) = &a.value {
                    self.target(&a.target, Some(value));
                }
            }
            Stmt::AugAssign(a) => self.target(&a.target, None),
            Stmt::Delete(d) => d.targets.iter().for_each(|t| self.target(t, None)),
            Stmt::Return(r) => {
                if let Some(value) = &r.value {
                    self.scope.returned(value, &**value);
                }
            }
            Stmt::Expr(e) if e.value.is_call_expr() => self.discarded = Some(e.value.range()),
            Stmt::Global(g) => {
                let names = g.names.iter().map(ToString::to_string);
                self.scope.out.rebound.extend(names);
            }
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_annotation(&mut self, expr: &'a Expr) {
        self.class_types(expr);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Call(call) => {
                self.call(call);
                return self.call_parts(call);
            }
            // `MemberFrame` held, handed on or returned: constructed wherever it ends up.
            Expr::Name(n) if n.ctx.is_load() && !self.looking => self.scope.class_escapes(expr),
            Expr::Attribute(a) => {
                self.class_attribute(a);
                // `MemberFrame.from_sql`, `model.MemberFrame`: the class's or module's own.
                if a.value.is_name_expr() {
                    return;
                }
            }
            // `getattr(model, "MemberFrame")`, `locate("app.model.MemberFrame")`.
            Expr::StringLiteral(s) => {
                let text = s.value.to_str();
                let name = text.rsplit('.').next().unwrap_or(text);
                let dotted = || {
                    text.split('.').all(|p| {
                        !p.is_empty() && p.chars().all(|c| c.is_alphanumeric() || c == '_')
                    })
                };
                if name.starts_with(|c: char| c.is_ascii_uppercase()) && dotted() {
                    self.scope.class_named(name, expr);
                }
            }
            Expr::Compare(_) => {
                let looking = std::mem::replace(&mut self.looking, true);
                ast_visitor::walk_expr(self, expr);
                self.looking = looking;
                return;
            }
            // A name a comprehension or lambda binds hides the module's name of that spelling.
            Expr::ListComp(c) => c.generators.iter().for_each(|g| self.shadows(&g.target)),
            Expr::SetComp(c) => c.generators.iter().for_each(|g| self.shadows(&g.target)),
            Expr::Generator(c) => c.generators.iter().for_each(|g| self.shadows(&g.target)),
            Expr::DictComp(c) => c.generators.iter().for_each(|g| self.shadows(&g.target)),
            Expr::Lambda(l) => {
                for param in l.parameters.iter().flat_map(|p| p.iter()) {
                    self.scope.out.rebound.insert(param.name().to_string());
                }
            }
            Expr::Yield(y) => {
                if let Some(value) = &y.value {
                    self.scope.escaped(value, &**value);
                }
            }
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }
}

impl<'a> Finder<'_, 'a, '_> {
    fn function_def(&mut self, def: &'a ast::StmtFunctionDef) {
        for decorator in &def.decorator_list {
            self.visit_expr(&decorator.expression);
        }
        for default in def
            .parameters
            .iter_non_variadic_params()
            .filter_map(|p| p.default())
        {
            self.visit_expr(default);
        }
        let annotations = def.parameters.iter().filter_map(|p| p.annotation());
        for annotation in annotations.chain(def.returns.as_deref()) {
            self.visit_annotation(annotation);
        }
        self.scope.function(def);
    }

    // `import x` inside a function: names the module-level walk does not see.
    fn local_import(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Import(i) => {
                let names = i.names.iter().map(|a| match &a.asname {
                    Some(asname) => asname.to_string(),
                    None => a.name.split('.').next().unwrap_or_default().to_string(),
                });
                self.scope.out.local_imports.extend(names);
            }
            Stmt::ImportFrom(i) => {
                for alias in &i.names {
                    if let Some(asname) = &alias.asname {
                        let original = alias.name.to_string();
                        self.scope
                            .out
                            .local_aliases
                            .insert(asname.to_string(), original);
                    }
                }
                let names = i
                    .names
                    .iter()
                    .flat_map(|a| a.asname.iter().chain([&a.name]));
                let names = names.map(ToString::to_string);
                self.scope.out.local_imports.extend(names);
            }
            _ => {}
        }
    }

    fn class_def(&mut self, class: &'a ast::StmtClassDef) {
        for decorator in &class.decorator_list {
            self.visit_expr(&decorator.expression);
        }
        for keyword in class.keywords() {
            self.visit_expr(&keyword.value);
        }
        // A class made inside a function: what it does to its bases' fields is not followed.
        if self.scope.place != Place::Module {
            for base in class.bases() {
                self.scope.class_escapes(base);
            }
        }
        let outer = self.scope.class.replace(class.name.as_str());
        let trivial = |base: &Expr| {
            let name = match base {
                Expr::Subscript(s) => &*s.value,
                other => other,
            };
            matches!(name, Expr::Name(n) if matches!(n.id.as_str(), "object" | "Generic" | "Protocol"))
        };
        let based = !class.bases().iter().all(trivial);
        let derived = std::mem::replace(&mut self.scope.derived, based);
        // `members: MemberFrame` in a pydantic model, or a dataclass `dacite.from_dict` fills:
        // the library builds the field's object from data.
        let built = based || builds_objects(self.scope.module_body);
        for stmt in &class.body {
            if let Stmt::AnnAssign(a) = stmt {
                if built {
                    self.classes_in(&a.annotation);
                }
            }
            self.visit_stmt(stmt);
        }
        (self.scope.class, self.scope.derived) = (outer, derived);
        // No `__init__`: the generated one stores whatever it is given.
        let name = class.name.to_string();
        self.scope
            .out
            .effects
            .entry(name)
            .or_insert_with(|| ParamEffects {
                changed: std::iter::once("*".to_string()).collect(),
                ..ParamEffects::default()
            });
    }

    fn shadows(&mut self, target: &Expr) {
        match target {
            Expr::Name(n) => {
                self.scope.out.rebound.insert(n.id.to_string());
            }
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.shadows(e)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.shadows(e)),
            Expr::Starred(s) => self.shadows(&s.value),
            _ => {}
        }
    }

    fn target(&mut self, target: &'a Expr, value: Option<&'a Expr>) {
        if let Some(value) = value {
            self.scope.escaped(value, target);
        }
        match target {
            // `import X` then `X = ..` at module level: what the module exports may be either.
            Expr::Name(n) if self.scope.place == Place::Module && (self.scope.imported)(&n.id) => {
                self.scope.out.rebound.insert(n.id.to_string());
            }
            // `m.frame, x = ..`: what each element gets is not followed.
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.target(e, None)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.target(e, None)),
            Expr::Starred(s) => self.target(&s.value, None),
            Expr::Attribute(a) => {
                // `MemberFrame.tag = _tag`, `MemberFrame.__init__ = _init`: the class patched.
                self.scope.class_escapes(&a.value);
                self.scope.note_attribute(&a.value, a.attr.as_str());
                // `m.frame.columns = ..` changes the frame in `m.frame`.
                self.scope.changed(&a.value, &Slot::Changes, target);
                let Some(class) = self.scope.class_of(&a.value) else {
                    return;
                };
                let field = a.attr.to_string();
                let Some(value) = value else {
                    self.scope.push(class, Slot::Changes(field), target, None);
                    return;
                };
                let store = target.range().start();
                let param = match value {
                    Expr::Name(v) if self.scope.init_params.contains(&v.id.as_str()) => {
                        let kept = self
                            .scope
                            .param_kept_elsewhere(&v.id, store, v.range().start());
                        // Kept elsewhere too: no origin, so the field is not followed.
                        if kept {
                            self.scope.push(class, Slot::Attribute(field), target, None);
                            return;
                        }
                        Some(v.id.to_string())
                    }
                    _ => None,
                };
                let origin = self.scope.origin_of(value, Some(store));
                self.scope
                    .push_origin(class, Slot::Attribute(field), target, origin, param);
            }
            Expr::Subscript(s) => {
                // `obj.frame["c"] = ...` adds a column; `obj.frame.loc[...] = ...` changes it.
                let column = ast_extract::extract_string_literal(&s.slice).map(str::to_string);
                let adds = |field: String| match (value, &column) {
                    (Some(_), Some(column)) => Slot::Adds(field, column.clone()),
                    _ => Slot::Changes(field),
                };
                self.scope.changed(&s.value, &adds, target);
                self.scope.note_items(&s.value, column.as_deref());
                self.attribute_items(&s.value, column.as_deref(), target);
            }
            _ => {}
        }
    }

    // `obj.__dict__["frame"] = ..`, `vars(obj)[key] = ..`: `obj`'s attributes.
    fn attribute_items(&mut self, container: &Expr, key: Option<&str>, at: &impl Ranged) {
        let receiver = match container {
            Expr::Attribute(a) if a.attr.as_str() == "__dict__" => &*a.value,
            Expr::Call(c) if matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "vars") => {
                match &c.arguments.args[..] {
                    [receiver] => receiver,
                    _ => return,
                }
            }
            _ => return,
        };
        if let Some(class) = self.scope.class_of(receiver) {
            let field = key.unwrap_or(ANY_FIELD).to_string();
            self.scope.push(class, Slot::Changes(field), at, None);
        }
    }

    fn call(&mut self, call: &'a ast::ExprCall) {
        self.handed_arguments(call);
        self.patched(call);
        if let Some(class) = self.constructor(&call.func) {
            self.construct(class, call);
            return;
        }
        if self.copied_with_changes(call) {
            return;
        }
        // `obj.frame.drop(columns=[..], inplace=True)`, `obj.frame.insert(..)`.
        let Expr::Attribute(method) = &*call.func else {
            return;
        };
        let in_place = MUTATORS.contains(&method.attr.as_str())
            || call.arguments.keywords.iter().any(|k| {
                k.arg.as_ref().is_none_or(|a| a.as_str() == IN_PLACE)
                    && !matches!(k.value, Expr::BooleanLiteral(ref b) if !b.value)
            });
        if in_place {
            self.scope.changed(&method.value, &Slot::Changes, call);
        }
        if CHANGES_ITEMS.contains(&method.attr.as_str()) {
            self.scope.note_items(&method.value, None);
            if method.attr.as_str() == "update" {
                self.attribute_items(&method.value, None, call);
            }
        }
    }
}
