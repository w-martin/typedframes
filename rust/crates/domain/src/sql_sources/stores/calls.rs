//! Calls that construct a frame class, or store into an object's field.

use super::*;

impl<'a> Finder<'_, 'a, '_> {
    // The class a call constructs: `MemberFrame(..)`, an alias of it, or `cls(..)` and
    // `type(self)(..)` in a class's methods.
    pub(super) fn constructor(&self, func: &Expr) -> Option<String> {
        let own = || self.scope.class.map(str::to_string);
        match func {
            // `MemberFrame[int](..)`: a generic class given its parameters.
            Expr::Subscript(s) => return self.constructor(&s.value),
            Expr::Name(n) if n.id.as_str() == "cls" => return own(),
            Expr::Name(n) => {
                if let Some(class) = self.scope.class_alias(n.id.as_str()) {
                    return Some(class);
                }
            }
            Expr::Call(c) if is_type_of_self(c) => return own(),
            _ => {}
        }
        constructor(func)
    }

    // `dataclasses.replace(obj, frame=..)`, `obj._replace(frame=..)`,
    // `setattr(obj, "frame", ..)` and `object.__setattr__(obj, "frame", ..)`: each a store into
    // `obj`'s field.
    // `mock.patch("pandas.read_sql", ..)`, `patch.object(pandas, "read_sql", ..)`,
    // `monkeypatch.setattr("pandas.read_sql", ..)`: the attribute named, replaced while it runs.
    pub(super) fn patched(&mut self, call: &'a ast::ExprCall) {
        let (owner, name) = match &*call.func {
            Expr::Name(f) => (None, f.id.as_str()),
            Expr::Attribute(f) => match &*f.value {
                Expr::Name(o) => (Some(o.id.as_str()), f.attr.as_str()),
                Expr::Attribute(o) => (Some(o.attr.as_str()), f.attr.as_str()),
                _ => (None, f.attr.as_str()),
            },
            _ => return,
        };
        let args = &call.arguments.args;
        let named = match (owner, name) {
            (_, "patch") | (Some(_), "setattr") if dotted_target(args.first()) => args.first(),
            (Some("patch"), "object") => args.get(1),
            (Some(_), "setattr") if args.len() == 3 => args.get(1),
            _ => None,
        };
        let Some(attr) = named.and_then(ast_extract::extract_string_literal) else {
            return;
        };
        let attr = attr.rsplit('.').next().unwrap_or(attr);
        self.scope.out.rebound.insert(attr.to_string());
        self.scope.out.rebound.insert(format!(".{attr}"));
    }

    pub(super) fn copied_with_changes(&mut self, call: &'a ast::ExprCall) -> bool {
        let args = &call.arguments.args;
        // `getattr(dataclasses, "replace")(..)` is `dataclasses.replace(..)`.
        let (name, owner) = match &*call.func {
            Expr::Name(f) => (f.id.as_str(), None),
            Expr::Attribute(f) => (f.attr.as_str(), Some(&*f.value)),
            Expr::Call(g) => match (&*g.func, &g.arguments.args[..]) {
                (Expr::Name(f), [owner, attr, ..]) if f.id.as_str() == "getattr" => {
                    match ast_extract::extract_string_literal(attr) {
                        Some(attr) => (attr, Some(owner)),
                        None => return false,
                    }
                }
                _ => return false,
            },
            _ => return false,
        };
        let (receiver, keywords) = match (name, owner) {
            // `replace`, `dataclasses.replace`, `dc.replace`, `copy.replace`.
            ("replace", None) if args.len() == 1 => (&args[0], true),
            ("replace", Some(owner))
                if args.len() == 1
                    && !call.arguments.keywords.is_empty()
                    && owner.is_name_expr() =>
            {
                (&args[0], true)
            }
            ("_replace", Some(owner)) => (owner, true),
            ("setattr", None) if args.len() == 3 => (&args[0], false),
            ("__setattr__", Some(_)) if args.len() == 3 => (&args[0], false),
            _ => return false,
        };
        if !keywords {
            let field = ast_extract::extract_string_literal(&args[1]);
            self.scope.note_attribute(receiver, field.unwrap_or("*"));
        }
        let Some(class) = self.scope.class_of(receiver) else {
            return true;
        };
        if keywords {
            for keyword in &call.arguments.keywords {
                // `replace(m, **changes)`: any field, of whatever class `m` is.
                let Some(field) = &keyword.arg else {
                    let slot = Slot::Attribute(ANY_FIELD.to_string());
                    self.scope.push(class.clone(), slot, keyword, None);
                    continue;
                };
                let origin = self.scope.origin(&keyword.value);
                let slot = Slot::Attribute(field.to_string());
                self.scope.push(class.clone(), slot, &keyword.value, origin);
            }
        } else if let Some(field) = ast_extract::extract_string_literal(&args[1]) {
            let origin = self.scope.origin(&args[2]);
            let slot = Slot::Attribute(field.to_string());
            self.scope.push(class, slot, &args[2], origin);
        } else {
            self.scope
                .push(class, Slot::Changes(ANY_FIELD.to_string()), call, None);
        }
        true
    }
}

fn is_type_of_self(call: &ast::ExprCall) -> bool {
    matches!(&*call.func, Expr::Name(f) if f.id.as_str() == "type")
        && matches!(call.arguments.args.as_ref(), [Expr::Name(n)] if n.id.as_str() == "self")
}

// `MemberFrame(frame=df)`, `model.MemberFrame(df)`: a class this module defines or imports.
pub(super) fn constructor(func: &Expr) -> Option<String> {
    let capitalised = |s: &str| s.starts_with(|c: char| c.is_ascii_uppercase());
    match func {
        Expr::Name(class) if capitalised(class.id.as_str()) => Some(class.id.to_string()),
        Expr::Attribute(a) if capitalised(a.attr.as_str()) => dotted_name(func),
        _ => None,
    }
}

impl<'a> Finder<'_, 'a, '_> {
    pub(super) fn construct(&mut self, class: String, call: &'a ast::ExprCall) {
        for (position, argument) in call.arguments.args.iter().enumerate() {
            if argument.is_starred_expr() {
                self.scope
                    .push(class.clone(), Slot::Unpacked, argument, None);
                return;
            }
            let origin = self.scope.origin_of(argument, Some(call.range().start()));
            let slot = Slot::Position(position);
            self.scope
                .push_origin(class.clone(), slot, argument, origin, None);
        }
        for keyword in &call.arguments.keywords {
            let slot = match &keyword.arg {
                Some(arg) => Slot::Keyword(arg.to_string()),
                None => Slot::Unpacked,
            };
            let origin = self
                .scope
                .origin_of(&keyword.value, Some(call.range().start()));
            self.scope
                .push_origin(class.clone(), slot, &keyword.value, origin, None);
        }
    }
}

// `a.b.C`: the names an attribute chain spells, from a name.
pub(crate) fn dotted_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) => Some(n.id.to_string()),
        Expr::Attribute(a) => Some(format!("{}.{}", dotted_name(&a.value)?, a.attr)),
        _ => None,
    }
}

// `"pandas.read_sql"`: a dotted path to an attribute.
fn dotted_target(arg: Option<&Expr>) -> bool {
    arg.and_then(ast_extract::extract_string_literal)
        .is_some_and(|s| s.contains('.') && !s.contains(' '))
}
