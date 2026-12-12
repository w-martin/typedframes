//! Where a module refers to a class other than by calling it: the class may then be constructed
//! wherever the reference ends up (see `StoreScope::class_named`).

use super::held::LOOKS_AT_CLASS;
use super::*;

// What reading these tells of a class, and nothing reached through them constructs it.
const DESCRIBING_DUNDERS: &[&str] = &["__doc__", "__module__", "__name__", "__qualname__"];

impl<'a> Finder<'_, 'a, '_> {
    // A call's callee and arguments: the callee named is the call's own (see `call`); the
    // arguments of a call that only looks at a class do not hand it on.
    pub(super) fn call_parts(&mut self, call: &'a ast::ExprCall) {
        match &*call.func {
            Expr::Name(_) => {}
            Expr::Attribute(a) => {
                self.class_attribute(a);
                if !a.value.is_name_expr() {
                    self.visit_expr(&a.value);
                }
            }
            other => self.visit_expr(other),
        }
        let looks = match &*call.func {
            Expr::Name(f) => LOOKS_AT_CLASS.contains(&f.id.as_str()),
            Expr::Attribute(f) => LOOKS_AT_CLASS.contains(&f.attr.as_str()),
            _ => false,
        };
        let looking = self.looking;
        self.looking |= looks;
        for argument in &call.arguments.args {
            self.visit_expr(argument);
        }
        for keyword in &call.arguments.keywords {
            self.visit_expr(&keyword.value);
        }
        self.looking = looking;
    }

    // `MemberFrame.__mro__[0]`: the class reached through itself. `sys.modules[..].MemberFrame`:
    // through what is not followed.
    pub(super) fn class_attribute(&mut self, a: &ast::ExprAttribute) {
        let attr = a.attr.as_str();
        match &*a.value {
            Expr::Name(_) => {
                let dunder = attr.starts_with("__") && attr.ends_with("__");
                if dunder && !DESCRIBING_DUNDERS.contains(&attr) {
                    self.scope.class_escapes(&a.value);
                }
            }
            value if !dotted(value) => self.scope.class_named(attr, a),
            _ => {}
        }
    }

    // `cls: type[MemberFrame]`: the parameter is a class, constructed through it.
    pub(super) fn class_types(&mut self, annotation: &Expr) {
        match annotation {
            Expr::Subscript(s) => {
                let of_type = match &*s.value {
                    Expr::Name(n) => matches!(n.id.as_str(), "type" | "Type"),
                    Expr::Attribute(a) => a.attr.as_str() == "Type",
                    _ => false,
                };
                if of_type {
                    self.classes_in(&s.slice);
                } else {
                    self.class_types(&s.slice);
                }
            }
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.class_types(e)),
            Expr::BinOp(b) => {
                self.class_types(&b.left);
                self.class_types(&b.right);
            }
            _ => {}
        }
    }

    pub(super) fn classes_in(&mut self, expr: &Expr) {
        match expr {
            Expr::Name(_) => self.scope.class_escapes(expr),
            Expr::Attribute(a) => self.scope.class_named(a.attr.as_str(), a),
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.classes_in(e)),
            Expr::BinOp(b) => {
                self.classes_in(&b.left);
                self.classes_in(&b.right);
            }
            Expr::Subscript(s) => self.classes_in(&s.slice),
            Expr::StringLiteral(s) => {
                let text = s.value.to_str();
                if text.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    self.scope.class_named(text, s);
                }
            }
            _ => {}
        }
    }
}

// Libraries that build objects of annotated classes from data.
const OBJECT_BUILDERS: &[&str] = &[
    "apischema",
    "cattr",
    "cattrs",
    "dacite",
    "dataclass_wizard",
    "dataclasses_json",
    "desert",
    "marshmallow_dataclass",
    "mashumaro",
    "msgspec",
    "pydantic",
    "pyserde",
    "serde",
];

pub(super) fn builds_objects(module_body: &[Stmt]) -> bool {
    let root = |module: &str| {
        let root = module.split('.').next().unwrap_or(module);
        OBJECT_BUILDERS.binary_search(&root).is_ok()
    };
    module_body.iter().any(|stmt| match stmt {
        Stmt::Import(i) => i.names.iter().any(|a| root(a.name.as_str())),
        Stmt::ImportFrom(i) => i.level == 0 && i.module.as_ref().is_some_and(|m| root(m.as_str())),
        _ => false,
    })
}

// `app.model`: names and attributes only.
fn dotted(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => dotted(&a.value),
        _ => false,
    }
}

// `MF = MemberFrame`, `MF = model.MemberFrame`: module-level names for a class.
pub(super) fn class_aliases(body: &[Stmt]) -> FastMap<&str, String> {
    body.iter()
        .filter_map(|stmt| {
            let (target, value) = match stmt {
                Stmt::Assign(a) => match &a.targets[..] {
                    [Expr::Name(target)] => (target, &*a.value),
                    _ => return None,
                },
                Stmt::AnnAssign(a) => match (&*a.target, a.value.as_deref()) {
                    (Expr::Name(target), Some(value)) => (target, value),
                    _ => return None,
                },
                _ => return None,
            };
            Some((target.id.as_str(), constructor(value)?))
        })
        .collect()
}
