//! Following attributes and calls on the way to a `.sql` file (see `traced_sql`).

use super::traced_sql::{sql_literal, Obj, Scope};
use super::*;
use crate::sql_sources::{self, SqlClass, SqlName, ENUM_NAME, ENUM_VALUE};

const KEEP_TEXT: &[&str] = &["strip", "lstrip", "rstrip", "format"];

impl Linter {
    pub(super) fn sql_attribute(&self, base: Obj, attr: &str, hops: usize) -> Option<Obj> {
        match base {
            Obj::Module(file) => self
                .sql_lookup(&file, attr, hops)
                .or_else(|| {
                    let exports = self.sql_exports_of(&file)?;
                    if self.is_rebound(attr) || exports.bound.iter().any(|b| b == attr) {
                        return None;
                    }
                    exports.by_attribute.as_ref()?.file(attr).map(Obj::Text)
                })
                .or_else(|| self.submodule(&file, attr).map(Obj::Module)),
            Obj::Name(_, SqlName::Keyed(keyed)) => keyed.file(attr).map(Obj::Text),
            Obj::Object(file, class, values) => {
                self.object_member(&file, &class, &values, attr, false, hops)
            }
            Obj::Class(file, class) => {
                // `Query.MEMBERS._value_ = ..`: a member's value set again.
                if self.is_rebound("._value_") || self.is_rebound(".value") {
                    return None;
                }
                let value = class.enum_members.as_ref()?.get(attr)?.clone();
                let values = HashMap::from([
                    (ENUM_VALUE.to_string(), value),
                    (ENUM_NAME.to_string(), attr.to_string()),
                ]);
                Some(Obj::Object(file, class, values))
            }
            _ => None,
        }
    }

    // `obj.<name>` (or `obj.<name>()` when `called`): a member reading a file, a field or a
    // member returning a reference, or an attribute read from a folder.
    fn object_member(
        &self,
        file: &str,
        class: &SqlClass,
        values: &HashMap<String, String>,
        name: &str,
        called: bool,
        hops: usize,
    ) -> Option<Obj> {
        // `q.name = "tiers"` somewhere: what the object was built with may not be what it holds.
        if values.keys().any(|k| self.is_rebound(&format!(".{k}")))
            || self.is_rebound_exact(&format!("{}.*", class.name))
        {
            return None;
        }
        if let Some(member) = class.members.get(name) {
            return (member.called == called)
                .then(|| member_file(member, values))
                .flatten()
                .map(Obj::Text);
        }
        let this = || {
            Some(Box::new(Obj::Object(
                file.to_string(),
                class.clone(),
                values.clone(),
            )))
        };
        if let Some((reference, is_called)) = class.returns.get(name) {
            if *is_called != called {
                return None;
            }
            return self.sql_reference(file, reference, values.clone(), this(), hops);
        }
        if called || self.is_rebound(&format!(".{name}")) {
            return None;
        }
        if let Some(reference) = class.fields.get(name) {
            return self.sql_reference(file, reference, values.clone(), this(), hops);
        }
        if class.assigned.iter().any(|a| a == name) {
            return None;
        }
        class.by_attribute.as_ref()?.file(name).map(Obj::Text)
    }

    pub(super) fn sql_call(&self, scope: &Scope, call: &ast::ExprCall, hops: usize) -> Option<Obj> {
        let Expr::Attribute(method) = &*call.func else {
            let callee = self.sql_object(scope, &call.func, hops + 1)?;
            return self.call_sql_object(scope, callee, call, hops);
        };
        let name = method.attr.as_str();
        let first = || sql_literal(scope, call.arguments.args.first()?);
        match (self.sql_object(scope, &method.value, hops + 1)?, name) {
            (Obj::Name(_, SqlName::Templates(dir)), "get_template") => {
                Some(Obj::Template(dir.join(first()?)))
            }
            (Obj::Template(path), "render") => Some(Obj::Text(path)),
            (text @ Obj::Text(_), m) if KEEP_TEXT.contains(&m) => Some(text),
            (Obj::Name(_, SqlName::Keyed(keyed)), "get") => keyed.file(&first()?).map(Obj::Text),
            (Obj::Object(file, class, values), _) => {
                self.object_member(&file, &class, &values, name, true, hops)
            }
            (receiver, _) => {
                let callee = self.sql_attribute(receiver, name, hops + 1)?;
                self.call_sql_object(scope, callee, call, hops)
            }
        }
    }

    fn call_sql_object(
        &self,
        scope: &Scope,
        callee: Obj,
        call: &ast::ExprCall,
        hops: usize,
    ) -> Option<Obj> {
        let literal = |position: usize, keyword: &str| {
            let argument = call.arguments.args.get(position).or_else(|| {
                call.arguments
                    .keywords
                    .iter()
                    .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == keyword))
                    .map(|k| &k.value)
            })?;
            sql_literal(scope, argument)
        };
        let bind = |params: &[String]| -> HashMap<String, String> {
            params
                .iter()
                .enumerate()
                .filter_map(|(position, param)| Some((param.clone(), literal(position, param)?)))
                .collect()
        };
        match callee {
            Obj::Name(_, SqlName::Loader { files, param }) => match param {
                None => files.one().map(|path| Obj::Text(path.to_path_buf())),
                Some((position, name)) => files.named(&literal(position, &name)?).map(Obj::Text),
            },
            Obj::Name(file, SqlName::Ref(reference)) if reference.function => {
                let args = bind(&reference.params);
                self.sql_reference(&file, &reference, args, None, hops)
            }
            Obj::Class(file, class) => {
                let values = bind(&class.params);
                Some(Obj::Object(file, class, values))
            }
            _ => None,
        }
    }
}

fn member_file(member: &sql_sources::Member, values: &HashMap<String, String>) -> Option<PathBuf> {
    match &member.hole {
        None => member.files.one().map(Path::to_path_buf),
        Some(hole) => member.files.named(values.get(hole)?),
    }
}
