//! What a class's instances read: members returning SQL, and attributes read from a folder.

use super::*;

pub(super) fn summarise(
    class: &ast::StmtClassDef,
    module: &HashMap<String, Sym>,
    (module_path, source): (&Path, &str),
) -> Option<SqlClass> {
    let is_enum = is_enum(class);
    let (mut names, mut params, enum_members) = class_body(class, module, module_path, is_enum);
    let mut by_attribute = None;
    if let Some(init) = method(class, "__init__") {
        params = own_params(init).iter().map(ToString::to_string).collect();
        let mut seeded = names.clone();
        for param in &params {
            seeded.insert(param.clone(), Sym::key(param));
        }
        let mut walk = Walk::new(module_path, seeded);
        walk.run(&init.body);
        for (fill, keyed) in std::mem::take(&mut walk.fills) {
            if matches!(fill, Fill::SelfAttrs) {
                by_attribute = Some(keyed);
            }
        }
        names.extend(
            walk.names
                .into_iter()
                .filter(|(n, _)| n.starts_with("self.")),
        );
    }
    let may_return_text = may_return_text(&names, source);
    let mut members = HashMap::new();
    for stmt in &class.body {
        let Stmt::FunctionDef(def) = stmt else {
            continue;
        };
        match def.name.as_str() {
            "__init__" => {}
            "__getattr__" => {
                if let Some(keyed) = getattr_files(def, &names, module_path) {
                    by_attribute = Some(keyed);
                }
            }
            _ if is_bound_method(def) && may_return_text(def) => {
                let mut seeded = names.clone();
                for param in own_params(def) {
                    seeded.insert(param.to_string(), Sym::Unknown);
                }
                let mut walk = Walk::new(module_path, seeded);
                walk.run(&def.body);
                if let Some((files, hole)) = walk.returned_text() {
                    let called = !is_property(def);
                    members.insert(
                        def.name.to_string(),
                        Member {
                            files,
                            hole,
                            called,
                        },
                    );
                }
            }
            _ => {}
        }
    }
    if members.is_empty() && by_attribute.is_none() {
        return None;
    }
    let assigned = if by_attribute.is_some() {
        own_attributes(class)
    } else {
        Vec::new()
    };
    Some(SqlClass {
        name: class.name.to_string(),
        members,
        by_attribute,
        params,
        enum_members: is_enum.then_some(enum_members),
        assigned,
        ..SqlClass::default()
    })
}

// Only a method that reads a file, or uses a name holding a path or text, can return SQL.
fn may_return_text<'n>(
    names: &'n HashMap<String, Sym>,
    source: &'n str,
) -> impl Fn(&ast::StmtFunctionDef) -> bool + 'n {
    let held: Vec<&str> = names
        .iter()
        .filter(|(_, sym)| !matches!(sym, Sym::Str(_) | Sym::Key { .. } | Sym::Unknown))
        .map(|(name, _)| name.as_str())
        .collect();
    move |def| {
        let range = ruff_text_size::Ranged::range(def);
        source
            .get(usize::from(range.start())..usize::from(range.end()))
            .is_some_and(|text| may_read_files(text) || held.iter().any(|n| text.contains(n)))
    }
}

type ClassBody = (HashMap<String, Sym>, Vec<String>, HashMap<String, String>);

// What the class body binds: its attributes (seen through `self`, `cls` or the class name),
// its fields in order, and an enum's member values.
fn class_body(
    class: &ast::StmtClassDef,
    module: &HashMap<String, Sym>,
    module_path: &Path,
    is_enum: bool,
) -> ClassBody {
    let mut names = module.clone();
    let mut fields = Vec::new();
    let mut enum_members = HashMap::new();
    let receivers = [
        "self".to_string(),
        "cls".to_string(),
        class.name.to_string(),
    ];
    for stmt in &class.body {
        let (target, value, annotated) = match stmt {
            Stmt::Assign(a) if a.targets.len() == 1 => (&a.targets[0], Some(&*a.value), false),
            Stmt::AnnAssign(a) => (&*a.target, a.value.as_deref(), !is_class_var(&a.annotation)),
            _ => continue,
        };
        let Expr::Name(target) = target else {
            continue;
        };
        let name = target.id.as_str();
        if is_enum {
            if let Some(Expr::StringLiteral(s)) = value {
                enum_members.insert(name.to_string(), s.value.to_str().to_string());
            }
            continue;
        }
        if annotated {
            fields.push(name.to_string());
            names.insert(format!("self.{name}"), Sym::key(name));
            continue;
        }
        let sym = value.map_or(Sym::Unknown, |v| {
            Env {
                module_path,
                names: &names,
            }
            .eval(v)
        });
        for receiver in &receivers {
            names.insert(format!("{receiver}.{name}"), sym.clone());
        }
    }
    if is_enum {
        names.insert("self.value".to_string(), Sym::key(ENUM_VALUE));
        names.insert("self.name".to_string(), Sym::key(ENUM_NAME));
    }
    (names, fields, enum_members)
}

// `def __getattr__(self, name): return (DIR / f"{name}.sql").read_text()`.
fn getattr_files(
    def: &ast::StmtFunctionDef,
    names: &HashMap<String, Sym>,
    module_path: &Path,
) -> Option<Keyed> {
    let [attr] = own_params(def)[..] else {
        return None;
    };
    let mut seeded = names.clone();
    seeded.insert(attr.to_string(), Sym::key(attr));
    let mut walk = Walk::new(module_path, seeded);
    walk.run(&def.body);
    match walk.returned_text()? {
        (files, Some(hole)) if hole == attr => Some(Keyed {
            files,
            key_prefix: String::new(),
            key_suffix: String::new(),
        }),
        _ => None,
    }
}

fn method<'c>(class: &'c ast::StmtClassDef, name: &str) -> Option<&'c ast::StmtFunctionDef> {
    class.body.iter().find_map(|stmt| match stmt {
        Stmt::FunctionDef(def) if def.name.as_str() == name => Some(def),
        _ => None,
    })
}

// A method's parameters after `self`.
fn own_params(def: &ast::StmtFunctionDef) -> Vec<&str> {
    def.parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .skip(1)
        .map(|p| p.parameter.name.as_str())
        .collect()
}

fn decorator_names(def: &ast::StmtFunctionDef) -> impl Iterator<Item = &str> {
    def.decorator_list
        .iter()
        .filter_map(|d| match &d.expression {
            Expr::Name(n) => Some(n.id.as_str()),
            Expr::Attribute(a) => Some(a.attr.as_str()),
            _ => None,
        })
}

fn is_property(def: &ast::StmtFunctionDef) -> bool {
    decorator_names(def).any(|d| matches!(d, "property" | "cached_property"))
}

fn is_bound_method(def: &ast::StmtFunctionDef) -> bool {
    !decorator_names(def).any(|d| matches!(d, "staticmethod" | "classmethod"))
}

fn is_enum(class: &ast::StmtClassDef) -> bool {
    class.bases().iter().any(|base| match base {
        Expr::Name(n) => n.id.ends_with("Enum"),
        Expr::Attribute(a) => a.attr.ends_with("Enum"),
        _ => false,
    })
}

fn is_class_var(annotation: &Expr) -> bool {
    let head = match annotation {
        Expr::Subscript(s) => &*s.value,
        other => other,
    };
    match head {
        Expr::Name(n) => n.id.as_str() == "ClassVar",
        Expr::Attribute(a) => a.attr.as_str() == "ClassVar",
        _ => false,
    }
}

// The attributes a class binds in its body or sets on `self` in its methods.
fn own_attributes(class: &ast::StmtClassDef) -> Vec<String> {
    let mut set = HashMap::new();
    let mut names = Vec::new();
    for stmt in &class.body {
        match stmt {
            Stmt::FunctionDef(def) => {
                super::refs::self_assignments(&def.body, &mut set);
                names.push(def.name.to_string());
            }
            Stmt::Assign(a) => names.extend(a.targets.iter().filter_map(|t| match t {
                Expr::Name(n) => Some(n.id.to_string()),
                _ => None,
            })),
            Stmt::AnnAssign(a) => {
                if let Expr::Name(n) = &*a.target {
                    names.push(n.id.to_string());
                }
            }
            _ => {}
        }
    }
    names.extend(set.into_keys());
    names.sort();
    names.dedup();
    names
}
