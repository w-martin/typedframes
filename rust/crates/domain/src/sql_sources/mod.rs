//! Where a module's SQL text comes from: `.sql` files named by path, folder scans, loader
//! functions, query objects, enums and jinja templates. Each module is summarised once; the
//! linter follows the summaries, across imports, from where SQL is used back to its file.

use ruff_python_ast::{self as ast, Expr, Stmt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

mod classes;
mod flow;
mod paths;
mod rebinds;
pub(crate) use rebinds::dataclass_spellings;
mod refs;
mod stores;
#[cfg(test)]
mod tests;

use flow::{Fill, Walk};
pub(crate) use paths::Files;
use paths::{Env, Sym};
pub(crate) use refs::Ref;
pub(crate) use stores::{
    callee_text, field_stores, is_pure, FieldStore, Forward, ParamEffects, Slot, ANY_FIELD,
    ANY_PARAMETER, STORED,
};

/// How a module-level name stands for SQL text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum SqlName {
    /// The text of one file.
    Text(PathBuf),
    /// `name[key]` or `name.key`: the text of the file the key names.
    Keyed(Keyed),
    /// `name(key)`: the text of the file its argument names, or of one file.
    Loader {
        files: Files,
        param: Option<(usize, String)>,
    },
    /// A jinja environment loading templates from a folder.
    Templates(PathBuf),
    /// An expression, or what a function returns, that may stand for SQL through other names.
    Ref(Ref),
}

/// Texts looked up by a key the code spells `{key_prefix}{stem}{key_suffix}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Keyed {
    pub(crate) files: Files,
    pub(crate) key_prefix: String,
    pub(crate) key_suffix: String,
}

impl Keyed {
    pub(crate) fn file(&self, key: &str) -> Option<PathBuf> {
        let stem = key
            .strip_prefix(&self.key_prefix)?
            .strip_suffix(&self.key_suffix)?;
        self.files.named(stem)
    }
}

/// A class member that reads SQL: from one file, or from the file a hole names. A hole is a
/// constructor parameter, or for an enum the member's value or name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Member {
    pub(crate) files: Files,
    pub(crate) hole: Option<String>,
    pub(crate) called: bool,
}

/// Hole names an enum member fills.
pub(crate) const ENUM_VALUE: &str = "#value";
pub(crate) const ENUM_NAME: &str = "#name";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SqlClass {
    #[serde(default)]
    pub(crate) name: String,
    pub(crate) members: HashMap<String, Member>,
    /// `obj.<key>` reads a file: through `__getattr__` or attributes set from a folder scan.
    pub(crate) by_attribute: Option<Keyed>,
    /// Constructor parameters, in order.
    pub(crate) params: Vec<String>,
    /// For an enum, each member's value.
    pub(crate) enum_members: Option<HashMap<String, String>>,
    /// `self.<field> = <reference>`, set once.
    pub(crate) fields: HashMap<String, Ref>,
    /// Members returning a reference, and whether they are called.
    pub(crate) returns: HashMap<String, (Ref, bool)>,
    /// With `by_attribute`: the attributes the class sets itself, which a folder scan or
    /// `__getattr__` does not give.
    #[serde(default)]
    pub(crate) assigned: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SqlExports {
    pub(crate) names: HashMap<String, SqlName>,
    pub(crate) classes: HashMap<String, SqlClass>,
    /// `module.<key>` reads a file: a module `__getattr__`, or globals set from a folder scan.
    pub(crate) by_attribute: Option<Keyed>,
    /// `from <level dots><module> import <name> [as local]`: local -> (level, module, name).
    pub(crate) imports: HashMap<String, (u32, String, String)>,
    /// Names imported in more than one place (`try:`/`except ImportError:`, inside functions):
    /// each import, any of which may be the one in force.
    #[serde(default)]
    pub(crate) alternatives: HashMap<String, Vec<(u32, String, String)>>,
    /// With `by_attribute`: the names the module binds itself.
    #[serde(default)]
    pub(crate) bound: Vec<String>,
    /// Names the module sets from outside their definition (see `Stores::rebound`).
    #[serde(default)]
    pub(crate) rebound: std::collections::BTreeSet<String>,
    /// Module-level names bound to a path, a file's text or a string, which its SQL may be
    /// worked out from.
    #[serde(default)]
    pub(crate) globals: Vec<String>,
}

impl SqlExports {
    /// Whether the module reads SQL itself, rather than only referring to names that may.
    pub(crate) fn reads_sql(&self) -> bool {
        self.by_attribute.is_some()
            || self
                .classes
                .values()
                .any(|c| !c.members.is_empty() || c.by_attribute.is_some())
            || self
                .names
                .values()
                .any(|name| !matches!(name, SqlName::Ref(_)))
    }
}

/// Whether a module can read a file's text at all: worth summarising in full.
pub(crate) fn may_read_files(source: &str) -> bool {
    [
        "read_text",
        ".read(",
        "open(",
        "get_template",
        "Environment",
    ]
    .iter()
    .any(|needle| source.contains(needle))
}

/// What any module exports for following SQL through it, whether or not it reads SQL: its
/// imports, and the names, functions and classes that refer to other names.
pub(crate) fn references_only(module: &ast::ModModule, source: &str) -> SqlExports {
    let mut out = SqlExports::default();
    // `if TYPE_CHECKING:` imports name the classes annotations use.
    let type_checking = module.body.iter().filter_map(|stmt| match stmt {
        Stmt::If(i) if is_type_checking(&i.test) => Some(i.body.iter()),
        _ => None,
    });
    for stmt in module.body.iter().chain(type_checking.flatten()) {
        match stmt {
            Stmt::ImportFrom(import) => record_imports(import, &mut out.imports),
            Stmt::Import(import) => record_module_imports(import, &mut out.imports),
            _ => {}
        }
    }
    let mut counts = HashMap::new();
    refs::count_bindings(&module.body, source.contains(":="), &mut counts);
    // Imported, then bound again (`from app.alt import *` after it): not what was imported.
    out.imports
        .retain(|name, _| counts.get(name.as_str()).is_none_or(|n| *n < 2));
    // `def run(): from app.svc import tag`: what a function imports, where the module doesn't.
    let mut nested: HashMap<String, Vec<(u32, String, String)>> = HashMap::new();
    nested_imports(&module.body, false, &mut nested);
    for (name, mut imports) in nested {
        imports.extend(out.imports.get(&name).cloned());
        imports.sort();
        imports.dedup();
        match imports.as_slice() {
            [only] => {
                out.imports.insert(name, only.clone());
            }
            _ => {
                out.imports.remove(&name);
                out.alternatives.insert(name, imports);
            }
        }
    }
    refs::module_refs(module, source, &counts, &mut out);
    out
}

/// The SQL sources of `module`, whose file is `module_path` and text `source`.
pub(crate) fn export_sql(module: &ast::ModModule, source: &str, module_path: &Path) -> SqlExports {
    let mut out = references_only(module, source);
    let mut walk = Walk::new(module_path, HashMap::new());
    walk.run(&module.body);
    for (target, keyed) in std::mem::take(&mut walk.fills) {
        if matches!(target, Fill::Globals) {
            out.by_attribute = Some(keyed);
        }
    }
    // `(SQL / "members.sql").write_text(..)`: the file read may not be the one on disk now.
    let written = walk.written.iter().map(|p| format!("file:{}", p.display()));
    out.rebound.extend(written);
    let names = walk.names;
    out.globals = names
        .iter()
        .filter(|(name, sym)| **sym != Sym::Unknown && !name.contains('.'))
        .map(|(name, _)| name.clone())
        .collect();
    out.globals.sort();
    // Only a definition that reads a file can return or hold SQL text.
    let reads = |range: ruff_text_size::TextRange| {
        source
            .get(usize::from(range.start())..usize::from(range.end()))
            .is_some_and(may_read_files)
    };
    let caches = functools_names(&module.body);
    for stmt in &module.body {
        if matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_))
            && !reads(ruff_text_size::Ranged::range(stmt))
        {
            continue;
        }
        match stmt {
            Stmt::FunctionDef(def) if def.name.as_str() == "__getattr__" => {
                if let Some((files, Some(_))) = function_text(def, &names, module_path, &caches) {
                    out.by_attribute = Some(Keyed {
                        files,
                        key_prefix: String::new(),
                        key_suffix: String::new(),
                    });
                }
            }
            Stmt::FunctionDef(def) => {
                if let Some((files, param)) = function_text(def, &names, module_path, &caches) {
                    out.names
                        .insert(def.name.to_string(), SqlName::Loader { files, param });
                }
            }
            Stmt::ClassDef(class) => {
                if let Some(summary) = classes::summarise(class, &names, (module_path, source)) {
                    let entry = out.classes.entry(class.name.to_string()).or_default();
                    entry.name = summary.name;
                    entry.members = summary.members;
                    entry.by_attribute = summary.by_attribute;
                    entry.params = summary.params;
                    entry.enum_members = summary.enum_members;
                    entry.assigned = summary.assigned;
                }
            }
            _ => {}
        }
    }
    export_names(&names, &mut out);
    if out.by_attribute.is_some() {
        let mut counts = HashMap::new();
        refs::count_bindings(&module.body, source.contains(":="), &mut counts);
        out.bound = counts.into_keys().map(str::to_string).collect();
        out.bound.sort();
    }
    out
}

fn export_names(names: &HashMap<String, Sym>, out: &mut SqlExports) {
    for (name, sym) in names {
        let exported = match sym {
            Sym::Text {
                files: Files::One(path),
                hole: None,
            } => SqlName::Text(path.clone()),
            Sym::Table(keyed) => SqlName::Keyed(keyed.clone()),
            Sym::Templates(dir) => SqlName::Templates(dir.clone()),
            _ => continue,
        };
        out.names.insert(name.clone(), exported);
    }
}

fn nested_imports(
    body: &[Stmt],
    nested: bool,
    imports: &mut HashMap<String, Vec<(u32, String, String)>>,
) {
    for stmt in body {
        let mut found = HashMap::new();
        match stmt {
            Stmt::ImportFrom(import) if nested => record_imports(import, &mut found),
            Stmt::Import(import) if nested => record_module_imports(import, &mut found),
            Stmt::FunctionDef(def) => nested_imports(&def.body, true, imports),
            Stmt::ClassDef(class) => nested_imports(&class.body, true, imports),
            // Either branch's import may be the one in force.
            Stmt::If(i) => {
                nested_imports(&i.body, true, imports);
                for clause in &i.elif_else_clauses {
                    nested_imports(&clause.body, true, imports);
                }
            }
            Stmt::For(f) => {
                nested_imports(&f.body, nested, imports);
                nested_imports(&f.orelse, nested, imports);
            }
            Stmt::While(w) => {
                nested_imports(&w.body, nested, imports);
                nested_imports(&w.orelse, nested, imports);
            }
            Stmt::With(w) => nested_imports(&w.body, nested, imports),
            // `try: from fast import tag` / `except ImportError: from app.slow import tag`.
            Stmt::Try(t) => {
                nested_imports(&t.body, true, imports);
                for handler in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    nested_imports(&h.body, true, imports);
                }
                nested_imports(&t.orelse, nested, imports);
                nested_imports(&t.finalbody, nested, imports);
            }
            _ => {}
        }
        for (name, import) in found {
            imports.entry(name).or_default().push(import);
        }
    }
}

fn record_imports(
    import: &ast::StmtImportFrom,
    imports: &mut HashMap<String, (u32, String, String)>,
) {
    let module = import
        .module
        .as_ref()
        .map(|m| m.to_string())
        .unwrap_or_default();
    for alias in &import.names {
        let local = alias.asname.as_ref().unwrap_or(&alias.name);
        imports.insert(
            local.to_string(),
            (import.level, module.clone(), alias.name.to_string()),
        );
    }
}

// `import app.queries as q` binds the module; `import app.queries` binds `app`. Recorded with
// no imported name.
fn record_module_imports(
    import: &ast::StmtImport,
    imports: &mut HashMap<String, (u32, String, String)>,
) {
    for alias in &import.names {
        let dotted = alias.name.to_string();
        let (local, module) = match &alias.asname {
            Some(asname) => (asname.to_string(), dotted),
            None => {
                let top = dotted.split('.').next().unwrap_or_default().to_string();
                (top.clone(), top)
            }
        };
        imports.insert(local, (0, module, String::new()));
    }
}

// The names `body` binds to `functools.cache`, `functools.lru_cache` or `functools` itself.
fn functools_names(body: &[Stmt]) -> Vec<&str> {
    let mut names = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::ImportFrom(i) if i.module.as_ref().is_some_and(|m| m.as_str() == "functools") => {
                let caches = i
                    .names
                    .iter()
                    .filter(|a| matches!(a.name.as_str(), "cache" | "lru_cache"));
                names.extend(caches.map(|a| a.asname.as_ref().unwrap_or(&a.name).as_str()));
            }
            Stmt::Import(i) => {
                let functools = i.names.iter().filter(|a| a.name.as_str() == "functools");
                names.extend(functools.map(|a| a.asname.as_ref().unwrap_or(&a.name).as_str()));
            }
            _ => {}
        }
    }
    names
}

// The SQL a function returns: one file's, or the file a parameter names (with its position
// and name).
fn function_text(
    def: &ast::StmtFunctionDef,
    names: &HashMap<String, Sym>,
    module_path: &Path,
    caches: &[&str],
) -> Option<(Files, Option<(usize, String)>)> {
    // A decorator other than `functools`' caches may change what the function returns.
    let cached = |d: &ast::Decorator| {
        let head = match &d.expression {
            Expr::Call(c) => &*c.func,
            other => other,
        };
        match head {
            Expr::Name(n) => caches.contains(&n.id.as_str()),
            Expr::Attribute(a) => {
                matches!(a.attr.as_str(), "cache" | "lru_cache")
                    && matches!(&*a.value, Expr::Name(m) if caches.contains(&m.id.as_str()))
            }
            _ => false,
        }
    };
    if !def.decorator_list.iter().all(cached) {
        return None;
    }
    let params: Vec<&str> = def
        .parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .map(|p| p.parameter.name.as_str())
        .collect();
    let mut seeded = names.clone();
    for param in &params {
        seeded.insert(param.to_string(), Sym::key(param));
    }
    let mut walk = Walk::new(module_path, seeded);
    walk.run(&def.body);
    match walk.returned_text()? {
        (files, None) => Some((files, None)),
        (files, Some(hole)) => {
            let position = params.iter().position(|p| *p == hole)?;
            Some((files, Some((position, hole))))
        }
    }
}

fn is_type_checking(test: &Expr) -> bool {
    match test {
        Expr::Name(n) => n.id.as_str() == "TYPE_CHECKING",
        Expr::Attribute(a) => a.attr.as_str() == "TYPE_CHECKING",
        _ => false,
    }
}
