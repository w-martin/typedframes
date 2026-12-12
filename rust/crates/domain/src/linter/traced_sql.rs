//! Following an expression back to the `.sql` file whose text it is, through the SQL sources
//! each module exports (see `crate::sql_sources`), the locals of the function being checked
//! and the fields of the class it belongs to.

use super::*;
use crate::sql_sources::{self, Ref, SqlClass, SqlExports, SqlName};

// How many names, attributes, imports or references one expression is followed through.
pub(super) const MAX_HOPS: usize = 24;

// How many steps one trace may take: a local bound several ways, through others bound several
// ways, multiplies them.
const MAX_STEPS: usize = 2_000;

/// What an expression stands for on the way to a file.
#[derive(Clone)]
pub(super) enum Obj {
    Module(String),
    // A module-level name, with the file it is defined in.
    Name(String, SqlName),
    Class(String, SqlClass),
    // An instance or enum member of a class defined in a file, with the values filling the
    // class's holes and parameters.
    Object(String, SqlClass, HashMap<String, String>),
    Template(PathBuf),
    Text(PathBuf),
}

/// Where names are looked up: a module, the literal arguments the function being followed
/// was called with, whether the checked function's locals apply, and what `self` is.
#[derive(Clone)]
pub(super) struct Scope {
    pub(super) file: String,
    pub(super) args: HashMap<String, String>,
    pub(super) locals: bool,
    pub(super) this: Option<Box<Obj>>,
}

impl Linter {
    pub(super) fn collect_sql_sources(&mut self, module: &ModModule, source: &str, path: &Path) {
        self.sql_module = path.to_string_lossy().into_owned();
        let sites = frame_params::frame_params(module);
        (self.frame_params, self.frame_attributes) = (sites.params, sites.attributes);
        self.frame_constructors = sites.constructors;
        self.stored_fields.borrow_mut().clear();
        self.trace_breaks.clear();
        self.load_breaks.clear();
        self.exact_loads.clear();
        let indexed = self.project_index.as_ref().and_then(|index| {
            let entry = index.files.get(&self.sql_module)?;
            (entry.source_hash == crate::index::source_hash(source)).then_some(entry)
        });
        // Indexed as it is now: what the index read of it, stores included.
        if let Some(entry) = indexed {
            self.sql_exports = entry.sql_exports.clone();
            self.stores_indexed = true;
            self.field_stores.clear();
            self.param_effects.clear();
            self.unsafe_uses.clear();
            return;
        }
        self.stores_indexed = false;
        self.sql_exports = if sql_sources::may_read_files(source) {
            let module_path = self
                .fs
                .canonicalize(path)
                .unwrap_or_else(|_| path.to_path_buf());
            sql_sources::export_sql(module, source, &module_path)
        } else {
            sql_sources::references_only(module, source)
        };
        // A class this module defines without a frame attribute takes no frame; one it imports
        // may.
        let (classes, imports) = (&self.frame_constructors, &self.sql_exports.imports);
        // `from app.model import *` may bring in any class.
        let star = imports.contains_key("*");
        let relevant = |class: &str| match class.split_once('.') {
            Some((module, _)) => imports.contains_key(module),
            None => {
                star && class.starts_with(|c: char| c.is_ascii_uppercase())
                    || classes.contains_key(class)
                    || imports
                        .get(class)
                        .is_some_and(|(_, _, name)| !name.is_empty())
            }
        };
        let imported = |name: &str| imports.contains_key(name);
        let stores = sql_sources::field_stores(module, source, &relevant, &imported);
        self.field_stores = stores.fields;
        self.param_effects = stores.effects;
        self.unsafe_uses = stores.unsafe_uses;
        self.sql_exports.rebound.extend(stores.rebound);
    }

    fn own_entry(&self) -> Option<&crate::index::IndexEntry> {
        if !self.stores_indexed {
            return None;
        }
        self.project_index.as_ref()?.files.get(&self.sql_module)
    }

    pub(super) fn own_field_stores(&self) -> &[sql_sources::FieldStore] {
        self.own_entry()
            .map_or(&self.field_stores, |e| &e.field_stores)
    }

    pub(super) fn own_param_effects(&self) -> &HashMap<String, sql_sources::ParamEffects> {
        self.own_entry()
            .map_or(&self.param_effects, |e| &e.param_effects)
    }

    pub(super) fn own_unsafe_uses(&self) -> &std::collections::BTreeMap<String, usize> {
        self.own_entry()
            .map_or(&self.unsafe_uses, |e| &e.unsafe_uses)
    }

    pub(super) fn traces_sql(&self) -> bool {
        self.sql_exports.reads_sql()
            || self
                .project_index
                .as_ref()
                .is_some_and(|index| index.reads_sql_files)
    }

    /// The `.sql` file whose text `expr` is, when it can be followed there.
    pub(super) fn traced_sql_file(&self, expr: &Expr) -> Option<PathBuf> {
        if !self.traces_sql() {
            return None;
        }
        match self.sql_object(&self.checked_scope(), expr, 0)? {
            Obj::Text(path) | Obj::Name(_, SqlName::Text(path)) => Some(path),
            _ => None,
        }
    }

    // The function being checked, in this file, with `self` an instance of its class.
    pub(super) fn checked_scope(&self) -> Scope {
        let this = self.current_class_name.as_ref().and_then(|name| {
            let class = self.sql_exports.classes.get(name)?.clone();
            Some(Box::new(Obj::Object(
                self.sql_module.clone(),
                class,
                HashMap::new(),
            )))
        });
        Scope {
            file: self.sql_module.clone(),
            args: HashMap::new(),
            locals: true,
            this,
        }
    }

    pub(super) fn sql_object(&self, scope: &Scope, expr: &Expr, hops: usize) -> Option<Obj> {
        let depth = self.sql_depth.get();
        if depth == 0 {
            self.sql_steps.set(0);
        }
        let steps = self.sql_steps.get() + 1;
        self.sql_steps.set(steps);
        if steps > MAX_STEPS {
            return None;
        }
        self.sql_depth.set(depth + 1);
        let found = self.sql_object_of(scope, expr, hops);
        self.sql_depth.set(depth);
        if found.is_none() && self.recording_breaks.get() {
            self.note_break(scope, expr);
        }
        found
    }

    fn sql_object_of(&self, scope: &Scope, expr: &Expr, hops: usize) -> Option<Obj> {
        if hops > MAX_HOPS {
            return None;
        }
        match expr {
            Expr::Name(n) => self.sql_name(scope, n.id.as_str(), hops),
            Expr::Attribute(a) => {
                let base = self.sql_object(scope, &a.value, hops + 1)?;
                self.sql_attribute(base, a.attr.as_str(), hops + 1)
            }
            Expr::Subscript(s) => match self.sql_object(scope, &s.value, hops + 1)? {
                Obj::Name(_, SqlName::Keyed(keyed)) => {
                    keyed.file(&sql_literal(scope, &s.slice)?).map(Obj::Text)
                }
                _ => None,
            },
            Expr::Call(call) => self.sql_call(scope, call, hops),
            _ => None,
        }
    }

    fn sql_name(&self, scope: &Scope, name: &str, hops: usize) -> Option<Obj> {
        if name == "self" {
            return scope.this.as_deref().cloned();
        }
        if scope.args.contains_key(name) {
            return None;
        }
        if scope.locals {
            if let Some(bound) = self.sql_locals.get(name) {
                return self.sql_local(scope, bound.as_deref()?, hops);
            }
        }
        self.sql_lookup(&scope.file, name, hops)
    }

    // A local bound only by assignments: what they all stand for.
    fn sql_local(&self, scope: &Scope, values: &[Expr], hops: usize) -> Option<Obj> {
        if let [value] = values {
            return self.sql_object(scope, value, hops + 1);
        }
        let mut files = values
            .iter()
            .map(|value| match self.sql_object(scope, value, hops + 1) {
                Some(Obj::Text(path) | Obj::Name(_, SqlName::Text(path))) => Some(path),
                _ => None,
            });
        let first = files.next()??;
        files
            .all(|other| other.as_ref() == Some(&first))
            .then_some(Obj::Text(first))
    }

    /// Whether the project sets `name` (a module's name, or `.attr` an object's attribute) from
    /// outside where it is defined, so what it was bound to may not be what it holds.
    pub(super) fn is_rebound(&self, name: &str) -> bool {
        let any = if name.starts_with('.') { ".*" } else { "*" };
        let own = &self.sql_exports.rebound;
        let project = self.project_index.as_ref().map(|i| &i.all_rebound);
        [name, any]
            .iter()
            .any(|n| own.contains(*n) || project.is_some_and(|p| p.contains(*n)))
    }

    /// Whether `key` itself was set from outside, not through a wildcard: `.read_sql` set on
    /// an object, where `setattr(self, name, ..)` (`.*`) reaches only that object.
    pub(super) fn is_rebound_exact(&self, key: &str) -> bool {
        let project = self.project_index.as_ref().map(|i| &i.all_rebound);
        self.sql_exports.rebound.contains(key) || project.is_some_and(|p| p.contains(key))
    }

    pub(super) fn sql_exports_of(&self, file: &str) -> Option<&SqlExports> {
        if file == self.sql_module {
            return Some(&self.sql_exports);
        }
        Some(&self.project_index.as_ref()?.files.get(file)?.sql_exports)
    }

    // What `name` stands for in `file`: a name or class it defines, or one it imports.
    pub(super) fn sql_lookup(&self, file: &str, name: &str, hops: usize) -> Option<Obj> {
        if hops > MAX_HOPS {
            return None;
        }
        let exports = self.sql_exports_of(file)?;
        // `queries.SQL = ..` from another module: what the module works its SQL out from.
        let changed = |g: &String| self.is_rebound(g) || self.is_rebound(&format!("{g}."));
        if self.is_rebound(name) || exports.globals.iter().any(changed) {
            return None;
        }
        if let Some(found) = exports.names.get(name) {
            return match found {
                SqlName::Ref(reference) if !reference.function => {
                    self.sql_reference(file, reference, HashMap::new(), None, hops)
                }
                _ => Some(Obj::Name(file.to_string(), found.clone())),
            };
        }
        if let Some(class) = exports.classes.get(name) {
            return Some(Obj::Class(file.to_string(), class.clone()));
        }
        let (level, module, original) = exports.imports.get(name)?;
        if original.is_empty() {
            return self
                .resolve_sql_module(file, *level, module)
                .map(Obj::Module);
        }
        // `from pkg import queries`: a name the package defines or imports, else its submodule.
        let package = self.resolve_sql_module(file, *level, module);
        if let Some(found) = package
            .as_deref()
            .and_then(|p| self.sql_lookup(p, original, hops + 1))
        {
            return Some(found);
        }
        let submodule = crate::index::join_module(module, original);
        self.resolve_sql_module(file, *level, &submodule)
            .map(Obj::Module)
    }

    /// What a reference recorded in `file` stands for, its parameters bound to `args`.
    pub(super) fn sql_reference(
        &self,
        file: &str,
        reference: &Ref,
        args: HashMap<String, String>,
        this: Option<Box<Obj>>,
        hops: usize,
    ) -> Option<Obj> {
        let parsed = ruff_python_parser::parse_expression(&reference.text).ok()?;
        let scope = Scope {
            file: file.to_string(),
            args,
            locals: false,
            this,
        };
        self.sql_object(&scope, parsed.expr(), hops + 1)
    }

    // `pkg.queries` where `pkg` is a package: its `queries` module.
    pub(super) fn submodule(&self, package: &str, name: &str) -> Option<String> {
        let init = Path::new(package);
        if init.file_name()? != "__init__.py" {
            return None;
        }
        let dir = init.parent()?;
        let files = &self.project_index.as_ref()?.files;
        [
            dir.join(format!("{name}.py")),
            dir.join(name).join("__init__.py"),
        ]
        .iter()
        .filter_map(|p| p.to_str())
        .find(|p| files.contains_key(*p))
        .map(str::to_string)
    }

    pub(super) fn resolve_sql_module(
        &self,
        importer: &str,
        level: u32,
        module: &str,
    ) -> Option<String> {
        let index = self.project_index.as_ref()?;
        let root = self.project_root.as_ref()?;
        // Asked again for every hop of every traced value, and each answer probes the disk.
        let key = (importer.to_string(), level, module.to_string());
        if let Some(known) = index
            .resolved
            .read()
            .ok()
            .and_then(|r| r.get(&key).cloned())
        {
            return known;
        }
        let own_root = std::cell::OnceCell::new();
        let found = module_imports::resolve_import(
            &*self.fs,
            index,
            level,
            module,
            Some(Path::new(importer)),
            &own_root,
            root,
        );
        if let Ok(mut resolved) = index.resolved.write() {
            resolved.insert(key, found.clone());
        }
        found
    }
}

/// A string `expr` stands for in `scope`: a literal, or a parameter bound to one.
pub(super) fn sql_literal(scope: &Scope, expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) => scope.args.get(n.id.as_str()).cloned(),
        _ => ast_extract::extract_string_literal(expr).map(str::to_string),
    }
}
