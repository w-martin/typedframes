use super::*;

// What a frame annotation says: the schema it names, and whether a trailing `...` leaves the
// frame open to columns the schema does not list.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct AnnotatedFrame {
    pub(crate) schema: String,
    pub(crate) open: bool,
}

impl Linter {
    // Module-level `X = Annotated[...]`, `X: TypeAlias = ...` and `type X = ...`, so an
    // annotation naming `X` reads as what it stands for.
    pub(super) fn collect_annotation_aliases(&mut self, body: &[Stmt]) {
        self.annotation_aliases.extend(aliases_defined(body));
    }

    // The aliases another module of the project defines, for the names this module imports, with
    // the schemas they name.
    pub(super) fn import_annotation_aliases(&mut self, module: &ModModule, index: &ProjectIndex) {
        let aliases = &index.all_annotation_aliases;
        let own = Self::own_bindings(module);
        for stmt in &module.body {
            let Stmt::ImportFrom(import) = stmt else {
                continue;
            };
            for alias in &import.names {
                let local = alias.asname.as_ref().unwrap_or(&alias.name);
                let Some(frame) = aliases.get(alias.name.as_str()) else {
                    continue;
                };
                if own.contains(local.as_str()) {
                    continue;
                }
                self.annotation_aliases
                    .entry(local.to_string())
                    .or_insert_with(|| frame.clone());
                self.adopt_alias_schema(&frame.schema, index);
            }
        }
    }

    // An alias read through the module it is imported from, which a name two modules define
    // differently needs: `from m2 import Frame`, `from pkg import Frame` where `pkg` re-exports
    // it, and `import m2` for `m2.Frame`.
    pub(super) fn import_module_aliases(
        &mut self,
        index: &ProjectIndex,
        module: &ModModule,
        project_root: &Path,
        importer: Option<&Path>,
    ) {
        let own_root = std::cell::OnceCell::new();
        let resolve = |level: u32, name: &str, from: Option<&Path>| {
            super::module_imports::resolve_import(
                &*self.fs,
                index,
                level,
                name,
                from,
                &own_root,
                project_root,
            )
        };
        let mut found: Vec<(String, AnnotatedFrame)> = Vec::new();
        for stmt in top_level_and_type_checking_stmts(module) {
            match stmt {
                Stmt::ImportFrom(import) => {
                    found.extend(from_import_aliases(index, import, importer, &resolve));
                }
                Stmt::Import(import) => {
                    found.extend(module_import_aliases(index, import, importer, &resolve));
                }
                _ => {}
            }
        }
        let own = Self::own_bindings(module);
        for (local, frame) in found {
            if own.contains(local.split('.').next().unwrap_or(&local)) {
                continue;
            }
            self.adopt_alias_schema(&frame.schema, index);
            self.annotation_aliases.insert(local, frame);
        }
    }

    fn adopt_alias_schema(&mut self, schema: &str, index: &ProjectIndex) {
        if self.schemas.contains_key(schema) {
            return;
        }
        if let Some(columns) = index.all_schemas.get(schema) {
            self.schemas.insert(schema.to_string(), columns.clone());
        }
        if let Some(location) = index.all_schema_locations.get(schema) {
            self.schema_locations
                .insert(schema.to_string(), location.clone());
        }
    }

    // A function body's own aliases, and its other bindings hiding outer ones of the same name
    // (`Frame = ...`, `class Frame`, `import m6 as m` for `m.Frame`). The outer aliases, to restore.
    pub(super) fn enter_alias_scope(
        &mut self,
        body: &[Stmt],
        parameters: &ast::Parameters,
    ) -> Option<HashMap<String, AnnotatedFrame>> {
        let local = aliases_defined(body);
        if local.is_empty() && self.annotation_aliases.is_empty() {
            return None;
        }
        let mut bound = local_bindings(body.iter());
        bound.extend(parameters.iter().map(|p| p.name().to_string()));
        let hidden = |name: &String| bound.contains(name.split('.').next().unwrap_or(name));
        if local.is_empty() && !self.annotation_aliases.keys().any(hidden) {
            return None;
        }
        let outer = self.annotation_aliases.clone();
        self.annotation_aliases.retain(|name, _| !hidden(name));
        self.annotation_aliases.extend(local);
        Some(outer)
    }

    // Names the module binds itself, other than by an import: an imported alias of the same
    // name does not replace them.
    fn own_bindings(module: &ModModule) -> std::collections::HashSet<String> {
        local_bindings(
            module
                .body
                .iter()
                .filter(|stmt| !matches!(stmt, Stmt::Import(_) | Stmt::ImportFrom(_))),
        )
    }

    pub(crate) fn annotated_frame(&self, annotation: &Expr) -> Option<AnnotatedFrame> {
        // `df: "Annotated[pl.DataFrame, S] | None"`: a forward reference, read as written.
        if let Expr::StringLiteral(text) = annotation {
            if !text.value.to_str().contains("DataFrame[") {
                let parsed = ruff_python_parser::parse_expression(text.value.to_str()).ok()?;
                return self.annotated_frame(parsed.expr());
            }
        }
        let annotation = unwrap_optional(annotation);
        if let Expr::Name(name) = annotation {
            if let Some(frame) = self.annotation_aliases.get(name.id.as_str()) {
                return Some(frame.clone());
            }
        }
        // `m2.Frame`, with `m2` a module this file imports.
        if let Expr::Attribute(attr) = annotation {
            if let Some(module) = dotted_name(&attr.value) {
                let qualified = format!("{module}.{}", attr.attr);
                if let Some(frame) = self.annotation_aliases.get(&qualified) {
                    return Some(frame.clone());
                }
            }
        }
        written_frame(annotation)
    }

    // The columns a frame annotated with `schema` must have.
    pub(crate) fn required_columns(&self, schema: &str) -> Option<Vec<String>> {
        let columns = self.schemas.get(schema)?;
        let unrequired = self.unrequired_columns.get(schema);
        Some(
            columns
                .iter()
                .filter(|c| !unrequired.is_some_and(|u| u.contains(c)))
                .cloned()
                .collect(),
        )
    }

    // The declared column order a frame must match exactly, for a closed annotation naming a
    // schema in pyrefly's own form.
    pub(crate) fn exact_columns(&self, frame: &AnnotatedFrame) -> Option<&Vec<String>> {
        if frame.open || !self.exact_schemas.contains(&frame.schema) {
            return None;
        }
        self.schemas.get(&frame.schema)
    }
}

// Every name a block binds at its own level: assignment targets, `def`/`class` names, imports.
fn local_bindings<'a>(
    body: impl IntoIterator<Item = &'a Stmt>,
) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    let mut targets: Vec<&Expr> = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::Assign(a) => targets.extend(a.targets.iter()),
            Stmt::AnnAssign(a) if a.value.is_some() => targets.push(&a.target),
            Stmt::TypeAlias(a) => targets.push(&a.name),
            Stmt::FunctionDef(d) => {
                names.insert(d.name.to_string());
            }
            Stmt::ClassDef(c) => {
                names.insert(c.name.to_string());
            }
            Stmt::Import(i) => names.extend(i.names.iter().map(|a| {
                let local = a.asname.as_ref().unwrap_or(&a.name);
                local
                    .as_str()
                    .split('.')
                    .next()
                    .unwrap_or_default()
                    .to_string()
            })),
            Stmt::ImportFrom(i) => names.extend(
                i.names
                    .iter()
                    .map(|a| a.asname.as_ref().unwrap_or(&a.name).to_string()),
            ),
            _ => {}
        }
    }
    while let Some(target) = targets.pop() {
        match target {
            Expr::Name(n) => {
                names.insert(n.id.to_string());
            }
            Expr::Tuple(t) => targets.extend(t.elts.iter()),
            Expr::List(l) => targets.extend(l.elts.iter()),
            _ => {}
        }
    }
    names
}

// The file a module name resolves to: `(level, name, importing file)`.
type Resolve<'a> = dyn Fn(u32, &str, Option<&Path>) -> Option<String> + 'a;

// `from m2 import Frame [as F]`: each name the module (or one it re-exports from) defines.
fn from_import_aliases(
    index: &ProjectIndex,
    import: &ast::StmtImportFrom,
    importer: Option<&Path>,
    resolve: &Resolve,
) -> Vec<(String, AnnotatedFrame)> {
    let name = import
        .module
        .as_ref()
        .map(|m| m.id.as_str())
        .unwrap_or_default();
    let Some(file) = resolve(import.level, name, importer) else {
        return Vec::new();
    };
    import
        .names
        .iter()
        .filter_map(|alias| {
            let local = alias.asname.as_ref().unwrap_or(&alias.name);
            module_alias(index, &file, alias.name.as_str(), resolve).map(|f| (local.to_string(), f))
        })
        .collect()
}

// `import a.b` is read as `a.b.Frame`, `import a.b as m` as `m.Frame`.
fn module_import_aliases(
    index: &ProjectIndex,
    import: &ast::StmtImport,
    importer: Option<&Path>,
    resolve: &Resolve,
) -> Vec<(String, AnnotatedFrame)> {
    let mut found = Vec::new();
    for alias in &import.names {
        let local = alias.asname.as_ref().unwrap_or(&alias.name);
        let Some(entry) =
            resolve(0, alias.name.as_str(), importer).and_then(|f| index.files.get(&f))
        else {
            continue;
        };
        found.extend(
            entry
                .annotation_aliases
                .iter()
                .map(|(name, frame)| (format!("{local}.{name}"), frame.clone())),
        );
    }
    found
}

// `name` as `file` defines it, or as the module it imports it from does, a few hops on.
fn module_alias(
    index: &ProjectIndex,
    file: &str,
    name: &str,
    resolve: &Resolve,
) -> Option<AnnotatedFrame> {
    let mut file = file.to_string();
    for _ in 0..4 {
        let entry = index.files.get(&file)?;
        if let Some(frame) = entry.annotation_aliases.get(name) {
            return Some(frame.clone());
        }
        let source = entry.imports.get(name)?;
        file = resolve(0, source, Some(Path::new(&file)))?;
    }
    None
}

// Module- or function-level `X = Annotated[...]`, `X: TypeAlias = ...` and `type X = ...`.
fn aliases_defined(body: &[Stmt]) -> Vec<(String, AnnotatedFrame)> {
    let mut found = Vec::new();
    for stmt in body {
        let (name, value) = match stmt {
            Stmt::Assign(assign) => match assign.targets.as_slice() {
                [Expr::Name(name)] => (name, &*assign.value),
                _ => continue,
            },
            Stmt::AnnAssign(ann) => match (&*ann.target, &ann.value) {
                (Expr::Name(name), Some(value)) if is_type_alias(&ann.annotation) => {
                    (name, &**value)
                }
                _ => continue,
            },
            Stmt::TypeAlias(alias) => match &*alias.name {
                Expr::Name(name) => (name, &*alias.value),
                _ => continue,
            },
            _ => continue,
        };
        if let Some(frame) = written_frame(unwrap_optional(value)) {
            found.push((name.id.to_string(), frame));
        }
    }
    found
}

pub(super) fn dotted_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(name) => Some(name.id.to_string()),
        Expr::Attribute(attr) => Some(format!("{}.{}", dotted_name(&attr.value)?, attr.attr)),
        _ => None,
    }
}

fn is_type_alias(annotation: &Expr) -> bool {
    match annotation {
        Expr::Name(name) => name.id.as_str() == "TypeAlias",
        Expr::Attribute(attr) => attr.attr.as_str() == "TypeAlias",
        _ => false,
    }
}

// `Optional[X]`, `Union[X, None]`, `X | None`: the `X` a passed frame must fit.
fn unwrap_optional(annotation: &Expr) -> &Expr {
    let is_none = |e: &Expr| matches!(e, Expr::NoneLiteral(_));
    match annotation {
        Expr::BinOp(op) if matches!(op.op, ast::Operator::BitOr) => {
            if is_none(&op.right) {
                unwrap_optional(&op.left)
            } else if is_none(&op.left) {
                unwrap_optional(&op.right)
            } else {
                annotation
            }
        }
        Expr::Subscript(sub) => {
            let name = match &*sub.value {
                Expr::Name(n) => n.id.as_str(),
                Expr::Attribute(a) => a.attr.as_str(),
                _ => return annotation,
            };
            match (name, &*sub.slice) {
                ("Optional", inner) => unwrap_optional(inner),
                ("Union", Expr::Tuple(t)) if t.elts.len() == 2 => {
                    match t.elts.iter().position(is_none) {
                        Some(i) => unwrap_optional(&t.elts[1 - i]),
                        None => annotation,
                    }
                }
                _ => annotation,
            }
        }
        _ => annotation,
    }
}

fn written_frame(annotation: &Expr) -> Option<AnnotatedFrame> {
    let schema = ast_extract::extract_schema_from_annotation(annotation)?;
    Some(AnnotatedFrame {
        schema: schema.to_string(),
        open: ast_extract::annotation_is_open(annotation),
    })
}
