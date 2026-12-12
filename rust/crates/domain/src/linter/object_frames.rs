//! Frames held in annotated fields of other objects (`members.frame`, where `members: Members`
//! and `class Members` declares `frame: Annotated[pd.DataFrame, S]`). Inside a function, each such
//! attribute is rewritten to a name spelled `members.frame`, source range kept.
//!
//! Any code holding the object may have changed its frame, so the schema says which columns to
//! expect but never rules one out: a near miss is a warning, and nothing else is reported.

use super::held_attributes::{attribute_classes, decorated, parameter_annotation, self_field};
use super::*;
use ruff_python_ast::name::Name;
use ruff_python_ast::visitor::transformer::{self as ast_transformer, Transformer};
use ruff_text_size::TextSize;
use std::cell::RefCell;

/// Class -> its annotated frame fields -> the schema each declares.
pub(crate) type FrameFields = HashMap<String, HashMap<String, String>>;

/// A function's start -> the dotted names it can read a declared frame from, with the schemas.
pub(super) type DeclaredFrames = HashMap<TextSize, Vec<(String, String)>>;

const OPEN_SUFFIX: &str = ", ...";

// As in `Annotated[pd.DataFrame, S, ...]`: `S`, and any other columns.
fn open_name(schema: &str) -> String {
    format!("{schema}{OPEN_SUFFIX}")
}

impl Linter {
    // The frames `module`'s functions reach through annotated fields.
    pub(super) fn find_declared_frames(&mut self, module: &ModModule) -> DeclaredFrames {
        self.collect_annotation_aliases(&module.body);
        for stmt in &module.body {
            if let Stmt::ClassDef(class_def) = stmt {
                let fields = self.class_frame_fields(class_def);
                self.frame_fields.insert(class_def.name.to_string(), fields);
            }
        }
        self.frame_fields.retain(|_, fields| !fields.is_empty());
        let mut found = DeclaredFrames::new();
        if self.frame_fields.is_empty() {
            return found;
        }
        let mut functions = Functions {
            found: Vec::new(),
            class: None,
            local_classes: Vec::new(),
            in_function: false,
        };
        functions.visit_body(&module.body);
        for class in functions.local_classes {
            self.frame_fields.remove(class);
        }
        for (func, class) in functions.found {
            // `@validate_call`, `@app.post(..)`: the decorator may build or swap what is given.
            let mut names = if decorated(func) {
                Vec::new()
            } else {
                self.held_frames(&receiver_classes(func), "")
            };
            if let Some(class) = class.filter(|_| is_instance_method(func)) {
                names.extend(self.held_frames(
                    &HashMap::from([("self".to_string(), class.name.to_string())]),
                    "",
                ));
                let mut held = attribute_classes(class);
                // `self.members = o` in another method, or by `setattr`: any object may be there.
                held.retain(|attr, _| !self.is_rebound(&format!(".{attr}")));
                names.extend(self.held_frames(&held, "self."));
            }
            if !names.is_empty() {
                let mut rebound = Rebound::default();
                rebound.visit_body(&func.body);
                names.retain(|(name, _)| !rebound.names.contains(name));
                found.insert(func.range().start(), names);
            }
        }
        self.declared_names = found.values().flatten().cloned().collect();
        found
    }

    // The frame fields of an imported class, with the schemas they name.
    pub(super) fn import_frame_fields(
        &mut self,
        entry: &IndexEntry,
        (class, local): (&str, &str),
        all_schemas: &HashMap<String, Vec<String>>,
        all_schema_locations: &HashMap<String, (String, usize)>,
    ) {
        self.frame_fields.remove(local);
        let Some(fields) = entry.frame_fields.get(class).cloned() else {
            return;
        };
        self.frame_fields.insert(local.to_string(), fields.clone());
        for schema in fields.values() {
            if self.schemas.contains_key(schema) {
                continue;
            }
            if let Some(columns) = entry
                .schemas
                .get(schema)
                .or_else(|| all_schemas.get(schema))
            {
                self.schemas.insert(schema.clone(), columns.clone());
            }
            if let Some(location) = all_schema_locations.get(schema) {
                self.schema_locations
                    .insert(schema.clone(), location.clone());
            }
        }
    }

    // Whether `name` still holds the frame its annotated field declares.
    pub(super) fn is_declared_frame(&self, name: &str) -> bool {
        self.variables.get(name).is_some_and(|(schema, _)| {
            self.declared_names
                .contains(&(name.to_string(), schema.clone()))
        })
    }

    // The frames `holders` hold: with the columns every store into the field gives when they
    // are all queries, else open to columns the declared schema does not name.
    fn held_frames(
        &mut self,
        holders: &HashMap<String, String>,
        prefix: &str,
    ) -> Vec<(String, String)> {
        let mut held = Vec::new();
        for (holder, class) in holders {
            let Some(fields) = self.frame_fields.get(class).cloned() else {
                continue;
            };
            for (field, schema) in fields {
                let name = format!("{prefix}{holder}.{field}");
                if let Some(schema) = self.held_schema(class, &field, &schema) {
                    held.push((name, schema));
                }
            }
        }
        held
    }

    fn held_schema(&mut self, class: &str, field: &str, schema: &str) -> Option<String> {
        match self.stored_field(class, field) {
            field_stores::Stored::Columns(columns, sources) => {
                Some(self.stored_schema(class, field, columns, &sources))
            }
            field_stores::Stored::Broken(site) if !schema.is_empty() => {
                let open = open_name(schema);
                if !site.is_empty() {
                    self.trace_breaks.entry(open.clone()).or_insert(site);
                }
                Some(open)
            }
            field_stores::Stored::Broken(_) => None,
        }
    }

    fn stored_schema(
        &mut self,
        class: &str,
        field: &str,
        columns: Vec<String>,
        sources: &[String],
    ) -> String {
        let name = format!("__inferred_{class}.{field}_stored");
        if !self.schemas.contains_key(&name) {
            self.schemas.insert(name.clone(), columns);
            self.schema_origins.insert(name.clone(), sources.join(", "));
        }
        name
    }

    // `open`, which stands for a declared schema (see `open_name`) with any other columns.
    fn register_open_schema(&mut self, open: &str) {
        let schema = open.trim_end_matches(OPEN_SUFFIX);
        let Some(columns) = self.schemas.get(schema).cloned() else {
            return;
        };
        self.schemas.insert(open.to_string(), columns);
        if let Some(location) = self.schema_locations.get(schema).cloned() {
            self.schema_locations.insert(open.to_string(), location);
        }
        let mut columns = self.open_columns.get(schema).cloned().unwrap_or_default();
        columns.any = true;
        self.set_open_columns(open, Some(columns));
    }

    // The frame fields `class_def` declares or inherits.
    fn class_frame_fields(&self, class_def: &ast::StmtClassDef) -> HashMap<String, String> {
        let mut fields = class_def
            .bases()
            .first()
            .and_then(|base| self.frame_fields.get(base.as_name_expr()?.id.as_str()))
            .cloned()
            .unwrap_or_default();
        let mut annotated = std::collections::HashSet::new();
        for stmt in &class_def.body {
            match stmt {
                Stmt::AnnAssign(ann) => {
                    if let Expr::Name(name) = &*ann.target {
                        annotated.insert(name.id.as_str());
                        let annotation = Some(&*ann.annotation);
                        self.declare_field(&mut fields, name.id.as_str(), annotation, true);
                    }
                }
                Stmt::Assign(assign) => {
                    for name in assign.targets.iter().filter_map(Expr::as_name_expr) {
                        fields.remove(name.id.as_str());
                    }
                }
                Stmt::FunctionDef(func) if func.name.as_str() == "__init__" => {
                    self.declare_init_fields(&mut fields, &annotated, func);
                }
                Stmt::FunctionDef(func) => {
                    let returns = func.returns.as_deref().filter(|_| is_property(func));
                    self.declare_field(&mut fields, func.name.as_str(), returns, false);
                }
                _ => {}
            }
        }
        fields
    }

    // A field annotated as a frame with no closed schema is held under the empty schema: only
    // what is stored into it can say its columns.
    fn declare_field(
        &self,
        fields: &mut HashMap<String, String>,
        name: &str,
        annotation: Option<&Expr>,
        stored: bool,
    ) {
        match annotation.and_then(|a| self.annotated_frame(a)) {
            // `...` leaves the frame open to columns its schema does not name.
            Some(frame) if !frame.open => fields.insert(name.to_string(), frame.schema),
            _ if stored && annotation.is_some_and(frame_params::is_frame_annotation) => {
                fields.insert(name.to_string(), String::new())
            }
            _ => fields.remove(name),
        };
    }

    // `self.frame: Annotated[..] = ...`, and `self.frame = frame` for an annotated parameter.
    fn declare_init_fields(
        &self,
        fields: &mut HashMap<String, String>,
        annotated: &std::collections::HashSet<&str>,
        init: &ast::StmtFunctionDef,
    ) {
        for stmt in &init.body {
            match stmt {
                Stmt::AnnAssign(ann) => {
                    if let Some(field) = self_field(&ann.target) {
                        self.declare_field(fields, field, Some(&ann.annotation), true);
                    }
                }
                Stmt::Assign(assign) => {
                    let annotation = parameter_annotation(init, &assign.value);
                    let stored = assign.targets.iter().filter_map(self_field);
                    for field in stored.filter(|f| !annotated.contains(f)) {
                        self.declare_field(fields, field, annotation, true);
                    }
                }
                _ => {}
            }
        }
    }

    // At a function's entry, each declared frame it can reach has its declared schema.
    pub(super) fn bind_declared_frames(&mut self, func_def: &ast::StmtFunctionDef, line: usize) {
        for (name, schema) in self
            .declared_frames
            .get(&func_def.range().start())
            .cloned()
            .unwrap_or_default()
        {
            if schema.ends_with(OPEN_SUFFIX) {
                self.register_open_schema(&schema);
            }
            if self.schemas.contains_key(&schema) {
                self.variables.insert(name, (schema, line));
            }
        }
    }
}

fn is_property(func: &ast::StmtFunctionDef) -> bool {
    func.decorator_list.iter().any(|d| {
        matches!(
            ast_extract::decorator_name(&d.expression),
            Some("property" | "cached_property")
        )
    })
}

fn is_instance_method(func: &ast::StmtFunctionDef) -> bool {
    func.parameters
        .args
        .first()
        .is_some_and(|p| p.parameter.name.as_str() == "self")
}

// Every function of a module, with the class a method belongs to.
struct Functions<'a> {
    found: Vec<(&'a ast::StmtFunctionDef, Option<&'a ast::StmtClassDef>)>,
    class: Option<&'a ast::StmtClassDef>,
    // Classes a function defines, which may share a name with another.
    local_classes: Vec<&'a str>,
    in_function: bool,
}

// The dotted names a function rebinds or takes columns from, which then hold other columns.
#[derive(Default)]
struct Rebound {
    names: std::collections::HashSet<String>,
}

impl<'a> Visitor<'a> for Rebound {
    fn visit_expr(&mut self, expr: &'a Expr) {
        let changed = match expr {
            Expr::Attribute(attr) if !attr.ctx.is_load() => Some(expr),
            Expr::Subscript(subscript) if subscript.ctx.is_del() => Some(&*subscript.value),
            Expr::Call(call) => call
                .func
                .as_attribute_expr()
                .filter(|m| m.attr.as_str() == "pop" || keyword(call, "inplace").is_some())
                .map(|method| &*method.value),
            _ => None,
        };
        self.names.extend(changed.and_then(dotted_name));
        ast_visitor::walk_expr(self, expr);
    }
}

impl<'a> Visitor<'a> for Functions<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        let outer = (self.class, self.in_function);
        match stmt {
            Stmt::ClassDef(class) => {
                if self.in_function {
                    self.local_classes.push(class.name.as_str());
                }
                self.class = Some(class);
            }
            Stmt::FunctionDef(func) => {
                self.found.push((func, self.class));
                self.class = None;
                self.in_function = true;
            }
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
        (self.class, self.in_function) = outer;
    }

    fn visit_expr(&mut self, _: &'a Expr) {}
}

struct Rewriter<'a> {
    declared: &'a DeclaredFrames,
    // The names of each enclosing function.
    active: RefCell<Vec<&'a [(String, String)]>>,
}

impl Rewriter<'_> {
    fn declared_name(&self, attr: &ast::ExprAttribute) -> Option<String> {
        let active = self.active.borrow();
        let field = attr.attr.as_str();
        let names = || active.iter().flat_map(|names| names.iter());
        names().find(|(name, _)| name.rsplit('.').next() == Some(field))?;
        let dotted = format!("{}.{field}", dotted_name(&attr.value)?);
        names().any(|(name, _)| *name == dotted).then_some(dotted)
    }
}

impl Transformer for Rewriter<'_> {
    fn visit_stmt(&self, stmt: &mut Stmt) {
        let names = match stmt {
            Stmt::FunctionDef(func) => self.declared.get(&func.range().start()),
            _ => None,
        };
        if let Some(names) = names {
            self.active.borrow_mut().push(names);
        }
        ast_transformer::walk_stmt(self, stmt);
        if names.is_some() {
            self.active.borrow_mut().pop();
        }
    }

    fn visit_expr(&self, expr: &mut Expr) {
        if let Expr::Attribute(attr) = expr {
            if let Some(name) = self.declared_name(attr) {
                *expr = Expr::Name(ast::ExprName {
                    node_index: ast::AtomicNodeIndex::default(),
                    range: attr.range,
                    id: Name::new(name),
                    ctx: attr.ctx,
                });
                return;
            }
        }
        ast_transformer::walk_expr(self, expr);
    }
}

/// `module` with the attributes in `declared` rewritten to names; `None` when there are none.
pub(super) fn rewrite(module: &ModModule, declared: &DeclaredFrames) -> Option<ModModule> {
    if declared.is_empty() {
        return None;
    }
    let mut rewritten = module.clone();
    let rewriter = Rewriter {
        declared,
        active: RefCell::default(),
    };
    for stmt in &mut rewritten.body {
        rewriter.visit_stmt(stmt);
    }
    Some(rewritten)
}
