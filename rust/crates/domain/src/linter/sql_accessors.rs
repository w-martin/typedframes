use super::*;

// How deep into a call's arguments a SQL reference is looked for: `repo.get(query.x)` and
// `repo.get(QueryDTO(query.x))`.
const MAX_ARGUMENT_DEPTH: usize = 2;

impl Linter {
    // SQL text an expression names by file rather than spelling out: a string literal ending
    // `.sql` (project-root relative), or `name.attr` where `name` is imported from a module
    // that sits beside `attr.sql` -- the layout of a query accessor that loads each `.sql`
    // file of its folder as an attribute (`query = Queries()`, then `query.inference`).
    // Placeholders of a template are neutralised (see `sql::neutralise_template`).
    pub(super) fn sql_file_reference_text(&self, expr: &Expr) -> Option<String> {
        let text = match expr {
            Expr::Attribute(attr) => self.sql_accessor_text(attr),
            _ => ast_extract::extract_string_literal(expr)
                .filter(|s| s.to_ascii_lowercase().ends_with(".sql"))
                .and_then(|s| self.read_sql_once(Path::new(s))),
        }?;
        Some(sql::neutralise_template(&text))
    }

    fn sql_accessor_text(&self, attr: &ast::ExprAttribute) -> Option<String> {
        let Expr::Name(base) = &*attr.value else {
            return None;
        };
        let (module_file, imported) = self.imported_module_files.get(base.id.as_str())?;
        let dir = Path::new(module_file).parent()?;
        let file = format!("{}.sql", attr.attr);
        // `from pkg.queries import query` reads beside `queries.py` or `queries/__init__.py`;
        // `from pkg import queries` names the package itself, one folder further down.
        [dir.join(&file), dir.join(imported).join(&file)]
            .iter()
            .find_map(|path| self.read_sql_once(path))
    }

    fn read_sql_once(&self, path: &Path) -> Option<String> {
        let mut used = self.sql_reference_reads.get();
        let text = self.read_sql_file(path, &mut used);
        self.sql_reference_reads.set(used);
        text
    }

    // The columns a call's SQL argument selects, when it names its SQL by file.
    fn sql_argument_columns(&self, call: &ast::ExprCall, depth: usize) -> Option<Vec<String>> {
        let arguments = call
            .arguments
            .args
            .iter()
            .chain(call.arguments.keywords.iter().map(|k| &k.value));
        for argument in arguments {
            if let Some(text) = self.sql_file_reference_text(argument) {
                return match sql::columns_from_select(&text, self.sql_dialect) {
                    sql::SqlOutcome::Columns(columns) => Some(columns),
                    _ => None,
                };
            }
            let nested = match argument {
                Expr::Call(inner) if depth < MAX_ARGUMENT_DEPTH => {
                    self.sql_argument_columns(inner, depth + 1)
                }
                _ => None,
            };
            if nested.is_some() {
                return nested;
            }
        }
        None
    }

    // Whether `call` is already known to give a frame of unknown columns: a function, a
    // method of `self`, of a parameter's class or of a `self.<attr>`'s class (a Protocol
    // included) annotated to return a bare frame.
    fn returns_open_frame(&self, call: &ast::ExprCall) -> bool {
        let marker = match &*call.func {
            Expr::Name(f) => self.functions.get(f.id.as_str()).cloned(),
            Expr::Attribute(method) => match &*method.value {
                Expr::Name(n) if matches!(n.id.as_str(), "self" | "cls") => {
                    self.resolve_self_method(method.attr.as_str())
                }
                Expr::Name(n) => self
                    .receiver_classes
                    .get(n.id.as_str())
                    .and_then(|class| self.resolve_method_on_class(class, method.attr.as_str())),
                Expr::Attribute(recv) if matches!(&*recv.value, Expr::Name(n) if n.id.as_str() == "self") => {
                    self.current_self_attrs
                        .get(recv.attr.as_str())
                        .and_then(|origin| {
                            self.resolve_method_on_class(&origin.class_name, method.attr.as_str())
                        })
                }
                _ => None,
            },
            _ => None,
        };
        marker.is_some_and(|m| m == OPEN_FRAME_MARKER)
    }

    // `df = repo.get(query.inference)`: a call known to return a frame, handed SQL by file,
    // gives the columns that SQL selects. Returns whether the assignment was handled.
    pub(super) fn assign_sql_reference_load(
        &mut self,
        assign: &ast::StmtAssign,
        (line, col): (usize, usize),
        call: &ast::ExprCall,
    ) -> bool {
        if !self.returns_open_frame(call) {
            return false;
        }
        let Some(columns) = self.sql_argument_columns(call, 0) else {
            return false;
        };
        self.dataframes_total += 1;
        self.register_load_columns(assign, line, col, columns);
        true
    }
}
