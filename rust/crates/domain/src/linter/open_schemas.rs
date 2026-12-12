use super::*;

impl Linter {
    // Records what `schema` allows beyond the columns it names.
    pub(super) fn set_open_columns(
        &mut self,
        schema: &str,
        open: Option<ast_extract::OpenColumns>,
    ) {
        if self.open_columns.remove(schema).is_some() {
            self.unresolved_schemas.remove(schema);
        }
        self.filter_schemas.remove(schema);
        if open.as_ref().is_some_and(|o| o.filter) {
            self.filter_schemas.insert(schema.to_string());
        }
        let Some(open) = open.filter(ast_extract::OpenColumns::is_open) else {
            return;
        };
        self.unresolved_schemas.insert(schema.to_string());
        self.open_columns.insert(schema.to_string(), open);
    }

    pub(super) fn register_open_columns(&mut self, class_def: &ast::StmtClassDef) {
        let bases: Vec<ast_extract::OpenColumns> = class_def
            .bases()
            .iter()
            .filter_map(|base| {
                let name = base.as_name_expr()?.id.as_str();
                match self.open_columns.get(name) {
                    Some(open) => Some(open.clone()),
                    None => self
                        .filter_schemas
                        .contains(name)
                        .then(|| ast_extract::OpenColumns {
                            filter: true,
                            ..Default::default()
                        }),
                }
            })
            .collect();
        let open = ast_extract::class_open_columns(class_def, &bases);
        self.set_open_columns(class_def.name.as_str(), Some(open));
    }

    // The columns a frame of `schema` certainly has, when others may be there too.
    pub(super) fn known_open_columns(&self, schema: &str) -> Option<&Vec<String>> {
        self.partial_columns.get(schema).or_else(|| {
            self.open_columns
                .get(schema)
                .and_then(|_| self.schemas.get(schema))
        })
    }

    // Whether `schema`'s frame, or the one it descends from, is open because its schema says
    // so: undeclared columns are expected there, not a gap in what the checker knows.
    pub(super) fn is_open_by_declaration(&self, schema: &str) -> bool {
        self.open_columns
            .contains_key(&self.unresolved_root_of(schema))
    }

    pub(super) fn is_open_frame(&self, frame: &Expr) -> bool {
        frame
            .as_name_expr()
            .and_then(|name| self.variables.get(name.id.as_str()))
            .is_some_and(|(schema, _)| self.is_open_by_declaration(schema))
    }

    // `derived` is as open as the frames it comes from when their own schemas leave them open.
    pub(super) fn inherit_openness(&mut self, derived: &str, sources: &[String]) {
        let mut open = sources.iter().filter(|s| self.schema_is_unresolved(s));
        if let Some(first) = open.next() {
            if self.is_open_by_declaration(first) && open.all(|s| self.is_open_by_declaration(s)) {
                let root = self.unresolved_root_of(first);
                self.unresolved_root.insert(derived.to_string(), root);
            }
        }
    }

    // Whether `schema` names every column but those its regexes match, and `column` is neither.
    pub(super) fn rules_out_column(&self, schema: &str, column: &str) -> bool {
        self.open_columns.get(schema).is_some_and(|open| {
            !open.any
                && !self.is_known_on_open_leg(schema, column)
                && !(open.any_case && self.has_column_in_any_case(schema, column))
                && !open.matches(column)
        })
    }

    // Whether `schema` lists every column its frame has, if not always in the right case.
    pub(super) fn names_every_column(&self, schema: &str) -> bool {
        self.open_columns
            .get(schema)
            .is_none_or(|open| !open.any && open.patterns.is_empty())
    }

    fn has_column_in_any_case(&self, schema: &str, column: &str) -> bool {
        self.schemas
            .get(schema)
            .is_some_and(|known| known.iter().any(|c| c.eq_ignore_ascii_case(column)))
    }

    // Whether `schema` can rule a column out. An operation the checker does not model ends
    // that, as it does for a schema that names every column.
    pub(super) fn can_rule_out_columns(&self, schema: &str) -> bool {
        self.open_columns.get(schema).is_some_and(|open| !open.any)
    }

    // Whether reading `column` off a frame of `schema` is an error.
    pub(super) fn lacks_column(&self, schema: &str, column: &str) -> bool {
        if self.schema_is_unresolved(schema) {
            return self.rules_out_column(schema, column);
        }
        self.schemas
            .get(schema)
            .is_some_and(|known| !known.is_empty() && !known.iter().any(|c| c == column))
    }

    // Notes that a column was read off `schema`'s frame, so `likely-column-typo` can compare it
    // with the columns the schema declares, which may be in another file.
    pub(super) fn note_open_schema_read(&self, schema: &str) {
        let root = self.unresolved_root_of(schema);
        if self.open_columns.contains_key(&root) {
            self.read_open_schemas.borrow_mut().insert(root);
        }
    }

    // Whether a regex of an open schema this file reads matches `column`.
    pub(super) fn matches_read_schema(&self, column: &str) -> bool {
        self.read_open_schemas.borrow().iter().any(|schema| {
            self.open_columns.get(schema).is_some_and(|open| {
                open.matches(column) || open.any_case && self.has_column_in_any_case(schema, column)
            })
        })
    }

    // The columns declared by the open schemas this file reads.
    pub(super) fn read_open_schema_columns(&self) -> Vec<String> {
        self.read_open_schemas
            .borrow()
            .iter()
            .filter_map(|schema| {
                let open = self.open_columns.get(schema)?;
                let columns = self.schemas.get(schema)?;
                Some(columns.iter().filter(|c| !open.patterns.contains(c)))
            })
            .flatten()
            .cloned()
            .collect()
    }

    pub(super) fn report_ruled_out(
        &self,
        schema: &str,
        defined_line: usize,
        column: &str,
        at: ruff_text_size::TextSize,
        errors: &mut Vec<LintError>,
    ) {
        let columns = self.schemas.get(schema).cloned().unwrap_or_default();
        let display = self.schema_display(schema, defined_line);
        self.report_unknown_column(column, &columns, &display, at, errors);
    }

    // `check_names_against` for a frame whose schema is open only to names its regexes match.
    pub(super) fn check_names_against_patterns(
        &self,
        frame: &Expr,
        names: &[String],
        at: ruff_text_size::TextSize,
        errors: &mut Vec<LintError>,
    ) {
        let Some((schema, line)) = frame
            .as_name_expr()
            .and_then(|name| self.variables.get(name.id.as_str()))
        else {
            return;
        };
        self.note_open_schema_read(schema);
        for name in names.iter().filter(|n| self.rules_out_column(schema, n)) {
            self.report_ruled_out(schema, *line, name, at, errors);
        }
    }
}
