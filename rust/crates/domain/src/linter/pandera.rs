use super::*;

impl Linter {
    // Module-level pandera `DataFrameSchema` objects, registered as schemas under their
    // variable name. Through the index, a file importing the name resolves it too.
    pub(super) fn register_dataframe_schemas(&mut self, body: &[Stmt]) {
        for (name, columns, open) in ast_extract::module_dataframe_schemas(body) {
            let (line, _) = self.source_location(name.range().start());
            self.schemas.insert(name.id.to_string(), columns);
            self.set_open_columns(name.id.as_str(), Some(open));
            self.schema_locations
                .insert(name.id.to_string(), (self.file_display.clone(), line));
        }
    }

    // `out = Schema.validate(df)`: pandera hands back the frame it checked, so `out` has the
    // schema's columns, whether `Schema` is a `DataFrameModel` or a `DataFrameSchema` object.
    // When `df`'s columns are known, `out` keeps them: all of them, or with `strict="filter"`
    // the declared ones; with `strict=True` the undeclared ones are reported, as pandera rejects
    // them. Declared columns are kept too, which `add_missing_columns` may add.
    pub(super) fn bind_schema_validation(
        &mut self,
        errors: &mut Vec<LintError>,
        (assign, call): (&ast::StmtAssign, &ast::ExprCall),
        receiver: &ast::ExprName,
        method: &str,
        (line, col): (usize, usize),
    ) -> bool {
        let schema = receiver.id.as_str();
        if method != "validate"
            || !self.schemas.contains_key(schema)
            || self.variables.contains_key(schema)
        {
            return false;
        }
        let Some((frame, columns)) = self.validated_frame(call) else {
            self.bind_function_result(assign, schema, &format!("{schema}.validate"), line, col);
            return true;
        };
        let declared = |column: &String| self.declares(schema, column);
        let (kept, extra): (Vec<String>, Vec<String>) = columns.iter().cloned().partition(declared);
        let open = self.open_columns.get(schema);
        let filter = self.filter_schemas.contains(schema);
        if !filter
            && !open.is_some_and(|o| o.any)
            && !extra.is_empty()
            && self.exactly_loaded(&frame)
        {
            errors.push(LintError {
                line,
                col,
                code: CODE_EXTRA_COLUMN.to_string(),
                message: format!(
                    "'{frame}' has column(s) {{{}}} that strict schema `{schema}` does not declare, so `{schema}.validate` rejects it",
                    extra.join(", ")
                ),
                severity: "error".to_string(),
            });
        }
        let mut result = if filter { kept } else { columns };
        // `add_missing_columns` may add any declared column the frame lacks.
        let patterns = open.map(|o| o.patterns.clone()).unwrap_or_default();
        for name in self.schemas.get(schema).into_iter().flatten() {
            if !patterns.contains(name) && !result.contains(name) {
                result.push(name.clone());
            }
        }
        self.dataframes_total += 1;
        self.register_load_columns(assign, line, col, result);
        true
    }

    // The frame a `validate` call checks, when its columns are known for certain.
    fn validated_frame(&self, call: &ast::ExprCall) -> Option<(String, Vec<String>)> {
        let argument = call.arguments.args.first().or_else(|| {
            let keyword = call.arguments.keywords.iter();
            keyword
                .clone()
                .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "check_obj"))
                .map(|k| &k.value)
        })?;
        let name = argument.as_name_expr()?.id.as_str();
        let (schema, _) = self.variables.get(name)?;
        if !schema.starts_with("__inferred_") || self.schema_is_unresolved(schema) {
            return None;
        }
        Some((name.to_string(), self.schemas.get(schema)?.clone()))
    }

    // Whether `name` still holds what a load gave it, with exactly the columns inferred: only
    // then is a column it is said to have certainly there.
    fn exactly_loaded(&self, name: &str) -> bool {
        let Some((schema, line)) = self.variables.get(name) else {
            return false;
        };
        registration::inferred_schema_line(schema) == Some(*line) && self.exact_loads.contains(line)
    }

    // Whether `schema` names `column`, or one of its regexes matches it.
    fn declares(&self, schema: &str, column: &str) -> bool {
        let open = self.open_columns.get(schema);
        self.schemas
            .get(schema)
            .is_some_and(|named| named.iter().any(|c| c == column))
            || open.is_some_and(|o| o.matches(column))
            || open.is_some_and(|o| o.any_case)
                && self
                    .schemas
                    .get(schema)
                    .is_some_and(|named| named.iter().any(|c| c.eq_ignore_ascii_case(column)))
    }
}
