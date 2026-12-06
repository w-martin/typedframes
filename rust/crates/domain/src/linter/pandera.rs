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
    pub(super) fn bind_schema_validation(
        &mut self,
        assign: &ast::StmtAssign,
        receiver: &ast::ExprName,
        method: &str,
        line: usize,
        col: usize,
    ) -> bool {
        let schema = receiver.id.as_str();
        if method != "validate"
            || !self.schemas.contains_key(schema)
            || self.variables.contains_key(schema)
        {
            return false;
        }
        self.bind_function_result(assign, schema, &format!("{schema}.validate"), line, col);
        true
    }
}
