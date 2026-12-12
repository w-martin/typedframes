use super::*;

// Accessors a library registers on pandas DataFrames.
const REGISTERED_ACCESSORS: &[&str] = &["pandera"];

impl Linter {
    pub(super) fn check_schema_attribute(
        &self,
        errors: &mut Vec<LintError>,
        attr: &ruff_python_ast::ExprAttribute,
        schema_name: &String,
        defined_line: &usize,
    ) {
        let attr_name = attr.attr.as_str();
        // `df._mgr`: a private attribute, never a column read.
        if attr_name.starts_with('_') {
            return;
        }
        let defined = crate::constants::frame_attribute_libraries(attr_name);
        if crate::polars_names::is_polars_expr(&attr.value, &self.polars_names) {
            if !defined.is_some_and(|(_, polars)| polars) {
                self.check_polars_attribute(errors, attr, schema_name, defined.is_some());
            }
            return;
        }
        let known = match defined {
            Some((pandas, _)) if self.pandas_only_file => pandas,
            Some(_) => true,
            None => false,
        };
        let polars_only = self.pandas_only_file && defined == Some((false, true));
        if !known
            && (polars_only || !RESERVED_METHODS.contains(&attr_name))
            && !self.may_be_registered(attr_name)
        {
            self.check_attribute_column(errors, attr, schema_name, defined_line, attr_name);
        }
    }

    // `df.pandera`: an accessor pandera registers on pandas frames once anything in the process
    // imports it, which another module or a dependency may have done.
    fn may_be_registered(&self, attr_name: &str) -> bool {
        REGISTERED_ACCESSORS.contains(&attr_name)
    }

    // A polars frame has no attribute for a column, nor pandas' own (`df.at`): polars raises
    // AttributeError. A file that registers a namespace (`register_dataframe_namespace`) may
    // add attributes the checker cannot see.
    fn check_polars_attribute(
        &self,
        errors: &mut Vec<LintError>,
        attr: &ruff_python_ast::ExprAttribute,
        schema_name: &str,
        pandas_attribute: bool,
    ) {
        if self.source.contains("_namespace(") {
            return;
        }
        let name = attr.attr.as_str();
        let frame = match &*attr.value {
            Expr::Name(frame) => frame.id.as_str(),
            _ => "df",
        };
        let message = if pandas_attribute {
            format!("'{name}' is a pandas DataFrame attribute; a polars frame has none, and polars raises AttributeError")
        } else if self.schema_has_column(schema_name, name) {
            format!("A polars frame has no attribute for its column '{name}': read it as `{frame}[\"{name}\"]` (polars raises AttributeError)")
        } else {
            format!(
                "A polars frame has no attribute or column '{name}'; polars raises AttributeError"
            )
        };
        let (line, col) = self.source_location(attr.range().start());
        errors.push(LintError {
            line,
            col,
            code: CODE_MISSING_ATTRIBUTE.to_string(),
            message,
            severity: "error".to_string(),
        });
    }

    fn check_attribute_column(
        &self,
        errors: &mut Vec<LintError>,
        attr: &ruff_python_ast::ExprAttribute,
        schema_name: &String,
        defined_line: &usize,
        attr_name: &str,
    ) {
        if self.schema_is_unresolved(schema_name) {
            let (line, col) = self.source_location(attr.range().start());
            if !self.is_known_on_open_leg(schema_name, attr_name)
                && self.first_unverifiable_report(schema_name)
            {
                errors.push(LintError {
                    line,
                    col,
                    code: CODE_UNVERIFIABLE_COLUMN.to_string(),
                    message: self.unverifiable_message(attr_name, schema_name),
                    severity: "warning".to_string(),
                });
            }
        } else if let Some(columns) = self.schemas.get(schema_name) {
            if !self.schema_has_column(schema_name, attr_name) {
                let (line, col) = self.source_location(attr.range().start());
                let schema_display = self.schema_display(schema_name, *defined_line);
                let mut message = format!(
                    "Column '{}' does not exist in {}",
                    attr_name, schema_display
                );
                if let Some(suggestion) = find_best_match(attr_name, columns) {
                    message.push_str(&format!(" (did you mean '{}'?)", suggestion));
                }
                errors.push(LintError {
                    line,
                    col,
                    code: CODE_UNKNOWN_COLUMN.to_string(),
                    message,
                    severity: "error".to_string(),
                });
            }
        }
    }
}

impl Linter {
    // `df["v"].str.lower()` on a column whose dtype has no such accessor, in pandas or polars, as
    // measured: `.str` needs strings (or pandas' bytes), `.dt` dates, times or durations.
    pub(super) fn check_accessor_dtype(
        &self,
        attr: &ruff_python_ast::ExprAttribute,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Attribute(accessor) = &*attr.value else {
            return;
        };
        let Expr::Subscript(column) = &*accessor.value else {
            return;
        };
        let Some(name) = ast_extract::extract_string_literal(&column.slice) else {
            return;
        };
        let Some(dtype) = self
            .frame_dtypes_of(&column.value)
            .and_then(|table| table.get(name).copied())
        else {
            return;
        };
        use ast_extract::Dtype as D;
        let numeric_or_bool = dtype.is_integer() || dtype.is_float() || dtype == D::Boolean;
        let rejects = match accessor.attr.as_str() {
            "str" => {
                numeric_or_bool || matches!(dtype, D::Date | D::Datetime | D::Duration | D::Time)
            }
            "dt" => numeric_or_bool || matches!(dtype, D::String | D::Binary),
            _ => false,
        };
        if !rejects {
            return;
        }
        let (line, col) = self.source_location(accessor.range().start());
        errors.push(LintError {
            line,
            col,
            code: CODE_COLUMN_TYPE_MISMATCH.to_string(),
            message: format!(
                "Column '{name}' is {}, which has no `.{}` methods; pandas and polars raise",
                dtype.name(),
                accessor.attr
            ),
            severity: "error".to_string(),
        });
    }
}
