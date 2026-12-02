use super::*;

// Where a frame meets an annotation: an argument to a parameter, or a `return` of a function.
pub(super) struct FrameFit<'a> {
    pub(super) label: &'a str,
    pub(super) target: String,
    pub(super) at: (usize, usize),
}

impl Linter {
    // A frame matched exactly against a schema in pyrefly's own form: no column it does not
    // declare, and, when the frame's column order is certain, the declared order.
    pub(super) fn check_exact_fit(
        &self,
        frame: &Expr,
        available: &[String],
        order: &[String],
        fit: &FrameFit,
        errors: &mut Vec<LintError>,
    ) {
        let extra: Vec<&str> = available
            .iter()
            .filter(|c| !order.contains(c))
            .map(String::as_str)
            .collect();
        let (code, message) = if !extra.is_empty() {
            (
                CODE_EXTRA_COLUMN,
                format!(
                    "'{}' {} has column(s) {{{}}} its schema does not declare; the schema is matched exactly, so add them to it or annotate `Annotated[..., Schema, ...]` to allow more — declared: {{{}}}",
                    fit.label,
                    fit.target,
                    extra.join(", "),
                    order.join(", ")
                ),
            )
        } else if available.len() == order.len()
            && available != order
            && self.frame_order_is_known(frame)
        {
            (
                CODE_COLUMN_ORDER_MISMATCH,
                format!(
                    "'{}' {} has its columns in the order {{{}}}, but its schema is matched exactly and declares {{{}}}; reorder them with `.select(...)`",
                    fit.label,
                    fit.target,
                    available.join(", "),
                    order.join(", ")
                ),
            )
        } else {
            return;
        };
        errors.push(LintError {
            line: fit.at.0,
            col: fit.at.1,
            code: code.to_string(),
            message,
            severity: "error".to_string(),
        });
    }

    // A frame built from a literal or a `schema=` mapping, bound to a schema in declared order, or
    // selected, renamed, dropped or filtered from one of those.
    pub(super) fn frame_order_is_known(&self, frame: &Expr) -> bool {
        match frame {
            Expr::Name(name) => self
                .variables
                .get(name.id.as_str())
                .is_some_and(|(schema, _)| {
                    self.ordered_schemas.contains(schema) || self.exact_schemas.contains(schema)
                }),
            Expr::Call(call) => {
                if is_literal_frame_constructor(call)
                    || self.schema_mapping_orders(call)
                    || self.column_list_orders(call)
                {
                    return true;
                }
                if let Some(frames) = horizontal_frames(call) {
                    return frames.iter().all(|f| self.frame_order_is_known(f));
                }
                let Expr::Attribute(attr) = &*call.func else {
                    return false;
                };
                match attr.attr.as_str() {
                    "select" => Self::selected_columns(call).is_some(),
                    // New columns go last; a replaced one keeps its place.
                    "with_columns" => {
                        ast_extract::with_columns_output_names(call).is_some()
                            && self.frame_order_is_known(&attr.value)
                    }
                    "assign" => {
                        ast_extract::assign_output_names(call).is_some()
                            && self.frame_order_is_known(&attr.value)
                    }
                    // The keys come first, then each aggregation.
                    "agg" => self.agg_order_is_known(call),
                    "hstack" => call.arguments.args.first().is_some_and(|other| {
                        self.frame_order_is_known(&attr.value) && self.frame_order_is_known(other)
                    }),
                    "rename" | "drop" | "cast" | "filter" | "sort" | "head" | "tail" | "lazy"
                    | "collect" | "unique" | "drop_nulls" | "slice" | "limit" | "clone" => {
                        self.frame_order_is_known(&attr.value)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    // `frame.group_by(keys).agg(..)` with every key and output named.
    fn agg_order_is_known(&self, call: &ast::ExprCall) -> bool {
        let Expr::Attribute(attr) = &*call.func else {
            return false;
        };
        let Expr::Call(group) = &*attr.value else {
            return false;
        };
        matches!(&*group.func, Expr::Attribute(g) if g.attr.as_str() == "group_by")
            && ast_extract::group_by_keys(group).is_some()
            && ast_extract::with_columns_output_names(call).is_some()
    }

    // `pl.read_csv(.., columns=[..])`: polars returns them in the order given (pandas `usecols`
    // keeps the file's order).
    fn column_list_orders(&self, call: &ast::ExprCall) -> bool {
        if adds_row_index(call) {
            return false;
        }
        let Expr::Attribute(attr) = &*call.func else {
            return false;
        };
        let polars_module =
            matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pl" | "polars"));
        let Some(Expr::List(list)) = keyword(call, "columns").map(|k| &k.value) else {
            return false;
        };
        let Some(given) = ast_extract::extract_string_list(&Expr::List(list.clone())) else {
            return false;
        };
        polars_module
            && LOAD_FUNCTIONS.contains(&attr.attr.as_str())
            && self
                .expr_frame_columns(&Expr::Call(call.clone()))
                .is_some_and(|(columns, _)| columns == given)
    }

    // `pl.read_csv(.., schema={..})` / `pl.DataFrame(.., schema={..})`: polars orders the columns
    // as the mapping does, which is certain when the tracked columns are those keys in order.
    fn schema_mapping_orders(&self, call: &ast::ExprCall) -> bool {
        if adds_row_index(call) {
            return false;
        }
        let Some(Expr::Dict(dict)) = keyword(call, "schema").map(|k| &k.value) else {
            return false;
        };
        let Some(keys) = ast_extract::extract_dict_literal_keys(dict) else {
            return false;
        };
        self.expr_frame_columns(&Expr::Call(call.clone()))
            .is_some_and(|(columns, _)| columns == keys)
    }

    // `return frame` in a function annotated `-> Annotated[<frame>, S]`.
    pub(super) fn check_return_against_annotation(
        &self,
        value: &Expr,
        line_col: (usize, usize),
        errors: &mut Vec<LintError>,
    ) {
        let Some((frame, function)) = &self.current_return else {
            return;
        };
        let target = format!("returned from {function}");
        self.check_frame_against_annotation(value, frame, &target, line_col, errors);
    }

    // `x: Annotated[<frame>, S] = frame`: checked before `x` takes the annotation's columns.
    pub(super) fn check_annotated_assignment(
        &self,
        ann: &ast::StmtAnnAssign,
        errors: &mut Vec<LintError>,
    ) {
        let (Some(value), Expr::Name(target)) = (ann.value.as_deref(), &*ann.target) else {
            return;
        };
        // `frame: Annotated[pl.DataFrame, S] = pl.DataFrame()`: an empty placeholder.
        if matches!(value, Expr::Call(c) if c.arguments.is_empty() && is_frame_constructor(&c.func))
        {
            return;
        }
        let Some(frame) = self.annotated_frame(&ann.annotation) else {
            return;
        };
        let at = self.source_location(ann.range().start());
        let target = format!("assigned to '{}'", target.id);
        self.check_frame_against_annotation(value, &frame, &target, at, errors);
    }

    // The frame must have every column the annotation's schema declares, fit it exactly when the
    // schema is matched exactly, and agree on the dtypes both sides know.
    fn check_frame_against_annotation(
        &self,
        value: &Expr,
        frame: &AnnotatedFrame,
        target: &str,
        line_col: (usize, usize),
        errors: &mut Vec<LintError>,
    ) {
        let Some(declared) = self.required_columns(&frame.schema) else {
            return;
        };
        if self.schema_is_unresolved(&frame.schema) {
            return;
        }
        let declared = &declared;
        let label = match value {
            Expr::Name(name) => name.id.to_string(),
            _ => "the frame".to_string(),
        };
        let fit = FrameFit {
            label: &label,
            target: target.to_string(),
            at: line_col,
        };
        let dtypes = self.declared_requirement(&frame.schema);
        let Some((available, _)) = self.expr_frame_columns(value) else {
            self.check_absent_from_open_frame(value, declared, &fit, &frame.schema, errors);
            self.check_dtype_fit(value, &dtypes, &fit, errors);
            return;
        };
        let missing: Vec<&str> = declared
            .iter()
            .filter(|c| !available.contains(c))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            errors.push(LintError {
                line: line_col.0,
                col: line_col.1,
                code: CODE_MISSING_COLUMN.to_string(),
                message: format!(
                    "'{label}' {target} is missing column(s) {{{}}} its annotation `{}` requires — available: {{{}}}, required: {{{}}}",
                    missing.join(", "),
                    frame.schema,
                    available.join(", "),
                    declared.join(", ")
                ),
                severity: "error".to_string(),
            });
            return;
        }
        if let Some(order) = self.exact_columns(frame) {
            self.check_exact_fit(value, &available, order, &fit, errors);
        }
        self.check_dtype_fit(value, &dtypes, &fit, errors);
    }

    // A frame known only by name that certainly lacks a declared column: one it dropped.
    fn check_absent_from_open_frame(
        &self,
        value: &Expr,
        declared: &[String],
        fit: &FrameFit,
        schema: &str,
        errors: &mut Vec<LintError>,
    ) {
        let Some(open) = self.open_after(value, fit.at.0) else {
            return;
        };
        let absent: Vec<&str> = declared
            .iter()
            .filter(|c| open.absent.contains_key(*c))
            .map(String::as_str)
            .collect();
        if absent.is_empty() {
            return;
        }
        errors.push(LintError {
            line: fit.at.0,
            col: fit.at.1,
            code: CODE_MISSING_COLUMN.to_string(),
            message: format!(
                "'{}' {} is missing column(s) {{{}}} its annotation `{schema}` requires: they were dropped (the frame's other columns are unknown)",
                fit.label,
                fit.target,
                absent.join(", ")
            ),
            severity: "error".to_string(),
        });
    }
}

// `pl.concat([..], how="horizontal")`.
fn horizontal_frames(call: &ast::ExprCall) -> Option<Vec<&Expr>> {
    let Expr::Attribute(attr) = &*call.func else {
        return None;
    };
    let how = keyword(call, "how").and_then(|k| ast_extract::extract_string_literal(&k.value));
    if attr.attr.as_str() != "concat" || how != Some("horizontal") {
        return None;
    }
    match call.arguments.args.first()? {
        Expr::List(list) => Some(list.elts.iter().collect()),
        _ => None,
    }
}

// `row_index_name=` / `row_count_name=`: a load that adds a column of its own.
fn adds_row_index(call: &ast::ExprCall) -> bool {
    ["row_index_name", "row_count_name"]
        .iter()
        .any(|name| keyword(call, name).is_some())
}

fn is_literal_frame_constructor(call: &ast::ExprCall) -> bool {
    let constructor = |name: &str| matches!(name, "DataFrame" | "LazyFrame" | "from_dict");
    let is_constructor = match &*call.func {
        Expr::Attribute(attr) => constructor(attr.attr.as_str()),
        Expr::Name(name) => constructor(name.id.as_str()),
        _ => false,
    };
    is_constructor
        && call.arguments.keywords.is_empty()
        && match call.arguments.args.as_slice() {
            [Expr::Dict(dict)] => ast_extract::extract_dict_literal_keys(dict).is_some(),
            [Expr::List(list)] => ast_extract::extract_records_list_columns(list).is_some(),
            _ => false,
        }
}

fn is_frame_constructor(func: &Expr) -> bool {
    match func {
        Expr::Attribute(attr) => matches!(attr.attr.as_str(), "DataFrame" | "LazyFrame"),
        Expr::Name(name) => matches!(name.id.as_str(), "DataFrame" | "LazyFrame"),
        _ => false,
    }
}
