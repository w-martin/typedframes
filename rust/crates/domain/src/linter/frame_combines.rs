use super::*;
use ast_extract::Dtype;
use ruff_text_size::TextSize;

impl Linter {
    // polars calls that combine frames, or rename into one, and fail on what both sides are
    // known to hold: mismatched join keys, a vertical stack of frames that differ, a horizontal
    // one or a rename that repeats a name.
    pub(super) fn check_frame_combinations(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        if let Some(frames) = self.polars_concat_frames(call, "vertical") {
            self.check_vertical_stack(&frames, "pl.concat", errors);
            return;
        }
        if let Some(frames) = self.polars_concat_frames(call, "horizontal") {
            self.check_horizontal_stack(&frames, call.range().start(), errors);
            return;
        }
        if self.is_polars_dataframe_call(call) {
            self.check_schema_list_duplicates(call, errors);
            return;
        }
        let Expr::Attribute(attr) = &*call.func else {
            return;
        };
        let receiver = &*attr.value;
        if !self.is_polars_frame(receiver) {
            return;
        }
        let other = call.arguments.args.first();
        match (attr.attr.as_str(), other) {
            ("vstack" | "extend", Some(other)) => {
                self.check_vertical_stack(&[receiver, other], attr.attr.as_str(), errors);
            }
            ("hstack", Some(other)) => {
                self.check_horizontal_stack(&[receiver, other], call.range().start(), errors);
            }
            ("join", Some(other)) => self.check_join_key_dtypes(receiver, other, call, errors),
            ("rename", _) => self.check_rename_duplicates(receiver, call, errors),
            _ => {}
        }
    }

    // `pl.concat([..])` with `how=` the given strategy (vertical is the default).
    fn polars_concat_frames<'a>(
        &self,
        call: &'a ast::ExprCall,
        how: &str,
    ) -> Option<Vec<&'a Expr>> {
        let is_polars = match &*call.func {
            Expr::Attribute(attr) => {
                attr.attr.as_str() == "concat"
                    && matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pl" | "polars"))
            }
            Expr::Name(name) => name.id.as_str() == "concat" && self.polars_only_file,
            _ => false,
        };
        if !is_polars {
            return None;
        }
        let given = match keyword(call, "how").map(|k| &k.value) {
            None => "vertical",
            Some(value) => ast_extract::extract_string_literal(value)?,
        };
        if given != how {
            return None;
        }
        match call.arguments.args.first()? {
            Expr::List(list) => Some(list.elts.iter().collect()),
            Expr::Tuple(tuple) => Some(tuple.elts.iter().collect()),
            _ => None,
        }
    }

    // Every frame stacked under the first must have its columns, in its order, with its dtypes.
    fn check_vertical_stack(&self, frames: &[&Expr], via: &str, errors: &mut Vec<LintError>) {
        let Some((first, rest)) = frames.split_first() else {
            return;
        };
        let Some((first_cols, _)) = self.expr_frame_columns(first) else {
            return;
        };
        let first_dtypes = self.frame_dtypes_of(first);
        for frame in rest {
            let Some((cols, _)) = self.expr_frame_columns(frame) else {
                continue;
            };
            let missing: Vec<&str> = first_cols
                .iter()
                .filter(|c| !cols.contains(c))
                .map(String::as_str)
                .collect();
            let extra: Vec<&str> = cols
                .iter()
                .filter(|c| !first_cols.contains(c))
                .map(String::as_str)
                .collect();
            let at = frame.range().start();
            let (code, message) = if !missing.is_empty() {
                (
                    CODE_MISSING_COLUMN,
                    format!("This frame stacked by `{via}` lacks column(s) {{{}}} of the first frame; polars raises ShapeError", missing.join(", ")),
                )
            } else if !extra.is_empty() {
                (
                    CODE_EXTRA_COLUMN,
                    format!("This frame stacked by `{via}` has column(s) {{{}}} the first frame lacks; polars raises ShapeError", extra.join(", ")),
                )
            } else if cols != first_cols
                && self.frame_order_is_known(first)
                && self.frame_order_is_known(frame)
            {
                (
                    CODE_COLUMN_ORDER_MISMATCH,
                    format!(
                        "This frame stacked by `{via}` has its columns in the order {{{}}}, but the first frame's are {{{}}}; polars raises ShapeError",
                        cols.join(", "),
                        first_cols.join(", ")
                    ),
                )
            } else {
                self.check_stacked_dtypes(first_dtypes.as_ref(), frame, via, errors);
                continue;
            };
            self.push_combination_error(at, code, message, errors);
        }
    }

    fn check_stacked_dtypes(
        &self,
        first: Option<&ast_extract::DtypeTable>,
        frame: &Expr,
        via: &str,
        errors: &mut Vec<LintError>,
    ) {
        let (Some(first), Some(other)) = (first, self.frame_dtypes_of(frame)) else {
            return;
        };
        let mut columns: Vec<&String> = other.keys().collect();
        columns.sort();
        for column in columns {
            let (Some(want), Some(got)) = (first.get(column), other.get(column)) else {
                continue;
            };
            // polars widens a `Null` column to the first frame's dtype; only the reverse raises.
            if want != got && *got != Dtype::Null {
                self.push_combination_error(
                    frame.range().start(),
                    CODE_COLUMN_TYPE_MISMATCH,
                    format!(
                        "Column '{column}' of this frame stacked by `{via}` is {}, but the first frame's is {}; polars raises SchemaError (cast one, or use `how=\"vertical_relaxed\"`)",
                        got.name(),
                        want.name()
                    ),
                    errors,
                );
            }
        }
    }

    fn check_horizontal_stack(&self, frames: &[&Expr], at: TextSize, errors: &mut Vec<LintError>) {
        let mut seen: Vec<String> = Vec::new();
        for frame in frames {
            let Some((cols, _)) = self.expr_frame_columns(frame) else {
                return;
            };
            for column in cols {
                if seen.contains(&column) {
                    self.push_combination_error(
                        at,
                        CODE_DUPLICATE_COLUMN,
                        format!("Column '{column}' is in more than one of the frames stacked side by side; polars raises DuplicateError"),
                        errors,
                    );
                    return;
                }
                seen.push(column);
            }
        }
    }

    // `left.join(right, on=..)` keys of different kinds: polars joins integers of any width, and
    // floats of either, but raises on any other pair that differs.
    fn check_join_key_dtypes(
        &self,
        left: &Expr,
        right: &Expr,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let key = |name: &str| {
            keyword(call, name).and_then(|k| ast_extract::literal_key_columns(&k.value))
        };
        let (left_keys, right_keys) = match (key("on"), key("left_on"), key("right_on")) {
            (Some(on), None, None) => (on.clone(), on),
            (None, Some(l), Some(r)) if l.len() == r.len() => (l, r),
            _ => return,
        };
        let (Some(left_dtypes), Some(right_dtypes)) =
            (self.frame_dtypes_of(left), self.frame_dtypes_of(right))
        else {
            return;
        };
        for (l, r) in left_keys.iter().zip(&right_keys) {
            let (Some(a), Some(b)) = (left_dtypes.get(l), right_dtypes.get(r)) else {
                continue;
            };
            let (Some(fa), Some(fb)) = (join_family(*a), join_family(*b)) else {
                continue;
            };
            if fa != fb {
                self.push_combination_error(
                    call.range().start(),
                    CODE_COLUMN_TYPE_MISMATCH,
                    format!(
                        "Join key '{l}' is {} on the left but '{r}' is {} on the right; polars raises SchemaError",
                        a.name(),
                        b.name()
                    ),
                    errors,
                );
            }
        }
    }

    // `rename({"a": "b"})` onto a name the frame keeps, or two names onto one.
    fn check_rename_duplicates(
        &self,
        frame: &Expr,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let Some(mapping) = ast_extract::extract_rename_mapping(call) else {
            return;
        };
        let Some((cols, _)) = self.expr_frame_columns(frame) else {
            return;
        };
        let mut seen: Vec<&String> = Vec::new();
        for column in &cols {
            let renamed = mapping.get(column).unwrap_or(column);
            if seen.contains(&renamed) {
                self.push_combination_error(
                    call.range().start(),
                    CODE_DUPLICATE_COLUMN,
                    format!("This `rename` leaves two columns named '{renamed}'; polars raises DuplicateError"),
                    errors,
                );
                return;
            }
            seen.push(renamed);
        }
    }

    // `pl.DataFrame(data, schema=["a", "a"])`.
    fn check_schema_list_duplicates(&self, call: &ast::ExprCall, errors: &mut Vec<LintError>) {
        let Some(Expr::List(list)) = keyword(call, "schema").map(|k| &k.value) else {
            return;
        };
        let mut seen: Vec<&str> = Vec::new();
        for element in &list.elts {
            let name = match element {
                Expr::Tuple(t) => t
                    .elts
                    .first()
                    .and_then(|e| ast_extract::extract_string_literal(e)),
                other => ast_extract::extract_string_literal(other),
            };
            let Some(name) = name else {
                return;
            };
            if seen.contains(&name) {
                self.push_combination_error(
                    element.range().start(),
                    CODE_DUPLICATE_COLUMN,
                    format!("Column '{name}' is named twice in this `schema=`; polars raises DuplicateError"),
                    errors,
                );
                return;
            }
            seen.push(name);
        }
    }

    fn push_combination_error(
        &self,
        at: TextSize,
        code: &str,
        message: String,
        errors: &mut Vec<LintError>,
    ) {
        let (line, col) = self.source_location(at);
        errors.push(LintError {
            line,
            col,
            code: code.to_string(),
            message,
            severity: "error".to_string(),
        });
    }
}

// Join-key kinds polars matches, as measured; a dtype outside them is not claimed.
#[derive(PartialEq, Eq)]
enum JoinFamily {
    Integer,
    Float,
    String,
    Boolean,
    Date,
    Datetime,
    Duration,
    Time,
}

fn join_family(dtype: Dtype) -> Option<JoinFamily> {
    Some(match dtype {
        d if d.is_integer() => JoinFamily::Integer,
        d if d.is_float() => JoinFamily::Float,
        Dtype::String => JoinFamily::String,
        Dtype::Boolean => JoinFamily::Boolean,
        Dtype::Date => JoinFamily::Date,
        // Units and time zones are not tracked: two datetimes (or durations) are not claimed.
        Dtype::Datetime => JoinFamily::Datetime,
        Dtype::Duration => JoinFamily::Duration,
        Dtype::Time => JoinFamily::Time,
        _ => return None,
    })
}
