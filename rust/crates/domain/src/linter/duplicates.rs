use super::*;
use ruff_text_size::TextSize;

impl Linter {
    // Two outputs of one polars `select`/`with_columns`/`group_by(..).agg` with the same name,
    // or a `join` whose suffixed right-hand name the left already has: polars raises on each.
    // Only when every output name is known.
    pub(super) fn check_duplicate_outputs(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Attribute(attr) = &*call.func else {
            return;
        };
        let method = attr.attr.as_str();
        let outputs = match method {
            "select" | "with_columns" if self.is_polars_frame(&attr.value) => call_outputs(call),
            "agg" => self.agg_outputs(&attr.value, call),
            "join" if self.is_polars_frame(&attr.value) => {
                self.check_join_duplicate(&attr.value, call, errors);
                return;
            }
            _ => return,
        };
        let Some(outputs) = outputs else {
            return;
        };
        let mut seen: Vec<&str> = Vec::new();
        let mut reported: Vec<&str> = Vec::new();
        for (name, at) in &outputs {
            if !seen.contains(&name.as_str()) {
                seen.push(name);
                continue;
            }
            if reported.contains(&name.as_str()) {
                continue;
            }
            reported.push(name);
            let error = if method == "with_columns" {
                "ComputeError"
            } else {
                "DuplicateError"
            };
            self.push_duplicate(
                *at,
                format!(
                    "Column '{name}' is output twice by this `{method}`; polars raises {error}"
                ),
                errors,
            );
        }
    }

    // The `group_by` keys followed by the aggregations, on a polars frame.
    fn agg_outputs(&self, group: &Expr, call: &ast::ExprCall) -> Option<Vec<(String, TextSize)>> {
        let Expr::Call(group_call) = group else {
            return None;
        };
        let Expr::Attribute(group_attr) = &*group_call.func else {
            return None;
        };
        if group_attr.attr.as_str() != "group_by" || !self.is_polars_frame(&group_attr.value) {
            return None;
        }
        // A key may be an expression: `group_by(pl.col("a") // 10)` outputs `a`.
        let keys = group_call
            .arguments
            .args
            .iter()
            .map(|arg| {
                ast_extract::extract_string_literal(arg)
                    .map(str::to_string)
                    .or_else(|| ast_extract::pl_expr_output_name(arg))
            })
            .collect::<Option<Vec<_>>>()
            .filter(|keys| !keys.is_empty() && group_call.arguments.keywords.is_empty())
            .or_else(|| ast_extract::group_by_keys(group_call))?;
        let mut outputs: Vec<(String, TextSize)> = keys
            .into_iter()
            .map(|k| (k, group_call.range().start()))
            .collect();
        outputs.extend(call_outputs(call)?);
        Some(outputs)
    }

    fn check_join_duplicate(&self, left: &Expr, call: &ast::ExprCall, errors: &mut Vec<LintError>) {
        let Some(right) = call
            .arguments
            .args
            .first()
            .or_else(|| keyword(call, "other").map(|k| &k.value))
        else {
            return;
        };
        let (Some((left_cols, _)), Some((right_cols, _))) = (
            self.expr_frame_columns(left),
            self.expr_frame_columns(right),
        ) else {
            return;
        };
        if let Some(JoinOutcome::Duplicate(clash)) =
            Self::polars_join_outcome(&left_cols, &right_cols, call)
        {
            self.push_duplicate(
                call.range().start(),
                format!(
                    "This `join` names the right-hand column '{}' '{}', which the result already has; polars raises DuplicateError (pass another `suffix=`, or rename one side)",
                    clash.right, clash.output
                ),
                errors,
            );
        }
    }

    // A frame polars built: a name or chain from a polars call or a polars-annotated parameter,
    // or, in a file that imports only polars, one rooted at a frame the checker tracks.
    pub(super) fn is_polars_frame(&self, expr: &Expr) -> bool {
        crate::polars_names::is_polars_expr(expr, &self.polars_names)
            || (self.polars_only_file
                && self.tracked_root(expr)
                && !self.made_in_another_module(expr))
    }

    // A frame an imported function returned: its library is its own module's, not this file's.
    pub(super) fn made_in_another_module(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Name(name) => self
                .variables
                .get(name.id.as_str())
                .is_some_and(|(schema, _)| self.schema_origins.contains_key(schema)),
            Expr::Call(call) => match &*call.func {
                Expr::Attribute(attr) => self.made_in_another_module(&attr.value),
                Expr::Name(function) => {
                    !self.file_function_names.contains(function.id.as_str())
                        && self.functions.contains_key(function.id.as_str())
                }
                _ => false,
            },
            Expr::Subscript(sub) => self.made_in_another_module(&sub.value),
            _ => false,
        }
    }

    fn tracked_root(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Name(name) => {
                self.variables.contains_key(name.id.as_str())
                    || self.open_frames.contains_key(name.id.as_str())
            }
            Expr::Call(call) => match &*call.func {
                Expr::Attribute(attr) => self.tracked_root(&attr.value),
                _ => false,
            },
            Expr::Subscript(sub) => self.tracked_root(&sub.value),
            _ => false,
        }
    }

    fn push_duplicate(&self, at: TextSize, message: String, errors: &mut Vec<LintError>) {
        let (line, col) = self.source_location(at);
        errors.push(LintError {
            line,
            col,
            code: CODE_DUPLICATE_COLUMN.to_string(),
            message,
            severity: "error".to_string(),
        });
    }
}

// Every output name of a polars call, positional then keyword, each at its expression. `None`
// when one can't be read.
fn call_outputs(call: &ast::ExprCall) -> Option<Vec<(String, TextSize)>> {
    let positional: Vec<&Expr> = match &*call.arguments.args {
        [Expr::List(list)] => list.elts.iter().collect(),
        args => args.iter().collect(),
    };
    let mut outputs = Vec::new();
    for arg in positional {
        let name = ast_extract::extract_string_literal(arg)
            .map(str::to_string)
            .or_else(|| ast_extract::pl_expr_output_name(arg))?;
        outputs.push((name, arg.range().start()));
    }
    for kw in &call.arguments.keywords {
        match &kw.arg {
            Some(name) => outputs.push((name.to_string(), kw.range().start())),
            None => {
                let Expr::Dict(dict) = &kw.value else {
                    return None;
                };
                for item in &dict.items {
                    let key = item.key.as_ref()?;
                    let name = ast_extract::extract_string_literal(key)?;
                    outputs.push((name.to_string(), key.range().start()));
                }
            }
        }
    }
    Some(outputs)
}
