use super::*;
use ast_extract::Dtype;

impl Linter {
    // pandas `merge`/`join` calls that fail on what both frames are known to hold: merge keys of
    // kinds pandas will not compare, and column names both sides keep with no suffix to tell
    // them apart. polars frames have no `merge`; a `join` is taken for pandas only in a file
    // that imports pandas and not polars.
    pub(super) fn check_pandas_combination(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        // What follows the frames positionally: `how`, `on`, `left_on`, `right_on`.
        let (left, right, method, rest) = match &*call.func {
            Expr::Attribute(attr)
                if attr.attr.as_str() == "merge"
                    && matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pd" | "pandas")) =>
            {
                match call.arguments.args.as_slice() {
                    [left, right, rest @ ..] => (left, right, "merge", rest),
                    _ => return,
                }
            }
            Expr::Attribute(attr) if matches!(attr.attr.as_str(), "merge" | "join") => {
                let [right, rest @ ..] = &*call.arguments.args else {
                    return;
                };
                (&*attr.value, right, attr.attr.as_str(), rest)
            }
            _ => return,
        };
        if self.is_polars_frame(left)
            || self.made_in_another_module(left)
            || self.made_in_another_module(right)
        {
            return;
        }
        self.check_index_keys(left, right, call, method, errors);
        match method {
            "merge" => self.check_merge(left, right, call, rest, errors),
            _ if self.pandas_only_file => self.check_join_overlap(left, right, call, errors),
            _ => {}
        }
    }

    fn check_merge(
        &self,
        left: &Expr,
        right: &Expr,
        call: &ast::ExprCall,
        rest: &[Expr],
        errors: &mut Vec<LintError>,
    ) {
        // A keyword, or the argument at its place after the frames.
        let argument = |name: &str, place: usize| {
            keyword(call, name)
                .map(|k| &k.value)
                .or_else(|| rest.get(place))
        };
        if rest.len() > 4 || call.arguments.keywords.iter().any(|k| k.arg.is_none()) {
            return;
        }
        let how = argument("how", 0).and_then(|v| ast_extract::extract_string_literal(v));
        if how == Some("cross")
            || keyword(call, "left_index").is_some()
            || keyword(call, "right_index").is_some()
        {
            return;
        }
        let (Some((left_cols, _)), Some((right_cols, _))) = (
            self.expr_frame_columns(left),
            self.expr_frame_columns(right),
        ) else {
            return;
        };
        let names = |name: &str, place: usize| {
            argument(name, place).and_then(ast_extract::extract_string_list_or_single)
        };
        let given = |name: &str, place: usize| argument(name, place).is_some();
        let (left_keys, right_keys) =
            match (names("on", 1), names("left_on", 2), names("right_on", 3)) {
                (Some(on), None, None) => (on.clone(), on),
                (None, Some(l), Some(r)) if l.len() == r.len() => (l, r),
                // No keys given: pandas merges on every column both frames hold.
                (None, None, None)
                    if !given("on", 1) && !given("left_on", 2) && !given("right_on", 3) =>
                {
                    let shared: Vec<String> = left_cols
                        .iter()
                        .filter(|c| right_cols.contains(c))
                        .cloned()
                        .collect();
                    (shared.clone(), shared)
                }
                _ => return,
            };
        self.check_merge_key_dtypes(left, right, &left_keys, &right_keys, call, errors);
        if left_keys == right_keys && no_suffixes(call) {
            let overlap: Vec<&str> = left_cols
                .iter()
                .filter(|c| right_cols.contains(c) && !left_keys.contains(c))
                .map(String::as_str)
                .collect();
            self.push_overlap(&overlap, "merge", "`suffixes=`", call, errors);
        }
    }

    fn check_merge_key_dtypes(
        &self,
        left: &Expr,
        right: &Expr,
        left_keys: &[String],
        right_keys: &[String],
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let (Some(left_dtypes), Some(right_dtypes)) =
            (self.frame_dtypes_of(left), self.frame_dtypes_of(right))
        else {
            return;
        };
        for (l, r) in left_keys.iter().zip(right_keys) {
            let (Some(a), Some(b)) = (left_dtypes.get(l), right_dtypes.get(r)) else {
                continue;
            };
            if merge_keys_clash(*a, *b) {
                let (line, col) = self.source_location(call.range().start());
                errors.push(LintError {
                    line,
                    col,
                    code: CODE_COLUMN_TYPE_MISMATCH.to_string(),
                    message: format!(
                        "Merge key '{l}' is {} on the left but '{r}' is {} on the right; pandas raises ValueError",
                        a.name(),
                        b.name()
                    ),
                    severity: "error".to_string(),
                });
            }
        }
    }

    // `left.join(right)`: every column name both frames hold (the `on=` key included), unless a
    // suffix renames one side.
    fn check_join_overlap(
        &self,
        left: &Expr,
        right: &Expr,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let given = |name: &str| keyword(call, name).is_some_and(|k| !is_no_suffix(&k.value));
        // A cross join given keys raises MergeError before it looks at the names.
        let how = keyword(call, "how").and_then(|k| ast_extract::extract_string_literal(&k.value));
        if how == Some("cross") && keyword(call, "on").is_some() {
            return;
        }
        // pandas 3 also takes `suffixes=(..)`, as `merge` does.
        let suffixed = keyword(call, "suffixes").is_some() && !no_suffixes(call);
        if given("lsuffix") || given("rsuffix") || suffixed {
            return;
        }
        let (Some((left_cols, _)), Some((right_cols, _))) = (
            self.expr_frame_columns(left),
            self.expr_frame_columns(right),
        ) else {
            return;
        };
        let overlap: Vec<&str> = left_cols
            .iter()
            .filter(|c| right_cols.contains(c))
            .map(String::as_str)
            .collect();
        self.push_overlap(&overlap, "join", "`lsuffix=`/`rsuffix=`", call, errors);
    }

    fn push_overlap(
        &self,
        overlap: &[&str],
        via: &str,
        fix: &str,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        if overlap.is_empty() {
            return;
        }
        let (line, col) = self.source_location(call.range().start());
        errors.push(LintError {
            line,
            col,
            code: CODE_DUPLICATE_COLUMN.to_string(),
            message: format!(
                "Both frames of this `{via}` hold column(s) {{{}}} and no suffix renames them; pandas raises ValueError (columns overlap but no suffix specified) — give {fix}",
                overlap.join(", ")
            ),
            severity: "error".to_string(),
        });
    }
}

// Key kinds pandas will not merge, as measured: a number with a string, and a datetime or
// timedelta with anything other than itself.
impl Linter {
    // `left.join(frame.set_index("k"), on="k")`, `left.merge(frame.set_index("k"),
    // left_on="k", right_index=True)`: the left key against the column the right's index came
    // from.
    fn check_index_keys(
        &self,
        left: &Expr,
        right: &Expr,
        call: &ast::ExprCall,
        method: &str,
        errors: &mut Vec<LintError>,
    ) {
        let key_name = match method {
            "join" => "on",
            _ if keyword(call, "right_index")
                .is_some_and(|k| matches!(&k.value, Expr::BooleanLiteral(b) if b.value)) =>
            {
                "left_on"
            }
            _ => return,
        };
        let Some(left_key) =
            keyword(call, key_name).and_then(|k| ast_extract::extract_string_literal(&k.value))
        else {
            return;
        };
        let Expr::Call(indexed) = right else {
            return;
        };
        let Expr::Attribute(set_index) = &*indexed.func else {
            return;
        };
        let ([key], true) = (
            indexed.arguments.args.as_slice(),
            indexed.arguments.keywords.is_empty(),
        ) else {
            return;
        };
        let Some(right_key) = ast_extract::extract_string_literal(key) else {
            return;
        };
        if set_index.attr.as_str() != "set_index" {
            return;
        }
        let (Some(a), Some(b)) = (
            self.frame_dtypes_of(left)
                .and_then(|t| t.get(left_key).copied()),
            self.frame_dtypes_of(&set_index.value)
                .and_then(|t| t.get(right_key).copied()),
        ) else {
            return;
        };
        if merge_keys_clash(a, b) {
            let (line, col) = self.source_location(call.range().start());
            errors.push(LintError {
                line,
                col,
                code: CODE_COLUMN_TYPE_MISMATCH.to_string(),
                message: format!(
                    "Key '{left_key}' is {} on the left but the right's index '{right_key}' is {}; pandas raises ValueError",
                    a.name(),
                    b.name()
                ),
                severity: "error".to_string(),
            });
        }
    }
}

fn merge_keys_clash(a: Dtype, b: Dtype) -> bool {
    if a == b || a == Dtype::Null || b == Dtype::Null {
        return false;
    }
    let numeric = |d: Dtype| d.is_integer() || d.is_float();
    let temporal = |d: Dtype| matches!(d, Dtype::Datetime | Dtype::Duration);
    (numeric(a) && b == Dtype::String)
        || (a == Dtype::String && numeric(b))
        || temporal(a)
        || temporal(b)
}

// `suffixes=(None, None)`, `("", "")`, `(False, False)`: neither side is renamed.
fn no_suffixes(call: &ast::ExprCall) -> bool {
    let Some(k) = keyword(call, "suffixes") else {
        return false;
    };
    match &k.value {
        Expr::Tuple(t) => t.elts.iter().all(is_no_suffix),
        Expr::List(l) => l.elts.iter().all(is_no_suffix),
        _ => false,
    }
}

fn is_no_suffix(expr: &Expr) -> bool {
    match expr {
        Expr::NoneLiteral(_) => true,
        Expr::BooleanLiteral(b) => !b.value,
        Expr::StringLiteral(s) => s.value.to_str().is_empty(),
        _ => false,
    }
}
