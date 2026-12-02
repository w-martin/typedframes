use super::*;

impl Linter {
    // Column names a method takes as arguments that polars or pandas looks up and raises on when
    // missing: `cast({"a": ..})`, `drop("a")`, `drop_nulls(subset=..)`, `astype({"a": ..})`,
    // `set_index("a")`, and the like.
    pub(super) fn check_method_column_arguments(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Attribute(attr) = &*call.func else {
            return;
        };
        // `pd.get_dummies(frame, columns=[..])` looks each name up.
        if attr.attr.as_str() == "get_dummies"
            && matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pd" | "pandas"))
        {
            let frame = call
                .arguments
                .args
                .first()
                .or_else(|| keyword_value(call, "data"));
            if let (Some(frame), Some(names)) = (frame, named(call, "columns")) {
                self.check_column_args(frame, &names, call.range().start(), errors);
            }
            return;
        }
        let receiver = &*attr.value;
        let polars = self.is_polars_receiver(receiver);
        // `frame.groupby(..).agg({"a": "sum"})`: the keys are columns of the grouped frame.
        if let (Some(grouped), false) = (grouped_frame(receiver), polars) {
            if matches!(attr.attr.as_str(), "agg" | "aggregate") {
                if let Some(names) = mapping_keys(call) {
                    self.check_column_args(grouped, &names, call.range().start(), errors);
                }
            }
            return;
        }
        let names = match (attr.attr.as_str(), polars) {
            ("cast", true) | ("astype", false) => mapping_keys(call),
            ("drop", true) if !not_strict(call) => ast_extract::extract_drop_columns(call, true),
            ("drop_nulls" | "drop_nans" | "unique", true) => {
                named(call, "subset").or_else(|| positional_names(call, 0))
            }
            ("top_k" | "bottom_k", true) => named(call, "by").or_else(|| positional_names(call, 1)),
            ("unpivot", true) => combined(&[named(call, "index"), named(call, "on")]),
            ("pivot", true) => combined(&[
                named(call, "on"),
                named(call, "index"),
                named(call, "values"),
            ]),
            ("partition_by", true) => named(call, "by").or_else(|| all_positional_names(call)),
            ("get_column", true) => positional_names(call, 0),
            ("item", true) => named(call, "column").or_else(|| positional_names(call, 1)),
            ("get_column_index", true) => positional_names(call, 0),
            ("rows_by_key", true) => named(call, "key").or_else(|| positional_names(call, 0)),
            ("group_by_dynamic", true) => combined(&[
                named(call, "index_column").or_else(|| positional_names(call, 0)),
                named(call, "group_by"),
            ]),
            ("upsample", true) => combined(&[named(call, "time_column"), named(call, "group_by")]),
            ("rolling", true) => combined(&[
                named(call, "index_column").or_else(|| positional_names(call, 0)),
                named(call, "group_by"),
            ]),
            ("join_asof", true) => named(call, "on").or_else(|| named(call, "left_on")),
            ("unnest", true) => combined(&[all_positional_names(call), named(call, "columns")]),
            // `filter(name=value)`: each keyword is a column equal to its value.
            ("filter", true) => keyword_names(call),
            ("dropna", false) => named(call, "subset"),
            ("duplicated", false) => named(call, "subset").or_else(|| positional_names(call, 0)),
            ("set_index", false) => positional_names(call, 0).or_else(|| named(call, "keys")),
            ("nlargest" | "nsmallest", false) => {
                named(call, "columns").or_else(|| positional_names(call, 1))
            }
            ("rename", false) if raises_on_missing(call) => {
                ast_extract::extract_rename_mapping(call).map(|m| m.into_keys().collect())
            }
            _ => None,
        };
        let Some(names) = names else {
            return;
        };
        self.check_column_args(receiver, &names, call.range().start(), errors);
    }
}

fn grouped_frame(receiver: &Expr) -> Option<&Expr> {
    let Expr::Call(group) = receiver else {
        return None;
    };
    match &*group.func {
        Expr::Attribute(g) if g.attr.as_str() == "groupby" => Some(&g.value),
        _ => None,
    }
}

fn keyword_value<'a>(call: &'a ast::ExprCall, name: &str) -> Option<&'a Expr> {
    keyword(call, name).map(|k| &k.value)
}

fn named(call: &ast::ExprCall, name: &str) -> Option<Vec<String>> {
    ast_extract::extract_string_list_or_single(keyword_value(call, name)?)
}

fn positional_names(call: &ast::ExprCall, index: usize) -> Option<Vec<String>> {
    ast_extract::extract_string_list_or_single(call.arguments.args.get(index)?)
}

fn keyword_names(call: &ast::ExprCall) -> Option<Vec<String>> {
    let names: Vec<String> = call
        .arguments
        .keywords
        .iter()
        .filter_map(|k| k.arg.as_ref().map(|a| a.to_string()))
        .collect();
    (!names.is_empty()).then_some(names)
}

fn all_positional_names(call: &ast::ExprCall) -> Option<Vec<String>> {
    let mut names = Vec::new();
    for arg in &call.arguments.args {
        names.extend(ast_extract::extract_string_list_or_single(arg)?);
    }
    (!names.is_empty()).then_some(names)
}

fn combined(parts: &[Option<Vec<String>>]) -> Option<Vec<String>> {
    let names: Vec<String> = parts.iter().flatten().flatten().cloned().collect();
    (!names.is_empty()).then_some(names)
}

// `cast({"a": pl.Int64})` / `astype({"a": int})`: the keys of a literal mapping.
fn mapping_keys(call: &ast::ExprCall) -> Option<Vec<String>> {
    let Some(Expr::Dict(dict)) = call
        .arguments
        .args
        .first()
        .or_else(|| keyword_value(call, "dtype"))
    else {
        return None;
    };
    // `cast(..., strict=False)` still looks the names up; pandas `errors="ignore"` does not.
    if matches!(keyword_value(call, "errors"), Some(e) if ast_extract::extract_string_literal(e) == Some("ignore"))
    {
        return None;
    }
    ast_extract::extract_dict_literal_keys(dict)
}

fn not_strict(call: &ast::ExprCall) -> bool {
    matches!(keyword_value(call, "strict"), Some(e) if !matches!(e, Expr::BooleanLiteral(b) if b.value))
}

fn raises_on_missing(call: &ast::ExprCall) -> bool {
    matches!(keyword_value(call, "errors"), Some(e) if ast_extract::extract_string_literal(e) == Some("raise"))
}
