use super::*;

/// The column names a `.assign(...)` call adds, from its keywords.
pub(crate) fn assign_output_names(call: &ast::ExprCall) -> Option<Vec<String>> {
    let mut names = Vec::new();
    for keyword in &call.arguments.keywords {
        match &keyword.arg {
            Some(name) => names.push(name.to_string()),
            // `**{"a": ..}` names its columns; `**mapping` can name any.
            None => {
                let Expr::Dict(dict) = &keyword.value else {
                    return None;
                };
                for item in &dict.items {
                    names.push(extract_string_literal(item.key.as_ref()?)?.to_string());
                }
            }
        }
    }
    Some(names)
}

/// The name a polars expression outputs, by polars' own rules: its `.alias("name")`, else
/// the leftmost operand's name (`pl.col("a") * 2` and `pl.col("a").sum()` are `a`,
/// `2 * pl.col("a")` and `pl.lit(2)` are `literal`), else a `when`'s first `then`. `None`
/// when the name can't be read statically -- `pl.all()`, a renaming namespace, a variable.
pub(crate) fn pl_expr_output_name(expr: &Expr) -> Option<String> {
    if let Some(name) = extract_pl_col_name(expr) {
        // `pl.col("a", "b")` outputs both.
        let single = matches!(expr, Expr::Call(c) if c.arguments.args.len() == 1);
        return single.then_some(name);
    }
    match expr {
        // `2 * pl.col("a")` runs `Expr.__rmul__`, which polars names `literal`.
        Expr::BinOp(binop) if is_scalar_literal(&binop.left) => {
            pl_expr_output_name(&binop.right).map(|_| LITERAL_NAME.to_string())
        }
        Expr::BinOp(binop) => pl_expr_output_name(&binop.left),
        Expr::UnaryOp(unary) if !matches!(unary.op, ast::UnaryOp::Not) => {
            pl_expr_output_name(&unary.operand)
        }
        // `1 < pl.col("a")` is reflected to `pl.col("a") > 1`.
        Expr::Compare(compare) if compare.operands.len() == 2 => {
            if is_scalar_literal(compare.first_operand()) {
                pl_expr_output_name(compare.second_operand())
            } else {
                pl_expr_output_name(compare.first_operand())
            }
        }
        Expr::Call(call) => call_output_name(call),
        _ => None,
    }
}

const LITERAL_NAME: &str = "literal";

/// A method after which the expression's name can't be read: the pre-1.0 spellings of the
/// `.name` namespace, and `pipe`, which hands the expression to a function.
pub(crate) fn method_hides_name(method: &str) -> bool {
    matches!(
        method,
        "suffix" | "prefix" | "map_alias" | "keep_name" | "pipe"
    )
}

/// A namespace whose methods rename (`.name.suffix`, `.struct.field`, `.meta.undo_aliases`).
pub(crate) fn namespace_renames(namespace: &str) -> bool {
    matches!(namespace, "name" | "struct" | "meta")
}

fn call_output_name(call: &ast::ExprCall) -> Option<String> {
    match &*call.func {
        Expr::Name(n) if n.id.as_str() == "abs" && call.arguments.args.len() == 1 => {
            pl_expr_output_name(&call.arguments.args[0])
        }
        Expr::Name(n) if n.id.as_str() == "lit" => Some(LITERAL_NAME.to_string()),
        Expr::Attribute(attr) if is_polars_module(&attr.value) => {
            (attr.attr.as_str() == "lit").then(|| LITERAL_NAME.to_string())
        }
        Expr::Attribute(attr) => match attr.attr.as_str() {
            "alias" => Some(extract_string_literal(call.arguments.args.first()?)?.to_string()),
            "then" if is_pl_when_call(&attr.value) => then_value_name(call.arguments.args.first()?),
            method if method_hides_name(method) => None,
            _ => method_receiver_name(&attr.value),
        },
        _ => None,
    }
}

// The receiver of a method keeps its name, through a namespace (`.str`, `.dt`) but not one
// that renames.
fn method_receiver_name(receiver: &Expr) -> Option<String> {
    match receiver {
        Expr::Attribute(a) if namespace_renames(a.attr.as_str()) => None,
        Expr::Attribute(a) => method_receiver_name(&a.value),
        Expr::Name(_) => None,
        other => pl_expr_output_name(other),
    }
}

// `then("b")` parses the string as a column name; any other scalar is a literal.
fn then_value_name(value: &Expr) -> Option<String> {
    if let Some(name) = extract_string_literal(value) {
        return Some(name.to_string());
    }
    if is_scalar_literal(value) {
        return Some(LITERAL_NAME.to_string());
    }
    pl_expr_output_name(value)
}

fn is_polars_module(expr: &Expr) -> bool {
    matches!(expr, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars"))
}

fn is_pl_when_call(expr: &Expr) -> bool {
    let Expr::Call(call) = expr else {
        return false;
    };
    match &*call.func {
        Expr::Attribute(attr) => attr.attr.as_str() == "when" && is_polars_module(&attr.value),
        Expr::Name(n) => n.id.as_str() == "when",
        _ => false,
    }
}

/// A Python scalar literal: a number, string, bytes, bool or `None`, or a signed number.
pub(crate) fn is_scalar_literal(expr: &Expr) -> bool {
    match expr {
        Expr::NumberLiteral(_)
        | Expr::StringLiteral(_)
        | Expr::BytesLiteral(_)
        | Expr::BooleanLiteral(_)
        | Expr::NoneLiteral(_) => true,
        Expr::UnaryOp(unary) => {
            matches!(unary.op, ast::UnaryOp::USub | ast::UnaryOp::UAdd)
                && matches!(&*unary.operand, Expr::NumberLiteral(_))
        }
        _ => false,
    }
}

/// The column names a polars `.with_columns(...)`/`.agg(...)` call outputs, or `None` when
/// an expression's output name can't be read statically.
pub(crate) fn with_columns_output_names(call: &ast::ExprCall) -> Option<Vec<String>> {
    let mut names = assign_output_names(call)?;
    for arg in &call.arguments.args {
        names.push(pl_expr_output_name(arg)?);
    }
    Some(names)
}

/// Output names of `.with_columns(...)` positional expressions named by the column their
/// chain starts from rather than an `.alias(...)`: `pl.col("x").cast(..)` outputs `x`.
pub(crate) fn with_columns_unaliased_outputs(call: &ast::ExprCall) -> Vec<String> {
    call.arguments
        .args
        .iter()
        .filter(|arg| {
            !matches!(arg, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "alias"))
        })
        .filter_map(pl_expr_output_name)
        .collect()
}

/// The key columns of a polars `.group_by(...)`/`.join(on=...)` argument: a string, a
/// `pl.col("x")`, or a list of them.
pub(crate) fn literal_key_columns(expr: &Expr) -> Option<Vec<String>> {
    match expr {
        Expr::StringLiteral(s) => Some(vec![s.value.to_str().to_string()]),
        Expr::List(list) => list.elts.iter().map(single_key_column).collect(),
        other => single_key_column(other).map(|c| vec![c]),
    }
}

fn single_key_column(expr: &Expr) -> Option<String> {
    extract_string_literal(expr)
        .map(str::to_string)
        .or_else(|| extract_pl_col_name(expr))
}

/// The key columns given to `group_by`: every positional argument, or `by=`.
pub(crate) fn group_by_keys(call: &ast::ExprCall) -> Option<Vec<String>> {
    let mut keys = Vec::new();
    for arg in &call.arguments.args {
        keys.extend(literal_key_columns(arg)?);
    }
    if let Some(by) = call
        .arguments
        .keywords
        .iter()
        .find(|k| k.arg.as_ref().map(|a| a.as_str()) == Some("by"))
    {
        keys.extend(literal_key_columns(&by.value)?);
    }
    (!keys.is_empty()).then_some(keys)
}

// `pl.col("*")` is every column and `pl.col("^x_.*$")` a regex over them, not a name.
fn is_col_pattern(name: &str) -> bool {
    name == "*" || (name.starts_with('^') && name.ends_with('$'))
}

pub(crate) fn extract_pl_col_name(expr: &Expr) -> Option<String> {
    if let Expr::Call(call) = expr {
        let is_col_call = match &*call.func {
            Expr::Attribute(attr) => {
                attr.attr.as_str() == "col"
                    && matches!(&*attr.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars"))
            }
            Expr::Name(n) => n.id.as_str() == "col",
            _ => false,
        };
        if is_col_call {
            return call
                .arguments
                .args
                .first()
                .and_then(|a| extract_string_literal(a))
                .filter(|name| !is_col_pattern(name))
                .map(|s| s.to_string());
        }
    }
    None
}

// Recursively collect all column names referenced via `pl.col("name")` / `col("name")`
// in an expression tree. Handles chained calls, lists, tuples, comparisons, and binary ops.
// Column names for `df.select(...)`: either a single list-literal argument
// (`select(["a", "b"])`, the existing pandas-`.filter`-adjacent shape), or one or
// more positional arguments each resolving to a single column name -- a bare string
// literal or a `pl.col("name")` call (`select("a", "b")`,
// `select(pl.col("a"), pl.col("b"))`, or a mix of the two). `None` when any argument
// isn't one of those recognized shapes (`pl.all()`, `pl.exclude(...)`, a dynamic
// expression, ...) -- the caller treats that the same as an unrecognized edit, not as
// "no columns selected".
// Whether `df.filter(...)` is pandas' column/index-label-selecting form
// (`items=`/`like=`/`regex=`) rather than the row-filtering positional-mask/callable
// form (`df.filter(mask)`) both pandas and polars also spell this same method name
// for -- the two do fundamentally different things and must not share handling.
pub(crate) fn filter_is_column_selecting(call: &ast::ExprCall) -> bool {
    let has_selector_kwarg = call.arguments.keywords.iter().any(|kw| {
        matches!(
            kw.arg.as_ref().map(|a| a.as_str()),
            Some("items") | Some("like") | Some("regex")
        )
    });
    if !has_selector_kwarg {
        return false;
    }
    // `.filter`'s default axis is columns; `axis=0`/`axis="index"` redirects
    // items=/like=/regex= to INDEX LABELS instead, which this checker has no model
    // for -- treat that the same as the row-filtering `.filter(mask)` form (leave it
    // alone entirely) rather than validate it against the column schema.
    let axis_kwarg = call
        .arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().map(|a| a.as_str()) == Some("axis"));
    match axis_kwarg {
        Some(axis_kw) => !axis_kwarg_selects_index(&axis_kw.value),
        None => true,
    }
}

fn axis_kwarg_selects_index(value: &Expr) -> bool {
    match value {
        Expr::NumberLiteral(n) => matches!(&n.value, ast::Number::Int(i) if i.as_u64() == Some(0)),
        Expr::StringLiteral(s) => s.value.to_str() == "index",
        _ => false,
    }
}

// The literal column list from `df.filter(items=[...])`. `None` for `like=`/`regex=`
// (pattern-based, inherently dynamic) or a non-literal `items=` -- still a column
// selection, just not one whose exact result can be known statically.
pub(crate) fn extract_filter_items_columns(call: &ast::ExprCall) -> Option<Vec<String>> {
    let items = call
        .arguments
        .keywords
        .iter()
        .find(|kw| kw.arg.as_ref().map(|a| a.as_str()) == Some("items"))?;
    extract_string_list(&items.value)
}

/// The columns a `select(..)` outputs: its positional names, then its keyword ones
/// (`select(pl.col("a"), b=pl.col("b"))` is `a, b`).
pub(crate) fn extract_select_args_columns(call: &ast::ExprCall) -> Option<Vec<String>> {
    let mut columns = select_positional_columns(call)?;
    columns.extend(assign_output_names(call)?);
    (!columns.is_empty()).then_some(columns)
}

fn select_positional_columns(call: &ast::ExprCall) -> Option<Vec<String>> {
    if call.arguments.args.len() == 1 {
        if let Expr::List(list) = &call.arguments.args[0] {
            let mut cols = Vec::new();
            for el in &list.elts {
                cols.push(extract_string_literal(el)?.to_string());
            }
            return Some(cols);
        }
    }
    call.arguments
        .args
        .iter()
        .map(|arg| {
            extract_string_literal(arg)
                .map(str::to_string)
                .or_else(|| pl_expr_output_name(arg))
        })
        .collect()
}

// polars functions that read a bare string argument as a column name, as `pl.col` does.
const STRING_COLUMN_FUNCTIONS: &[&str] = &[
    "col",
    "struct",
    "concat_str",
    "concat_list",
    "concat_arr",
    "coalesce",
    "sum_horizontal",
    "max_horizontal",
    "min_horizontal",
    "mean_horizontal",
    "any_horizontal",
    "all_horizontal",
    "cum_sum_horizontal",
];

// `pl.col("a", "b")`, `pl.struct(["a", "b"])`, `pl.sum_horizontal("a", pl.col("b"))`: the names
// given as strings, and the columns of the expressions given.
fn string_column_arguments(expr: &Expr) -> Option<Vec<String>> {
    let Expr::Call(call) = expr else {
        return None;
    };
    let function = match &*call.func {
        Expr::Attribute(attr) if matches!(&*attr.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars")) => {
            attr.attr.as_str()
        }
        Expr::Name(n) if n.id.as_str() == "col" => "col",
        _ => return None,
    };
    if !STRING_COLUMN_FUNCTIONS.contains(&function) {
        return None;
    }
    let mut names = Vec::new();
    for arg in &call.arguments.args {
        match extract_string_list_or_single(arg) {
            Some(given) => names.extend(given.into_iter().filter(|n| !is_col_pattern(n))),
            None => names.extend(collect_pl_col_names(arg)),
        }
    }
    Some(names)
}

pub(crate) fn collect_pl_col_names(expr: &Expr) -> Vec<String> {
    if let Some(names) = string_column_arguments(expr) {
        return names;
    }
    match expr {
        Expr::Call(call) => {
            let mut names = Vec::new();
            if let Expr::Attribute(attr) = &*call.func {
                names.extend(collect_pl_col_names(&attr.value));
                // `.over("a", ["b"])`, `.over(partition_by=..)`, `.sort_by("a")`: bare strings are
                // column names.
                if matches!(attr.attr.as_str(), "over" | "sort_by") {
                    for arg in call.arguments.args.iter().chain(
                        call.arguments
                            .keywords
                            .iter()
                            .filter(|k| {
                                matches!(
                                    k.arg.as_ref().map(|a| a.as_str()),
                                    Some("partition_by" | "order_by")
                                )
                            })
                            .map(|k| &k.value),
                    ) {
                        names.extend(extract_string_list_or_single(arg).unwrap_or_default());
                    }
                }
            }
            for arg in &call.arguments.args {
                names.extend(collect_pl_col_names(arg));
            }
            for kw in &call.arguments.keywords {
                names.extend(collect_pl_col_names(&kw.value));
            }
            names
        }
        Expr::List(list) => list.elts.iter().flat_map(collect_pl_col_names).collect(),
        Expr::Tuple(tuple) => tuple.elts.iter().flat_map(collect_pl_col_names).collect(),
        Expr::Compare(compare) => compare
            .operands
            .iter()
            .flat_map(collect_pl_col_names)
            .collect(),
        Expr::BinOp(binop) => {
            let mut names = collect_pl_col_names(&binop.left);
            names.extend(collect_pl_col_names(&binop.right));
            names
        }
        Expr::BoolOp(boolop) => boolop
            .values
            .iter()
            .flat_map(collect_pl_col_names)
            .collect(),
        Expr::UnaryOp(unary) => collect_pl_col_names(&unary.operand),
        // A namespace step: `pl.col("a").list.len()`.
        Expr::Attribute(attr) => collect_pl_col_names(&attr.value),
        _ => Vec::new(),
    }
}
