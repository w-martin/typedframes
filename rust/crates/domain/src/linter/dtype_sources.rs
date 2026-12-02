use super::*;
use ast_extract::{Dtype, DtypeTable};

pub(super) fn polars_constructor_dtypes(call: &ast::ExprCall) -> Option<DtypeTable> {
    if let Some(schema) = keyword(call, "schema") {
        return ast_extract::dtype_mapping(&schema.value, ast_extract::polars_dtype);
    }
    if keyword(call, "strict")
        .is_some_and(|k| !matches!(&k.value, Expr::BooleanLiteral(b) if b.value))
        || keyword(call, "infer_schema_length").is_some()
    {
        return None;
    }
    let data = call
        .arguments
        .args
        .first()
        .or_else(|| keyword(call, "data").map(|k| &k.value))?;
    let mut table = literal_columns(data)
        .into_iter()
        .filter_map(|(column, elements)| {
            ast_extract::polars_literal_column_dtype(&elements).map(|d| (column, d))
        })
        .collect::<DtypeTable>();
    if let Some(overrides) = keyword(call, "schema_overrides") {
        table.extend(ast_extract::dtype_mapping(
            &overrides.value,
            ast_extract::polars_dtype,
        )?);
    }
    Some(table)
}

pub(super) fn pandas_constructor_dtypes(call: &ast::ExprCall) -> Option<DtypeTable> {
    if !call.arguments.keywords.is_empty() {
        return None;
    }
    let data = call.arguments.args.first()?;
    Some(
        literal_columns(data)
            .into_iter()
            .filter_map(|(column, elements)| {
                ast_extract::pandas_literal_column_dtype(&elements).map(|d| (column, d))
            })
            .collect(),
    )
}

pub(super) fn polars_load_dtypes(call: &ast::ExprCall) -> Option<DtypeTable> {
    let mut table = DtypeTable::new();
    for name in ["schema", "dtypes", "schema_overrides"] {
        if let Some(mapping) = keyword(call, name) {
            table.extend(ast_extract::dtype_mapping(
                &mapping.value,
                ast_extract::polars_dtype,
            )?);
        }
    }
    (!table.is_empty()).then_some(table)
}

// Each column of `{"a": [..]}` or `[{"a": ..}, ..]` with its literal elements, records missing
// a key leaving a null. A column whose data is not a literal list is left out.
pub(super) fn literal_columns(data: &Expr) -> Vec<(String, Vec<Expr>)> {
    match data {
        Expr::Dict(dict) => dict
            .items
            .iter()
            .filter_map(|item| {
                let column = ast_extract::extract_string_literal(item.key.as_ref()?)?;
                let elements = match &item.value {
                    Expr::List(list) => list.elts.clone(),
                    Expr::Tuple(tuple) => tuple.elts.clone(),
                    _ => return None,
                };
                Some((column.to_string(), elements))
            })
            .collect(),
        Expr::List(list) => {
            let mut columns: Vec<(String, Vec<Expr>)> = Vec::new();
            for row in &list.elts {
                let Expr::Dict(dict) = row else {
                    return Vec::new();
                };
                for item in &dict.items {
                    let Some(key) = item
                        .key
                        .as_ref()
                        .and_then(|k| ast_extract::extract_string_literal(k))
                    else {
                        return Vec::new();
                    };
                    match columns.iter_mut().find(|(c, _)| c == key) {
                        Some((_, elements)) => elements.push(item.value.clone()),
                        None => columns.push((key.to_string(), vec![item.value.clone()])),
                    }
                }
            }
            // Records infer a supertype across rows: only a column of one type is claimed.
            columns.retain(|(_, elements)| {
                let mut classes =
                    elements
                        .iter()
                        .filter_map(|e| match ast_extract::classify_literal(e) {
                            ast_extract::LiteralElement::Scalar(class) => Some(Some(class)),
                            ast_extract::LiteralElement::Null => None,
                            ast_extract::LiteralElement::Unknown => Some(None),
                        });
                let Some(Some(first)) = classes.next() else {
                    return false;
                };
                classes.all(|c| c == Some(first))
            });
            columns
        }
        _ => Vec::new(),
    }
}

// The dtype of a polars expression over a frame whose dtypes are `base`, where it follows:
// a column, its alias or cast, a comparison, and min/max/first/last of a column.
pub(super) fn expr_dtype(expr: &Expr, base: &DtypeTable) -> Option<Dtype> {
    if let Some(name) = ast_extract::extract_pl_col_name(expr) {
        return base.get(&name).copied();
    }
    match expr {
        Expr::Compare(compare) if compare.operands.len() == 2 => Some(Dtype::Boolean),
        Expr::UnaryOp(unary) if matches!(unary.op, ast::UnaryOp::Invert) => {
            (expr_dtype(&unary.operand, base)? == Dtype::Boolean).then_some(Dtype::Boolean)
        }
        Expr::BinOp(binop) if matches!(binop.op, ast::Operator::BitAnd | ast::Operator::BitOr) => {
            let both = expr_dtype(&binop.left, base)? == Dtype::Boolean
                && expr_dtype(&binop.right, base)? == Dtype::Boolean;
            both.then_some(Dtype::Boolean)
        }
        Expr::Call(call) => {
            let Expr::Attribute(attr) = &*call.func else {
                return None;
            };
            match attr.attr.as_str() {
                "alias" | "min" | "max" | "first" | "last" => expr_dtype(&attr.value, base),
                "cast" => ast_extract::polars_dtype(call.arguments.args.first()?),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn select_dtypes(call: &ast::ExprCall, base: &DtypeTable) -> Option<DtypeTable> {
    let mut table = DtypeTable::new();
    let positional: Vec<&Expr> = match &*call.arguments.args {
        [Expr::List(list)] => list.elts.iter().collect(),
        args => args.iter().collect(),
    };
    for arg in positional {
        let (name, dtype) = match ast_extract::extract_string_literal(arg) {
            Some(name) => (name.to_string(), base.get(name).copied()),
            None => (
                ast_extract::pl_expr_output_name(arg)?,
                expr_dtype(arg, base),
            ),
        };
        if let Some(dtype) = dtype {
            table.insert(name, dtype);
        }
    }
    for kw in &call.arguments.keywords {
        let name = kw.arg.as_ref()?.to_string();
        if let Some(dtype) = expr_dtype(&kw.value, base) {
            table.insert(name, dtype);
        }
    }
    Some(table)
}

pub(super) fn with_columns_dtypes(call: &ast::ExprCall, base: &DtypeTable) -> Option<DtypeTable> {
    let mut table = base.clone();
    let mut outputs: Vec<(String, &Expr)> = Vec::new();
    for arg in &call.arguments.args {
        outputs.push((ast_extract::pl_expr_output_name(arg)?, arg));
    }
    for kw in &call.arguments.keywords {
        outputs.push((kw.arg.as_ref()?.to_string(), &kw.value));
    }
    for (name, expr) in outputs {
        match expr_dtype(expr, base) {
            Some(dtype) => table.insert(name, dtype),
            None => table.remove(&name),
        };
    }
    Some(table)
}

// `cast({"a": pl.Int64})` / `astype({"a": "int64"})` set the columns named; a single dtype sets
// every column. A mapping it cannot read leaves nothing known.
pub(super) fn cast_dtypes(
    call: &ast::ExprCall,
    base: &DtypeTable,
    read: fn(&Expr) -> Option<Dtype>,
) -> Option<DtypeTable> {
    let arg = call
        .arguments
        .args
        .first()
        .or_else(|| keyword(call, "dtype").map(|k| &k.value))?;
    if let Expr::Dict(dict) = arg {
        let mut table = base.clone();
        for item in &dict.items {
            let column = ast_extract::extract_string_literal(item.key.as_ref()?)?;
            match read(&item.value) {
                Some(dtype) => table.insert(column.to_string(), dtype),
                None => table.remove(column),
            };
        }
        return Some(table);
    }
    let dtype = read(arg)?;
    Some(base.keys().map(|column| (column.clone(), dtype)).collect())
}

// The frames of `pl.concat([..])` / `pd.concat([..])` stacked vertically, the default for both.
pub(super) fn vertical_concat_frames(call: &ast::ExprCall) -> Option<Vec<&Expr>> {
    let is_concat = match &*call.func {
        Expr::Attribute(attr) => {
            attr.attr.as_str() == "concat"
                && matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pl" | "polars" | "pd" | "pandas"))
        }
        Expr::Name(name) => name.id.as_str() == "concat",
        _ => false,
    };
    if !is_concat {
        return None;
    }
    match keyword(call, "how").map(|k| &k.value) {
        None => {}
        Some(how) if ast_extract::extract_string_literal(how) == Some("vertical") => {}
        Some(_) => return None,
    }
    match keyword(call, "axis").map(|k| &k.value) {
        None => {}
        Some(Expr::NumberLiteral(n)) if matches!(&n.value, ast::Number::Int(i) if i.as_u64() == Some(0)) =>
            {}
        Some(axis) if ast_extract::extract_string_literal(axis) == Some("index") => {}
        Some(_) => return None,
    }
    match call.arguments.args.first()? {
        Expr::List(list) => Some(list.elts.iter().collect()),
        Expr::Tuple(tuple) => Some(tuple.elts.iter().collect()),
        _ => None,
    }
}

// `frame.group_by(keys).agg(..)`: the keys keep their dtypes, and so does a column's min, max,
// first or last.
pub(super) fn agg_dtypes(call: &ast::ExprCall, base: &DtypeTable) -> Option<DtypeTable> {
    let Expr::Attribute(attr) = &*call.func else {
        return None;
    };
    let Expr::Call(group) = &*attr.value else {
        return None;
    };
    let mut table = DtypeTable::new();
    for key in ast_extract::group_by_keys(group)? {
        if let Some(dtype) = base.get(&key) {
            table.insert(key, *dtype);
        }
    }
    for arg in &call.arguments.args {
        let name = ast_extract::pl_expr_output_name(arg)?;
        if let Some(dtype) = aggregated_dtype(arg, base) {
            table.insert(name, dtype);
        }
    }
    for kw in &call.arguments.keywords {
        let name = kw.arg.as_ref()?.to_string();
        if let Some(dtype) = aggregated_dtype(&kw.value, base) {
            table.insert(name, dtype);
        }
    }
    Some(table)
}

// In an `agg`, a bare column becomes a list: only an explicit min/max/first/last keeps the dtype.
fn aggregated_dtype(expr: &Expr, base: &DtypeTable) -> Option<Dtype> {
    let Expr::Call(call) = expr else {
        return None;
    };
    let Expr::Attribute(attr) = &*call.func else {
        return None;
    };
    match attr.attr.as_str() {
        "alias" => aggregated_dtype(&attr.value, base),
        "min" | "max" | "first" | "last" => expr_dtype(expr, base),
        _ => None,
    }
}

// pandas `fillna(value)`, as measured: an integer or boolean column holds no missing value and
// keeps its dtype; a float one keeps it for a number, a string one for a string. Any other
// column may turn `object`, so its dtype is left unknown.
pub(super) fn fillna_dtypes(call: &ast::ExprCall, base: &DtypeTable) -> Option<DtypeTable> {
    use ast_extract::{Dtype, LiteralClass, LiteralElement};
    let value = call
        .arguments
        .args
        .first()
        .or_else(|| keyword(call, "value").map(|k| &k.value))?;
    let LiteralElement::Scalar(class) = ast_extract::classify_literal(value) else {
        return None;
    };
    Some(
        base.iter()
            .filter(|(_, dtype)| {
                dtype.is_integer()
                    || **dtype == Dtype::Boolean
                    || (dtype.is_float()
                        && matches!(class, LiteralClass::Int | LiteralClass::Float))
                    || (**dtype == Dtype::String && class == LiteralClass::Str)
            })
            .map(|(column, dtype)| (column.clone(), *dtype))
            .collect(),
    )
}
