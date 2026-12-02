use super::*;
use ast_extract::{classify_literal, LiteralClass, LiteralElement};

// polars infers records over their first 100 rows by default.
const RECORDS_INFER_LENGTH: usize = 100;

impl Linter {
    // `pl.DataFrame({"a": [1, "x"]})`: polars' strict constructor raises when a column's literal
    // elements do not share a dtype. Only claimed where the rules below were measured against
    // polars (`tests/integration/test_constructor_dtypes.py` keeps them honest).
    pub(super) fn check_constructor_types(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let clashes = if self.is_polars_series_call(call) {
            series_clashes(call)
        } else if self.is_polars_dataframe_call(call) {
            frame_clashes(call)
        } else {
            return;
        };
        for clash in clashes {
            let (line, col) = self.source_location(clash.at);
            errors.push(LintError {
                line,
                col,
                code: clash.code.to_string(),
                message: clash.message,
                severity: "error".to_string(),
            });
        }
    }

    // `pl.DataFrame(..)`, `pl.LazyFrame(..)`, `pl.from_dict(..)`: built the same strict way.
    pub(super) fn is_polars_dataframe_call(&self, call: &ast::ExprCall) -> bool {
        let constructor = |name: &str| matches!(name, "DataFrame" | "LazyFrame" | "from_dict");
        match &*call.func {
            Expr::Attribute(attr) => {
                constructor(attr.attr.as_str())
                    && matches!(&*attr.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars"))
            }
            Expr::Name(n) => constructor(n.id.as_str()) && self.polars_only_file,
            _ => false,
        }
    }
}

struct Clash {
    at: ruff_text_size::TextSize,
    code: &'static str,
    message: String,
}

impl Linter {
    // `pl.Series([..])` / `pl.Series("name", [..])`.
    fn is_polars_series_call(&self, call: &ast::ExprCall) -> bool {
        match &*call.func {
            Expr::Attribute(attr) => {
                attr.attr.as_str() == "Series"
                    && matches!(&*attr.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars"))
            }
            Expr::Name(n) => n.id.as_str() == "Series" && self.polars_only_file,
            _ => false,
        }
    }
}

fn is_strict_false(call: &ast::ExprCall) -> bool {
    keyword(call, "strict").is_some_and(|k| !matches!(&k.value, Expr::BooleanLiteral(b) if b.value))
}

fn frame_clashes(call: &ast::ExprCall) -> Vec<Clash> {
    let data = call
        .arguments
        .args
        .first()
        .or_else(|| keyword(call, "data").map(|k| &k.value));
    let mut clashes = Vec::new();
    if let Some(Expr::Dict(dict)) = data {
        clashes.extend(length_clash(dict));
        clashes.extend(schema_names_clash(call, dict));
    }
    // `**options` may hold `strict=False`.
    if is_strict_false(call) || call.arguments.keywords.iter().any(|k| k.arg.is_none()) {
        return clashes;
    }
    let mapping = |name: &str| {
        keyword(call, name)
            .and_then(|k| ast_extract::dtype_mapping(&k.value, ast_extract::polars_dtype))
    };
    match data {
        Some(Expr::Dict(dict)) => {
            if let Some(schema) = mapping("schema") {
                clashes.extend(schema_clashes(dict, &schema));
                return clashes;
            }
            let overrides = mapping("schema_overrides").unwrap_or_default();
            clashes.extend(schema_clashes(dict, &overrides));
            if default_strict_inference(call, &["schema_overrides"]) {
                clashes.extend(dict_clashes(dict, &overrides));
            }
        }
        Some(Expr::List(list)) if default_strict_inference(call, &[]) => {
            clashes.extend(records_clashes(list));
        }
        _ => {}
    }
    clashes
}

fn series_clashes(call: &ast::ExprCall) -> Vec<Clash> {
    let values = match &*call.arguments.args {
        [Expr::List(list)]
        | [_, Expr::List(list)]
        | [Expr::List(list), _]
        | [_, Expr::List(list), _] => list,
        _ => match keyword(call, "values").map(|k| &k.value) {
            Some(Expr::List(list)) => list,
            _ => return Vec::new(),
        },
    };
    if is_strict_false(call) {
        return Vec::new();
    }
    let name = match call.arguments.args.first() {
        Some(first) => ast_extract::extract_string_literal(first).unwrap_or("the series"),
        None => "the series",
    };
    // `pl.Series("a", [..], pl.Int8)`: the dtype may follow positionally.
    let named = matches!(call.arguments.args.first(), Some(Expr::StringLiteral(_)));
    let positional = call.arguments.args.get(if named { 2 } else { 1 });
    match keyword(call, "dtype").map(|k| &k.value).or(positional) {
        // A Series takes bytes as a temporal dtype, unlike a frame's `schema=`.
        Some(dtype) => ast_extract::polars_dtype(dtype)
            .filter(|d| {
                !matches!(
                    d,
                    ast_extract::Dtype::Date
                        | ast_extract::Dtype::Datetime
                        | ast_extract::Dtype::Time
                        | ast_extract::Dtype::Duration
                )
            })
            .map(|dtype| {
                column_schema_clash(name, &values.elts, dtype)
                    .into_iter()
                    .collect()
            })
            .unwrap_or_default(),
        None if call
            .arguments
            .keywords
            .iter()
            .all(|k| k.arg.as_ref().map(|a| a.as_str()) == Some("values")) =>
        {
            column_inference_clash(name, &values.elts)
                .into_iter()
                .collect()
        }
        None => Vec::new(),
    }
}

// `{"a": [1, 2], "b": [1]}`: polars raises ShapeError when list columns differ in length (a
// scalar broadcasts).
fn length_clash(dict: &ast::ExprDict) -> Option<Clash> {
    let mut first: Option<(&str, usize)> = None;
    for item in &dict.items {
        let column = item
            .key
            .as_ref()
            .and_then(|k| ast_extract::extract_string_literal(k))?;
        let elements = match &item.value {
            Expr::List(list) => &list.elts,
            Expr::Tuple(tuple) => &tuple.elts,
            _ => continue,
        };
        if elements.iter().any(|e| matches!(e, Expr::Starred(_))) {
            return None;
        }
        match first {
            None => first = Some((column, elements.len())),
            Some((first_column, length)) if length != elements.len() => {
                return Some(Clash {
                    at: item.value.range().start(),
                    code: CODE_COLUMN_LENGTH_MISMATCH,
                    message: format!(
                        "Column '{column}' has {} element(s) but '{first_column}' has {length}; polars raises ShapeError",
                        elements.len()
                    ),
                });
            }
            Some(_) => {}
        }
    }
    None
}

// `pl.DataFrame({"a": .., "b": ..}, schema=["x"])`: a list of names renames the columns by
// position, so it must name as many as the data has.
fn schema_names_clash(call: &ast::ExprCall, dict: &ast::ExprDict) -> Option<Clash> {
    let Some(Expr::List(names)) = keyword(call, "schema").map(|k| &k.value) else {
        return None;
    };
    if dict.items.iter().any(|item| item.key.is_none()) || names.elts.len() == dict.items.len() {
        return None;
    }
    Some(Clash {
        at: names.range().start(),
        code: CODE_COLUMN_LENGTH_MISMATCH,
        message: format!(
            "This `schema=` names {} column(s) but the data has {}; polars raises ValueError",
            names.elts.len(),
            dict.items.len()
        ),
    })
}

// The columns `schema` names, each element against the dtype it must be built as.
fn schema_clashes(dict: &ast::ExprDict, schema: &ast_extract::DtypeTable) -> Vec<Clash> {
    dict.items
        .iter()
        .filter_map(|item| {
            let column = ast_extract::extract_string_literal(item.key.as_ref()?)?;
            let dtype = *schema.get(column)?;
            let elements = match &item.value {
                Expr::List(list) => &list.elts,
                Expr::Tuple(tuple) => &tuple.elts,
                _ => return None,
            };
            column_schema_clash(column, elements, dtype)
        })
        .collect()
}

fn column_schema_clash(
    column: &str,
    elements: &[Expr],
    dtype: ast_extract::Dtype,
) -> Option<Clash> {
    elements.iter().find_map(|element| {
        let LiteralElement::Scalar(class) = classify_literal(element) else {
            return None;
        };
        if let Some(value) = int_literal(element).filter(|v| !int_fits(dtype, *v)) {
            return Some(Clash {
                at: element.range().start(),
                code: CODE_COLUMN_TYPE_MISMATCH,
                message: format!(
                    "Column '{column}' is built as {}, which cannot hold {value}; polars raises (pass `strict=False` to cast, or fix the data)",
                    dtype.name()
                ),
            });
        }
        schema_rejects(dtype, class).then(|| Clash {
            at: element.range().start(),
            code: CODE_COLUMN_TYPE_MISMATCH,
            message: format!(
                "Column '{column}' is built as {}, and polars cannot build that from this {}; it raises TypeError (pass `strict=False` to cast, or fix the data)",
                dtype.name(),
                class.python_name()
            ),
        })
    })
}

// `-1`, `300`: an integer literal's value.
fn int_literal(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::NumberLiteral(n) => match &n.value {
            ast::Number::Int(i) => i.as_i64().map(i128::from),
            _ => None,
        },
        Expr::UnaryOp(unary) if unary.op == ast::UnaryOp::USub => {
            int_literal(&unary.operand).map(|v| -v)
        }
        Expr::UnaryOp(unary) if unary.op == ast::UnaryOp::UAdd => int_literal(&unary.operand),
        _ => None,
    }
}

// Whether polars builds an integer of this value into `dtype`, as measured: each integer type
// takes its range, `Date` a 32-bit day count. Types an int never fits are `schema_rejects`'.
fn int_fits(dtype: ast_extract::Dtype, value: i128) -> bool {
    use ast_extract::Dtype as D;
    let range = |low: i128, high: i128| (low..=high).contains(&value);
    match dtype {
        D::Int8 => range(i8::MIN.into(), i8::MAX.into()),
        D::Int16 => range(i16::MIN.into(), i16::MAX.into()),
        D::Int32 | D::Date => range(i32::MIN.into(), i32::MAX.into()),
        D::UInt8 => range(0, u8::MAX.into()),
        D::UInt16 => range(0, u16::MAX.into()),
        D::UInt32 => range(0, u32::MAX.into()),
        D::UInt64 => value >= 0,
        _ => true,
    }
}

// A literal of `class` that polars never builds into `dtype`, whatever its value, as measured.
// An integer out of a type's range is `int_fits`'.
fn schema_rejects(dtype: ast_extract::Dtype, class: LiteralClass) -> bool {
    use ast_extract::Dtype as D;
    use LiteralClass::{Bool, Bytes, Float, Int, Str};
    match dtype {
        d if d.is_integer() => matches!(class, Float | Str | Bytes),
        d if d.is_float() => matches!(class, Str | Bytes),
        D::Boolean => matches!(class, Int | Float | Str | Bytes),
        D::String => matches!(class, Int | Float | Bool | Bytes),
        D::Binary => matches!(class, Int | Float | Bool | Str),
        D::Date | D::Datetime | D::Duration => matches!(class, Float | Bytes),
        D::Time => matches!(class, Float | Str | Bytes),
        _ => false,
    }
}

// No keyword that changes inference beyond those `allowed`: `strict=False`, `schema=`,
// `schema_overrides=`, `infer_schema_length=`, or anything else.
fn default_strict_inference(call: &ast::ExprCall, allowed: &[&str]) -> bool {
    call.arguments
        .keywords
        .iter()
        .all(|k| match k.arg.as_ref().map(|a| a.as_str()) {
            Some("data") => true,
            Some("strict") => matches!(&k.value, Expr::BooleanLiteral(b) if b.value),
            Some(name) => allowed.contains(&name),
            None => false,
        })
}

// A column takes its dtype from its first non-null element; a later one must fit it. Measured:
// Int64 takes bool, Float64 takes int and bool, nothing else mixes.
fn dict_accepts(first: LiteralClass, later: LiteralClass) -> bool {
    use LiteralClass::{Bool, Float, Int};
    first == later || matches!((first, later), (Int, Bool) | (Float, Int) | (Float, Bool))
}

fn dict_clashes(dict: &ast::ExprDict, skip: &ast_extract::DtypeTable) -> Vec<Clash> {
    let mut clashes = Vec::new();
    for item in &dict.items {
        let Some(column) = item
            .key
            .as_ref()
            .and_then(|k| ast_extract::extract_string_literal(k))
        else {
            continue;
        };
        if skip.contains_key(column) {
            continue;
        }
        let elements = match &item.value {
            Expr::List(list) => &list.elts,
            Expr::Tuple(tuple) => &tuple.elts,
            _ => continue,
        };
        clashes.extend(column_inference_clash(column, elements));
    }
    clashes
}

fn column_inference_clash(column: &str, elements: &[Expr]) -> Option<Clash> {
    let classified: Vec<LiteralElement> = elements.iter().map(classify_literal).collect();
    if classified.contains(&LiteralElement::Unknown) {
        return None;
    }
    let mut first: Option<LiteralClass> = None;
    for (element, class) in elements.iter().zip(classified) {
        let LiteralElement::Scalar(class) = class else {
            continue;
        };
        let Some(first) = first else {
            first = Some(class);
            continue;
        };
        if !dict_accepts(first, class) {
            return Some(Clash {
                at: element.range().start(),
                code: CODE_COLUMN_TYPE_MISMATCH,
                message: format!(
                    "Column '{column}' takes its dtype from its first non-null element, {}, so this {} does not fit; polars' strict constructor raises TypeError (use one type for the column, or pass `schema=` or `strict=False`)",
                    with_article(first),
                    class.python_name()
                ),
            });
        }
    }
    None
}

// Records infer a supertype row by row, and once a str is involved the outcome depends on the
// order; without one, bytes never mix with int, float or bool.
fn records_clashes(list: &ast::ExprList) -> Vec<Clash> {
    if list.elts.len() > RECORDS_INFER_LENGTH {
        return Vec::new();
    }
    let mut columns: Vec<(String, Vec<(&Expr, LiteralElement)>)> = Vec::new();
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
            let element = (&item.value, classify_literal(&item.value));
            match columns.iter_mut().find(|(name, _)| name == key) {
                Some((_, elements)) => elements.push(element),
                None => columns.push((key.to_string(), vec![element])),
            }
        }
    }
    columns
        .into_iter()
        .filter_map(|(column, elements)| records_column_clash(&column, &elements))
        .collect()
}

fn records_column_clash(column: &str, elements: &[(&Expr, LiteralElement)]) -> Option<Clash> {
    let scalar = |class: &LiteralClass| {
        elements
            .iter()
            .any(|(_, e)| *e == LiteralElement::Scalar(*class))
    };
    if elements.iter().any(|(_, e)| *e == LiteralElement::Unknown) || scalar(&LiteralClass::Str) {
        return None;
    }
    let numeric = |e: &LiteralElement| {
        matches!(
            e,
            LiteralElement::Scalar(LiteralClass::Int | LiteralClass::Float | LiteralClass::Bool)
        )
    };
    let (mut seen_bytes, mut seen_numeric) = (None, None);
    for (expr, element) in elements {
        if *element == LiteralElement::Scalar(LiteralClass::Bytes) {
            seen_bytes.get_or_insert(*element);
        } else if numeric(element) {
            seen_numeric.get_or_insert(*element);
        }
        if let (Some(_), Some(LiteralElement::Scalar(other))) = (seen_bytes, seen_numeric) {
            return Some(Clash {
                at: expr.range().start(),
                code: CODE_COLUMN_TYPE_MISMATCH,
                message: format!(
                    "Column '{column}' mixes bytes and {} values across these records, which polars cannot build one dtype from (use one type for the column, or pass `schema=`)",
                    other.python_name()
                ),
            });
        }
    }
    None
}

fn with_article(class: LiteralClass) -> String {
    let article = if class == LiteralClass::Int {
        "an"
    } else {
        "a"
    };
    format!("{article} {}", class.python_name())
}
