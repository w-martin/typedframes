use super::*;

const POLARS_DTYPES: &[&str] = &[
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Int128",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "UInt128",
    "Float16",
    "Float32",
    "Float64",
    "Decimal",
    "Boolean",
    "String",
    "Utf8",
    "Binary",
    "Date",
    "Datetime",
    "Time",
    "Duration",
    "Categorical",
    "Enum",
    "List",
    "Array",
    "Struct",
    "Object",
    "Null",
];

/// `pl.Int64`, `pl.Datetime("us")`, `pl.List(pl.String)`: a polars dtype.
pub(crate) fn is_polars_dtype(expr: &Expr) -> bool {
    let target = match expr {
        Expr::Call(call) => &*call.func,
        other => other,
    };
    matches!(target, Expr::Attribute(a)
        if POLARS_DTYPES.contains(&a.attr.as_str())
            && matches!(&*a.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars")))
}

/// The columns of a schema class in pyrefly's form, in declared order with their dtypes: no
/// base, keyword or decorator, and a body of only `name: <polars dtype>` (plus a docstring).
pub(crate) fn dtype_class_columns(class_def: &ast::StmtClassDef) -> Option<Vec<(String, &Expr)>> {
    if !class_def.bases().is_empty()
        || !class_def.keywords().is_empty()
        || !class_def.decorator_list.is_empty()
    {
        return None;
    }
    let mut columns: Vec<(String, &Expr)> = Vec::new();
    for (i, stmt) in class_def.body.iter().enumerate() {
        match stmt {
            Stmt::Expr(e) if i == 0 && matches!(&*e.value, Expr::StringLiteral(_)) => {}
            Stmt::AnnAssign(ann) if ann.value.is_none() && is_polars_dtype(&ann.annotation) => {
                let Expr::Name(target) = &*ann.target else {
                    return None;
                };
                if columns.iter().any(|(name, _)| name == target.id.as_str()) {
                    return None;
                }
                columns.push((target.id.to_string(), &*ann.annotation));
            }
            _ => return None,
        }
    }
    (!columns.is_empty()).then_some(columns)
}

/// Names a schema class lists that a frame need not have: each `ColumnSet`/`ColumnGroup`'s own
/// name, and the members of a `regex=True` set or field, which are patterns.
pub(crate) fn class_unrequired_columns(class_def: &ast::StmtClassDef) -> Vec<String> {
    let mut names = Vec::new();
    for stmt in &class_def.body {
        let (target, value) = match stmt {
            Stmt::AnnAssign(ann) => (&*ann.target, ann.value.as_deref()),
            Stmt::Assign(assign) => match assign.targets.as_slice() {
                [target] => (target, Some(&*assign.value)),
                _ => continue,
            },
            _ => continue,
        };
        let (Expr::Name(name), Some(Expr::Call(call))) = (target, value) else {
            continue;
        };
        let constructor = match &*call.func {
            Expr::Name(n) => n.id.as_str(),
            Expr::Attribute(a) => a.attr.as_str(),
            _ => continue,
        };
        if constructor == "Field" && is_regex(call) {
            names.extend(
                dtypes::keyword_value(call, "alias")
                    .and_then(extract_string_literal)
                    .map(str::to_string),
            );
        }
        if !matches!(constructor, "ColumnSet" | "ColumnGroup") {
            continue;
        }
        names.push(name.id.to_string());
        let keyword = |k: &str| {
            call.arguments
                .keywords
                .iter()
                .find(|kw| kw.arg.as_ref().map(|a| a.as_str()) == Some(k))
                .map(|kw| &kw.value)
        };
        let regex = matches!(keyword("regex"), Some(Expr::BooleanLiteral(b)) if b.value);
        if let (true, Some(Expr::List(members))) = (regex, keyword("members")) {
            names.extend(
                members
                    .elts
                    .iter()
                    .filter_map(extract_string_literal)
                    .map(str::to_string),
            );
        }
    }
    names
}
