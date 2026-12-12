use super::dtypes::keyword_value;
use super::{
    extract_dict_literal_keys, extract_string_literal, is_filter, is_regex, is_strict, OpenColumns,
};
use ruff_python_ast::{self as ast, Expr, Stmt};

// The columns a pandera `DataFrameSchema({"a": Column(...), ...})` declares: the string keys
// of its column mapping, given first or as `columns=`. A computed key or `**spread` names
// no exact set, so it gives nothing.
pub(crate) fn dataframe_schema_columns(expr: &Expr) -> Option<Vec<String>> {
    extract_dict_literal_keys(column_mapping(expr)?)
}

// What the same schema allows beyond them: anything unless `strict`, and what its
// `Column(regex=True)` keys match.
fn dataframe_schema_open_columns(expr: &Expr) -> OpenColumns {
    let mut open = OpenColumns::default();
    if let Expr::Call(call) = expr {
        open.any = !keyword_value(call, "strict").is_some_and(is_strict);
        open.filter = keyword_value(call, "strict").is_some_and(is_filter);
    }
    for item in column_mapping(expr).iter().flat_map(|dict| &dict.items) {
        if let (Some(key), Expr::Call(column)) = (&item.key, &item.value) {
            if is_regex(column) {
                open.patterns
                    .extend(extract_string_literal(key).map(str::to_string));
            }
        }
    }
    open
}

fn column_mapping(expr: &Expr) -> Option<&ast::ExprDict> {
    let Expr::Call(call) = expr else {
        return None;
    };
    let constructor = match &*call.func {
        Expr::Name(name) => name.id.as_str(),
        Expr::Attribute(attr) => attr.attr.as_str(),
        _ => return None,
    };
    if constructor != "DataFrameSchema" {
        return None;
    }
    let mapping = call.arguments.args.first().or_else(|| {
        call.arguments
            .keywords
            .iter()
            .find(|kw| kw.arg.as_ref().is_some_and(|a| a.as_str() == "columns"))
            .map(|kw| &kw.value)
    })?;
    mapping.as_dict_expr()
}

// `NAME = DataFrameSchema({...})` (or annotated) at the top of a module: the name and the
// columns, so `NAME.validate(df)` can type its result here and in files importing `NAME`.
pub(crate) fn module_dataframe_schemas(
    body: &[Stmt],
) -> Vec<(&ast::ExprName, Vec<String>, OpenColumns)> {
    body.iter()
        .filter_map(|stmt| {
            let (target, value) = match stmt {
                Stmt::Assign(assign) if assign.targets.len() == 1 => {
                    (&assign.targets[0], &*assign.value)
                }
                Stmt::AnnAssign(ann) => (&*ann.target, ann.value.as_deref()?),
                _ => return None,
            };
            let Expr::Name(name) = target else {
                return None;
            };
            let columns = dataframe_schema_columns(value)?;
            Some((name, columns, dataframe_schema_open_columns(value)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_parser::parse_module;

    fn columns_of(source: &str) -> Vec<(String, Vec<String>)> {
        let parsed = parse_module(source).expect("parses");
        module_dataframe_schemas(&parsed.syntax().body)
            .into_iter()
            .map(|(name, cols, _)| (name.id.to_string(), cols))
            .collect()
    }

    #[test]
    fn test_should_read_the_column_keys_of_a_module_level_dataframe_schema() {
        let found = columns_of(
            "import pandera.pandas as pa\n\
             MEMBERS = pa.DataFrameSchema({\"member_id\": pa.Column(str), \"spend\": pa.Column(float)})\n\
             OTHER: pa.DataFrameSchema = DataFrameSchema(columns={\"a\": Column(int)})\n",
        );
        assert_eq!(
            found,
            vec![
                (
                    "MEMBERS".to_string(),
                    vec!["member_id".to_string(), "spend".to_string()]
                ),
                ("OTHER".to_string(), vec!["a".to_string()]),
            ]
        );
    }

    #[test]
    fn test_should_skip_a_schema_whose_columns_are_not_all_literal() {
        assert!(columns_of("S = pa.DataFrameSchema({name: pa.Column(str)})\n").is_empty());
        assert!(columns_of("S = pa.DataFrameSchema(**spec)\n").is_empty());
        assert!(columns_of("S = pa.SeriesSchema(str)\n").is_empty());
    }
}
