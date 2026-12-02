use super::*;

impl Linter {
    // The columns of a groupby or index reduction this file's frames make, as pandas lays them
    // out: `set_index(k).reset_index()`, `df["k"].value_counts().reset_index()`,
    // `groupby(k).v.sum().reset_index()`, `groupby(k).sum().reset_index()`, and the same
    // reductions under `groupby(k, as_index=False)`.
    pub(super) fn returned_reduction_columns(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
        method: &str,
    ) -> Option<Vec<String>> {
        if method == "reset_index" {
            if !call.arguments.args.is_empty() || !call.arguments.keywords.is_empty() {
                return self.plain_reset_index(call, attr);
            }
            let Expr::Call(inner) = &*attr.value else {
                return self.plain_reset_index(call, attr);
            };
            let Expr::Attribute(inner_attr) = &*inner.func else {
                return self.plain_reset_index(call, attr);
            };
            let reduced = match inner_attr.attr.as_str() {
                "set_index" => self.set_index_reset(inner, inner_attr),
                "value_counts" => value_counts_reset(inner, inner_attr),
                _ => self.groupby_reduction(inner, true),
            };
            return reduced.or_else(|| self.plain_reset_index(call, attr));
        }
        self.groupby_reduction(call, false)
            .or_else(|| self.chained_columns(call, attr, method))
    }

    // `frame.reset_index()` of a pandas frame whose index is the default, unnamed one: `index`
    // (`level_0` when `index` is a column already, or the `names=` given) comes first. With
    // `drop=True` the columns stay as they are.
    pub(super) fn plain_reset_index(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
    ) -> Option<Vec<String>> {
        if !call.arguments.args.is_empty()
            || call.arguments.keywords.iter().any(|k| {
                k.arg
                    .as_ref()
                    .is_none_or(|a| !matches!(a.as_str(), "drop" | "names"))
            })
        {
            return None;
        }
        let base = self.returned_expr_columns(&attr.value)?;
        match keyword(call, "drop").map(|k| &k.value) {
            None => {}
            Some(Expr::BooleanLiteral(b)) if b.value => return Some(base),
            Some(Expr::BooleanLiteral(_)) => {}
            Some(_) => return None,
        }
        // Built from literal lists (every dtype known: a Series brings its own index) with no
        // index set since.
        let literal_rows = self
            .frame_dtypes_of(&attr.value)
            .is_some_and(|table| base.iter().all(|c| table.contains_key(c)));
        let default_index = literal_rows
            && match &*attr.value {
                Expr::Name(name) => {
                    self.variables
                        .get(name.id.as_str())
                        .is_some_and(|(schema, _)| {
                            !self.schema_index.contains_key(schema)
                                && !self.unknown_index.contains(schema)
                                && self.schema_set_exact(schema)
                        })
                }
                other => self.frame_order_is_known(other),
            };
        if !default_index || self.is_polars_receiver(&attr.value) {
            return None;
        }
        let name = match keyword(call, "names").map(|k| &k.value) {
            Some(given) => ast_extract::extract_string_literal(given)?.to_string(),
            None if base.iter().any(|c| c == "index") => "level_0".to_string(),
            None => "index".to_string(),
        };
        let mut columns = vec![name];
        columns.extend(base);
        Some(columns)
    }

    // `frame.set_index(keys).reset_index()`: the keys, then the frame's other columns.
    fn set_index_reset(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
    ) -> Option<Vec<String>> {
        if !call.arguments.keywords.is_empty() {
            return None;
        }
        let [keys] = &*call.arguments.args else {
            return None;
        };
        let keys = ast_extract::extract_string_list_or_single(keys)?;
        let base = self.returned_expr_columns(&attr.value)?;
        keys.iter()
            .all(|k| base.contains(k))
            .then(|| with_keys_first(&keys, &base))
    }

    // `frame.groupby(keys)<.v | [cols]>.<reduction>()`: the keys, then the reduced columns. Only
    // `as_index=False` lays the keys out as columns without a `reset_index()`.
    fn groupby_reduction(&self, call: &ast::ExprCall, reset: bool) -> Option<Vec<String>> {
        let Expr::Attribute(attr) = &*call.func else {
            return None;
        };
        if !REDUCTIONS.contains(&attr.attr.as_str()) || !call.arguments.args.is_empty() {
            return None;
        }
        // `(grouped, selected columns, whether the selection is one column: a Series)`.
        let (grouped, selected, single) = match &*attr.value {
            Expr::Call(grouped) => (grouped, None, false),
            Expr::Attribute(column) => match &*column.value {
                Expr::Call(grouped) => (grouped, Some(vec![column.attr.to_string()]), true),
                _ => return None,
            },
            Expr::Subscript(selection) => match &*selection.value {
                Expr::Call(grouped) => (
                    grouped,
                    Some(ast_extract::extract_string_list_or_single(
                        &selection.slice,
                    )?),
                    !matches!(&*selection.slice, Expr::List(_) | Expr::Tuple(_)),
                ),
                _ => return None,
            },
            _ => return None,
        };
        let Expr::Attribute(group_attr) = &*grouped.func else {
            return None;
        };
        if group_attr.attr.as_str() != "groupby" {
            return None;
        }
        let as_index_false = keyword(grouped, "as_index")
            .is_some_and(|k| matches!(&k.value, Expr::BooleanLiteral(b) if !b.value));
        // `reset_index()` of an `as_index=False` result adds an `index` column of its own.
        if (reset && as_index_false)
            || grouped
                .arguments
                .keywords
                .iter()
                .any(|k| k.arg.as_ref().is_none_or(|a| a.as_str() != "as_index"))
        {
            return None;
        }
        let keys = match &*grouped.arguments.args {
            [keys] => ast_extract::extract_string_list_or_single(keys)?,
            _ => return None,
        };
        let base = self.returned_expr_columns(&group_attr.value)?;
        if !keys.iter().all(|k| base.contains(k)) {
            return None;
        }
        // The keys are columns after `reset_index()` or with `as_index=False`, else the index.
        let keys_are_columns = reset || as_index_false;
        if single && !keys_are_columns {
            return None;
        }
        let mut out = if keys_are_columns {
            keys.clone()
        } else {
            Vec::new()
        };
        match selected {
            Some(columns) if columns.iter().all(|c| base.contains(c)) => out.extend(columns),
            Some(_) => return None,
            None => out.extend(base.iter().filter(|c| !keys.contains(c)).cloned()),
        }
        Some(out)
    }
}

fn with_keys_first(keys: &[String], base: &[String]) -> Vec<String> {
    let mut out = keys.to_vec();
    out.extend(base.iter().filter(|c| !keys.contains(c)).cloned());
    out
}

// `frame["k"].value_counts().reset_index()`: the counted column, then `count` (`proportion`
// with `normalize=True`).
fn value_counts_reset(call: &ast::ExprCall, attr: &ast::ExprAttribute) -> Option<Vec<String>> {
    let Expr::Subscript(column) = &*attr.value else {
        return None;
    };
    let name = ast_extract::extract_string_literal(&column.slice)?;
    let normalize = match keyword(call, "normalize").map(|k| &k.value) {
        None => false,
        Some(Expr::BooleanLiteral(b)) => b.value,
        Some(_) => return None,
    };
    if !call.arguments.args.is_empty()
        || call
            .arguments
            .keywords
            .iter()
            .any(|k| k.arg.as_ref().is_none_or(|a| a.as_str() != "normalize"))
    {
        return None;
    }
    let counted = if normalize { "proportion" } else { "count" };
    Some(vec![name.to_string(), counted.to_string()])
}
