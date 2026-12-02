use super::*;

// polars `GroupBy` reductions that keep every column, and those that raise on a string one.
const POLARS_GROUP_REDUCTIONS: &[&str] = &[
    "sum", "mean", "median", "min", "max", "first", "last", "n_unique",
];
const POLARS_NUMERIC_REDUCTIONS: &[&str] = &["sum", "mean", "median"];

impl Linter {
    // The columns of more frame-making calls written inline: `pd.concat([..])`, polars
    // `group_by(k).len()` / `.sum()`, pandas `join`, polars `select(pl.exclude(..))`.
    pub(super) fn chained_columns(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
        method: &str,
    ) -> Option<Vec<String>> {
        match method {
            "concat" if matches!(&*attr.value, Expr::Name(m) if matches!(m.id.as_str(), "pd" | "pandas")) => {
                self.pandas_concat_columns(call)
            }
            "len" => self.polars_group_columns(call, attr, true),
            m if POLARS_GROUP_REDUCTIONS.contains(&m) => {
                self.polars_group_columns(call, attr, false)
            }
            "join" if !self.is_polars_frame(&attr.value) => self.pandas_join_columns(call, attr),
            "select" => self.excluding_select(call, attr),
            "set_axis" => self
                .set_axis_columns(call, attr)
                .map(|(columns, _)| columns),
            _ => None,
        }
    }

    // `frame.set_axis(["x", "y"], axis=1)` of a frame whose column order is known: the new names
    // by position, and the dtype each takes from the column it replaces.
    pub(super) fn set_axis_columns(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
    ) -> Option<(Vec<String>, Vec<String>)> {
        let names = ast_extract::extract_string_list(call.arguments.args.first()?)?;
        let columns_axis = match keyword(call, "axis").map(|k| &k.value)? {
            Expr::NumberLiteral(n) => {
                matches!(&n.value, ast::Number::Int(i) if i.as_u64() == Some(1))
            }
            other => ast_extract::extract_string_literal(other) == Some("columns"),
        };
        if !columns_axis || !self.frame_order_is_known(&attr.value) {
            return None;
        }
        let (old, _) = self.expr_frame_columns(&attr.value)?;
        (old.len() == names.len()).then_some((names, old))
    }

    // `pd.concat([a, b])`: every column of any frame (`join="inner"`: those of all of them);
    // side by side with `axis=1`.
    pub(super) fn pandas_concat_columns(&self, call: &ast::ExprCall) -> Option<Vec<String>> {
        let Some(Expr::List(list)) = call.arguments.args.first() else {
            return None;
        };
        if call.arguments.keywords.iter().any(|k| {
            k.arg
                .as_ref()
                .is_none_or(|a| !matches!(a.as_str(), "axis" | "join" | "ignore_index"))
        }) {
            return None;
        }
        let mut frames = Vec::new();
        for frame in &list.elts {
            frames.push(self.returned_expr_columns(frame)?);
        }
        let side_by_side = match keyword(call, "axis").map(|k| &k.value) {
            None => false,
            Some(Expr::NumberLiteral(n)) => {
                matches!(&n.value, ast::Number::Int(i) if i.as_u64() == Some(1))
            }
            Some(axis) => ast_extract::extract_string_literal(axis) == Some("columns"),
        };
        if side_by_side {
            return Some(frames.into_iter().flatten().collect());
        }
        let inner = match keyword(call, "join").map(|k| &k.value) {
            None => false,
            Some(join) => match ast_extract::extract_string_literal(join)? {
                "inner" => true,
                "outer" => false,
                _ => return None,
            },
        };
        let first = frames.first()?.clone();
        if inner {
            return Some(
                first
                    .into_iter()
                    .filter(|c| frames.iter().all(|f| f.contains(c)))
                    .collect(),
            );
        }
        let mut columns: Vec<String> = Vec::new();
        for column in frames.into_iter().flatten() {
            if !columns.contains(&column) {
                columns.push(column);
            }
        }
        Some(columns)
    }

    // polars `frame.group_by(keys).len()` (the keys, then `len` or `name=`) and
    // `.sum()`/`.max()`/.. (the keys, then every other column).
    fn polars_group_columns(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
        counts: bool,
    ) -> Option<Vec<String>> {
        let (keys, base) = self.polars_grouped(&attr.value)?;
        let mut columns = keys.clone();
        if counts {
            let name = match keyword(call, "name").map(|k| &k.value) {
                None => "len".to_string(),
                Some(name) => ast_extract::extract_string_literal(name)?.to_string(),
            };
            columns.push(name);
        } else {
            if !call.arguments.is_empty() {
                return None;
            }
            columns.extend(base.into_iter().filter(|c| !keys.contains(c)));
        }
        Some(columns)
    }

    // `frame.group_by(keys)` of a polars frame: the keys and the frame's columns.
    fn polars_grouped(&self, expr: &Expr) -> Option<(Vec<String>, Vec<String>)> {
        let Expr::Call(group) = expr else {
            return None;
        };
        let Expr::Attribute(group_attr) = &*group.func else {
            return None;
        };
        if group_attr.attr.as_str() != "group_by" || !self.is_polars_frame(&group_attr.value) {
            return None;
        }
        let keys = ast_extract::group_by_keys(group)?;
        let base = self.returned_expr_columns(&group_attr.value)?;
        keys.iter()
            .all(|k| base.contains(k))
            .then_some((keys, base))
    }

    // pandas `left.join(right, on=k)`: the left's columns, then the right's (the right's index
    // is matched, not kept), the shared names under `lsuffix`/`rsuffix`.
    fn pandas_join_columns(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
    ) -> Option<Vec<String>> {
        let [right] = call.arguments.args.as_slice() else {
            return None;
        };
        if call.arguments.keywords.iter().any(|k| {
            k.arg
                .as_ref()
                .is_none_or(|a| !matches!(a.as_str(), "on" | "how" | "lsuffix" | "rsuffix"))
        }) {
            return None;
        }
        let left = self.returned_expr_columns(&attr.value)?;
        let right = self.returned_expr_columns(right)?;
        let suffix = |name: &str| match keyword(call, name).map(|k| &k.value) {
            None => Some(String::new()),
            Some(value) => ast_extract::extract_string_literal(value).map(str::to_string),
        };
        let (lsuffix, rsuffix) = (suffix("lsuffix")?, suffix("rsuffix")?);
        let shared = |c: &String| left.contains(c) && right.contains(c);
        if left.iter().any(shared) && lsuffix.is_empty() && rsuffix.is_empty() {
            return None;
        }
        let mut columns: Vec<String> = left
            .iter()
            .map(|c| {
                if shared(c) {
                    format!("{c}{lsuffix}")
                } else {
                    c.clone()
                }
            })
            .collect();
        columns.extend(right.iter().map(|c| {
            if shared(c) {
                format!("{c}{rsuffix}")
            } else {
                c.clone()
            }
        }));
        Some(columns)
    }

    // polars `frame.select(pl.exclude("a"))` / `select(pl.all().exclude("a"))`: the frame's
    // columns but those.
    pub(super) fn excluding_select(
        &self,
        call: &ast::ExprCall,
        attr: &ast::ExprAttribute,
    ) -> Option<Vec<String>> {
        let ([only], true) = (
            call.arguments.args.as_slice(),
            call.arguments.keywords.is_empty(),
        ) else {
            return None;
        };
        let Expr::Call(exclude) = only else {
            return None;
        };
        let Expr::Attribute(method) = &*exclude.func else {
            return None;
        };
        let from_all = match &*method.value {
            Expr::Name(m) => matches!(m.id.as_str(), "pl" | "polars"),
            Expr::Call(all) => matches!(&*all.func, Expr::Attribute(a)
                if a.attr.as_str() == "all" && matches!(&*a.value, Expr::Name(m) if matches!(m.id.as_str(), "pl" | "polars"))),
            _ => false,
        };
        if method.attr.as_str() != "exclude" || !from_all || !self.is_polars_frame(&attr.value) {
            return None;
        }
        let mut excluded = Vec::new();
        for arg in &exclude.arguments.args {
            excluded.extend(ast_extract::extract_string_list_or_single(arg)?);
        }
        let base = self.returned_expr_columns(&attr.value)?;
        Some(base.into_iter().filter(|c| !excluded.contains(c)).collect())
    }

    // polars `group_by(k).sum()` / `.mean()` / `.median()` of a frame with a string column
    // besides the keys: polars raises InvalidOperationError.
    pub(super) fn check_polars_group_reduction(
        &self,
        call: &ast::ExprCall,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Attribute(attr) = &*call.func else {
            return;
        };
        if !POLARS_NUMERIC_REDUCTIONS.contains(&attr.attr.as_str()) || !call.arguments.is_empty() {
            return;
        }
        let Some((keys, _)) = self.polars_grouped(&attr.value) else {
            return;
        };
        let Expr::Call(group) = &*attr.value else {
            return;
        };
        let Some(frame) = group.func.as_attribute_expr().map(|g| &*g.value) else {
            return;
        };
        let Some(dtypes) = self.frame_dtypes_of(frame) else {
            return;
        };
        let mut strings: Vec<&String> = dtypes
            .iter()
            .filter(|(c, d)| !keys.contains(c) && **d == ast_extract::Dtype::String)
            .map(|(c, _)| c)
            .collect();
        strings.sort();
        let Some(column) = strings.first() else {
            return;
        };
        let (line, col) = self.source_location(call.range().start());
        errors.push(LintError {
            line,
            col,
            code: CODE_COLUMN_TYPE_MISMATCH.to_string(),
            message: format!(
                "`group_by(..).{}()` reduces every column, and '{column}' is String; polars raises InvalidOperationError (select the numeric columns, or use `.agg(..)`)",
                attr.attr
            ),
            severity: "error".to_string(),
        });
    }
}
