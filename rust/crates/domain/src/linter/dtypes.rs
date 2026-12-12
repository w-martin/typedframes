use super::*;
use ast_extract::DtypeTable;
use dtype_sources::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Library {
    Polars,
    Pandas,
}

// Methods that keep every remaining column's dtype.
const DTYPE_KEEPING_METHODS: &[&str] = &[
    "filter",
    "query",
    "head",
    "tail",
    "sample",
    "sort",
    "sort_values",
    "reset_index",
    "nlargest",
    "nsmallest",
    "dropna",
    "drop_nulls",
    "slice",
    "limit",
    "unique",
    "drop_duplicates",
    "reverse",
    "lazy",
    "collect",
    "clone",
    "copy",
    "rechunk",
    "drop",
    "shrink_to_fit",
    "with_row_index",
    "with_row_count",
    "top_k",
    "bottom_k",
    "gather_every",
    "set_sorted",
];

// What a statement's right-hand side is known to be, read before the statement rebinds names.
pub(super) struct FrameFacts {
    dtypes: Option<DtypeTable>,
    ordered: bool,
    base: Option<String>,
    // The target's own schema before the statement.
    before: Option<String>,
}

impl Linter {
    // The dtypes known for a frame: of the schema it is bound to, or of a constructor, load or
    // chain of methods written in place. `None` once anything may have written to it.
    pub(super) fn frame_dtypes_of(&self, frame: &Expr) -> Option<DtypeTable> {
        match frame {
            Expr::Name(name) => match self.variables.get(name.id.as_str()) {
                Some(_)
                    if self.closure_mark.is_some_and(|mark| {
                        !self.variables.changed_since(mark, name.id.as_str())
                    }) =>
                {
                    None
                }
                Some((schema, _)) => self.schema_frame_dtypes(schema),
                None => self.untracked_dtypes.get(name.id.as_str()).cloned(),
            },
            Expr::Call(call) => {
                if let Expr::Attribute(attr) = &*call.func {
                    if let Some(base) = self.frame_dtypes_of(&attr.value) {
                        return self.derived_dtypes(attr.attr.as_str(), call, &base);
                    }
                }
                self.source_dtypes(call)
                    .or_else(|| self.concat_dtypes(call))
            }
            Expr::Subscript(sub) => self.subscript_dtypes(sub),
            _ => None,
        }
    }

    pub(super) fn schema_frame_dtypes(&self, schema: &str) -> Option<DtypeTable> {
        if self.dtype_unknown.contains(schema) {
            return None;
        }
        if let Some(table) = self.frame_dtypes.get(schema) {
            return Some(table.clone());
        }
        let declared = self.declared_dtypes.get(schema)?;
        Some(
            declared
                .iter()
                .filter_map(|(column, d)| d.exact().map(|dtype| (column.clone(), dtype)))
                .collect(),
        )
    }

    // `df[["a", "b"]]`, a row mask `df[df["a"] > 0]`, `df.loc[mask]`, `df.loc[mask, ["a"]]`.
    fn subscript_dtypes(&self, sub: &ast::ExprSubscript) -> Option<DtypeTable> {
        let restrict = |base: DtypeTable, columns: &Expr| {
            let names = ast_extract::extract_string_list(columns)?;
            Some(
                base.into_iter()
                    .filter(|(c, _)| names.contains(c))
                    .collect::<DtypeTable>(),
            )
        };
        if let Expr::Attribute(attr) = &*sub.value {
            if attr.attr.as_str() == "loc" {
                let base = self.frame_dtypes_of(&attr.value)?;
                return match &*sub.slice {
                    Expr::Tuple(t) if t.elts.len() == 2 => restrict(base, &t.elts[1]),
                    Expr::Tuple(_) => None,
                    _ => Some(base),
                };
            }
        }
        let base = self.frame_dtypes_of(&sub.value)?;
        match &*sub.slice {
            columns @ Expr::List(_) => restrict(base, columns),
            Expr::Slice(_)
            | Expr::Compare(_)
            | Expr::BoolOp(_)
            | Expr::UnaryOp(_)
            | Expr::BinOp(_) => Some(base),
            _ => None,
        }
    }

    // `pl.concat([a, b])` / `pd.concat([a, b])` stacked vertically: the columns every frame has
    // with one dtype, when they all have the same columns.
    fn concat_dtypes(&self, call: &ast::ExprCall) -> Option<DtypeTable> {
        let frames = vertical_concat_frames(call)?;
        let mut tables = Vec::new();
        let mut columns: Option<Vec<String>> = None;
        for frame in frames {
            let (mut cols, _) = self.expr_frame_columns(frame)?;
            cols.sort();
            if columns.as_ref().is_some_and(|c| *c != cols) {
                return None;
            }
            columns = Some(cols);
            tables.push(self.frame_dtypes_of(frame)?);
        }
        let (first, rest) = tables.split_first()?;
        Some(
            first
                .iter()
                .filter(|(c, d)| rest.iter().all(|t| t.get(*c) == Some(d)))
                .map(|(c, d)| (c.clone(), *d))
                .collect(),
        )
    }

    // Before a `target = <value>` statement runs: the dtypes and order its value has.
    pub(super) fn frame_facts_before(&self, stmt: &Stmt) -> Option<FrameFacts> {
        let Stmt::Assign(assign) = stmt else {
            return None;
        };
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return None;
        };
        if !matches!(&*assign.value, Expr::Call(_) | Expr::Subscript(_)) {
            return None;
        }
        let base = match &*assign.value {
            Expr::Call(call) => match &*call.func {
                Expr::Attribute(attr) => match &*attr.value {
                    Expr::Name(receiver) => self
                        .variables
                        .get(receiver.id.as_str())
                        .map(|(schema, _)| schema.clone()),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        Some(FrameFacts {
            dtypes: self.frame_dtypes_of(&assign.value),
            ordered: self.frame_order_is_known(&assign.value),
            base,
            before: self
                .variables
                .get(target.id.as_str())
                .map(|(schema, _)| schema.clone()),
        })
    }

    // After it ran: a fresh inferred schema for `target` takes those facts.
    // `df = df.astype(..)` / `df.cast(..)` keeps the receiver's columns but not its dtypes; the
    // name moves to a copy of its schema so other names bound to it keep theirs.
    fn rebind_changed_dtypes(&mut self, name: &str, schema: &str, dtypes: Option<DtypeTable>) {
        let columns = match self.schemas.get(schema) {
            Some(columns) if !self.unresolved_schemas.contains(schema) => columns.clone(),
            _ => return,
        };
        let dtypes = dtypes.map(|mut table| {
            table.retain(|column, _| columns.contains(column));
            table
        });
        if dtypes == self.schema_frame_dtypes(schema) {
            return;
        }
        let Some((_, line)) = self.variables.get(name).cloned() else {
            return;
        };
        let copy = self.make_inferred_schema(columns, name, line);
        for set in [&mut self.ordered_schemas, &mut self.exact_schemas] {
            if set.contains(schema) {
                set.insert(copy.clone());
            }
        }
        if let Some(origin) = self.schema_origins.get(schema).cloned() {
            self.schema_origins.insert(copy.clone(), origin);
        }
        match dtypes {
            Some(table) => {
                self.frame_dtypes.insert(copy.clone(), table);
            }
            None => {
                self.dtype_unknown.insert(copy.clone());
            }
        }
        self.variables.insert(name.to_string(), (copy, line));
    }

    pub(super) fn apply_frame_facts(&mut self, stmt: &Stmt, facts: Option<FrameFacts>) {
        let Some(facts) = facts else {
            return;
        };
        let Stmt::Assign(assign) = stmt else {
            return;
        };
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return;
        };
        let Some((schema, _)) = self.variables.get(target.id.as_str()).cloned() else {
            if let Some(table) = facts.dtypes {
                self.untracked_dtypes.insert(target.id.to_string(), table);
            }
            return;
        };
        if !schema.starts_with("__inferred_") {
            return;
        }
        if Some(&schema) == facts.base.as_ref() || Some(&schema) == facts.before.as_ref() {
            self.rebind_changed_dtypes(target.id.as_str(), &schema, facts.dtypes);
            return;
        }
        if facts.ordered {
            self.ordered_schemas.insert(schema.clone());
        }
        if let Some(mut table) = facts.dtypes {
            if let Some(columns) = self.schemas.get(&schema) {
                table.retain(|column, _| columns.contains(column));
            }
            self.frame_dtypes.insert(schema, table);
        }
    }

    // `w = src`: the same frame under another name, until either is written to (see
    // `forget_other_aliases`).
    pub(super) fn bind_frame_alias(&mut self, stmt: &Stmt) {
        let Stmt::Assign(assign) = stmt else {
            return;
        };
        let ([Expr::Name(target)], Expr::Name(source)) =
            (assign.targets.as_slice(), &*assign.value)
        else {
            return;
        };
        if target.id == source.id {
            return;
        }
        if let Some(binding) = self.variables.get(source.id.as_str()).cloned() {
            self.variables.insert(target.id.to_string(), binding);
        } else if let Some(open) = self.open_frames.get(source.id.as_str()).cloned() {
            self.open_frames.insert(target.id.to_string(), open);
        } else {
            return;
        }
        self.join_alias_group(source.id.as_str(), target.id.as_str());
    }

    pub(super) fn join_alias_group(&mut self, source: &str, target: &str) {
        if source == target {
            return;
        }
        let group = match self.alias_groups.get(source) {
            Some(group) => *group,
            None => {
                self.next_alias_group += 1;
                self.alias_groups
                    .insert(source.to_string(), self.next_alias_group);
                self.next_alias_group
            }
        };
        self.alias_groups.insert(target.to_string(), group);
    }

    // A constructor or load: `pl.DataFrame({..})`, `pd.DataFrame({..})`,
    // `pl.read_csv(.., schema_overrides={..})`, `pd.read_csv(.., dtype={..})`.
    fn source_dtypes(&self, call: &ast::ExprCall) -> Option<DtypeTable> {
        let (module, function) = match &*call.func {
            Expr::Attribute(attr) => match &*attr.value {
                Expr::Name(module) => (Some(module.id.as_str()), attr.attr.as_str()),
                _ => return None,
            },
            Expr::Name(name) => (None, name.id.as_str()),
            _ => return None,
        };
        let library = match module {
            Some("pl" | "polars") => Library::Polars,
            Some("pd" | "pandas") => Library::Pandas,
            None if self.polars_only_file => Library::Polars,
            _ => return None,
        };
        match (library, function) {
            (Library::Polars, "DataFrame" | "LazyFrame" | "from_dict") => {
                polars_constructor_dtypes(call)
            }
            (Library::Pandas, "DataFrame") => pandas_constructor_dtypes(call),
            (Library::Polars, f) if LOAD_FUNCTIONS.contains(&f) => polars_load_dtypes(call),
            (Library::Pandas, "read_csv" | "read_table" | "read_excel") => {
                let dtype = keyword(call, "dtype")?;
                ast_extract::dtype_mapping(&dtype.value, ast_extract::pandas_dtype)
            }
            _ => None,
        }
    }

    // A method of a frame whose dtypes are `base`.
    fn derived_dtypes(
        &self,
        method: &str,
        call: &ast::ExprCall,
        base: &DtypeTable,
    ) -> Option<DtypeTable> {
        match method {
            m if DTYPE_KEEPING_METHODS.contains(&m) => Some(base.clone()),
            "fill_null" if keyword(call, "strategy").is_some() => Some(base.clone()),
            "fillna" => super::dtype_sources::fillna_dtypes(call, base),
            "set_axis" => {
                let attr = call.func.as_attribute_expr()?;
                let (names, old) = self.set_axis_columns(call, attr)?;
                Some(
                    names
                        .into_iter()
                        .zip(old)
                        .filter_map(|(new, old)| base.get(&old).map(|d| (new, *d)))
                        .collect(),
                )
            }
            // The `GroupBy` a `group_by(..)` returns carries the frame's dtypes on to its `agg`.
            "group_by" => Some(base.clone()),
            "agg" => agg_dtypes(call, base),
            "rename" => {
                let mapping = ast_extract::extract_rename_mapping(call)?;
                Some(
                    base.iter()
                        .map(|(column, dtype)| {
                            (mapping.get(column).unwrap_or(column).clone(), *dtype)
                        })
                        .collect(),
                )
            }
            "select" => select_dtypes(call, base),
            "with_columns" => with_columns_dtypes(call, base),
            "assign" => {
                let mut table = base.clone();
                for name in ast_extract::assign_output_names(call)? {
                    table.remove(&name);
                }
                Some(table)
            }
            "cast" | "astype" => {
                let read = if method == "cast" {
                    ast_extract::polars_dtype
                } else {
                    ast_extract::pandas_dtype
                };
                cast_dtypes(call, base, read)
            }
            "join" => self.join_dtypes(call, base),
            "merge" => self.merge_dtypes(call, base),
            _ => None,
        }
    }

    // polars `left.join(right, on=..)`: each side's columns keep their dtypes, the right's
    // under their suffixed name where the left has the name too.
    fn join_dtypes(&self, call: &ast::ExprCall, left: &DtypeTable) -> Option<DtypeTable> {
        let right_expr = call
            .arguments
            .args
            .first()
            .or_else(|| keyword(call, "other").map(|k| &k.value))?;
        let right = self.frame_dtypes_of(right_expr)?;
        let (left_cols, _) = self.expr_frame_columns(&call.func.as_attribute_expr()?.value)?;
        let (right_cols, _) = self.expr_frame_columns(right_expr)?;
        let JoinOutcome::Joined(join) = Self::polars_join_outcome(&left_cols, &right_cols, call)?
        else {
            return None;
        };
        match keyword(call, "how").map(|k| &k.value) {
            None => {}
            Some(how) => match ast_extract::extract_string_literal(how)? {
                "inner" | "left" => {}
                "semi" | "anti" => return Some(left.clone()),
                _ => return None,
            },
        }
        let suffix = match keyword(call, "suffix").map(|k| &k.value) {
            None => "_right".to_string(),
            Some(value) => ast_extract::extract_string_literal(value)?.to_string(),
        };
        let mut table = left.clone();
        for column in right_cols.iter().filter(|c| !join.right_keys.contains(c)) {
            let output = if left_cols.contains(column) {
                format!("{column}{suffix}")
            } else {
                column.clone()
            };
            match right.get(column) {
                Some(dtype) => table.insert(output, *dtype),
                None => table.remove(&output),
            };
        }
        Some(table)
    }

    // pandas `left.merge(right, on=..)`, inner: a left merge fills unmatched rows with NaN, which
    // turns an int column float. Clashing names take the `_x`/`_y` suffixes.
    fn merge_dtypes(&self, call: &ast::ExprCall, left: &DtypeTable) -> Option<DtypeTable> {
        let right_expr = call
            .arguments
            .args
            .first()
            .or_else(|| keyword(call, "right").map(|k| &k.value))?;
        let how = keyword(call, "how").map(|k| ast_extract::extract_string_literal(&k.value));
        if !matches!(how, None | Some(Some("inner"))) {
            return None;
        }
        if keyword(call, "suffixes").is_some() || call.arguments.args.len() > 1 {
            return None;
        }
        let keys = ast_extract::extract_string_list_or_single(&keyword(call, "on")?.value)?;
        let right = self.frame_dtypes_of(right_expr)?;
        let (left_cols, _) = self.expr_frame_columns(&call.func.as_attribute_expr()?.value)?;
        let (right_cols, _) = self.expr_frame_columns(right_expr)?;
        let mut table = DtypeTable::new();
        for column in &left_cols {
            let name = if !keys.contains(column) && right_cols.contains(column) {
                format!("{column}_x")
            } else {
                column.clone()
            };
            let dtype = match (left.get(column), keys.contains(column)) {
                (Some(d), true) => (right.get(column) == Some(d)).then_some(*d),
                (d, false) => d.copied(),
                (None, true) => None,
            };
            if let Some(dtype) = dtype {
                table.insert(name, dtype);
            }
        }
        for column in right_cols.iter().filter(|c| !keys.contains(c)) {
            let name = if left_cols.contains(column) {
                format!("{column}_y")
            } else {
                column.clone()
            };
            if let Some(dtype) = right.get(column) {
                table.insert(name, *dtype);
            }
        }
        Some(table)
    }
}
