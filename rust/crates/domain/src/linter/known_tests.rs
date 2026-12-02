use super::*;

impl Linter {
    // Inside a function, a name still bound to what it held on entry: a frame of the enclosing
    // scope.
    pub(super) fn outer_frame(&self, name: &str) -> bool {
        self.closure_mark
            .is_some_and(|mark| !self.variables.changed_since(mark, name))
    }

    // The value of an `if` test that is certain: `"a" in df.columns` of a frame whose columns are
    // known, or a test the values the unrolled loops around it bind decide.
    pub(super) fn known_test(&self, test: &Expr) -> Option<bool> {
        let environment = if self.unrolled_loops == 0 {
            HashMap::new()
        } else {
            self.unrolled_environment()
        };
        let resolver = static_eval::LoopNames {
            bound: &environment,
        };
        let evaluator = static_eval::Evaluator::new(&resolver);
        if let Some(held) = self.known_identity(test) {
            return Some(held);
        }
        if let Some(held) = self.known_membership(test, &evaluator) {
            return Some(held);
        }
        if self.unrolled_loops == 0 {
            return None;
        }
        match evaluator.eval(test)? {
            static_eval::Value::Bool(value) => Some(value),
            _ => None,
        }
    }

    // `name in df.columns`, `name in df`, `name not in ..` of a name a frame whose columns are
    // known exactly (a literal or `schema=` frame) lacks.
    fn known_membership(&self, test: &Expr, evaluator: &static_eval::Evaluator) -> Option<bool> {
        let Expr::Compare(compare) = test else {
            return None;
        };
        let ([op], [left, container]) = (&*compare.ops, &*compare.operands) else {
            return None;
        };
        let negated = match op {
            ast::CmpOp::In => false,
            ast::CmpOp::NotIn => true,
            _ => return None,
        };
        let frame = match container {
            Expr::Attribute(attr) if attr.attr.as_str() == "columns" => &*attr.value,
            name @ Expr::Name(_) => name,
            _ => return None,
        };
        let substituted = self.unrolled_frame(frame);
        let frame = substituted.as_ref().unwrap_or(frame);
        let static_eval::Value::Str(column) = evaluator.eval(left)? else {
            return None;
        };
        // Only absence is decided: a tracked column list may hold more than the frame (`df[cols]`
        // keeps every column), and one written where the checker does not follow (a helper, a
        // container) may hold less.
        let (columns, _) = self.expr_frame_columns(frame)?;
        if columns.contains(&column) || !self.columns_certain(frame) {
            return None;
        }
        Some(negated)
    }

    // A frame whose tracked column list is exactly its columns: built exact, and not written
    // since in a way the checker does not follow.
    fn columns_certain(&self, frame: &Expr) -> bool {
        let Expr::Name(name) = frame else {
            return self.frame_order_is_known(frame) && self.frame_dtypes_of(frame).is_some();
        };
        let Some((schema, _)) = self.variables.get(name.id.as_str()) else {
            return false;
        };
        let closure = self
            .closure_mark
            .is_some_and(|mark| !self.variables.changed_since(mark, name.id.as_str()));
        !closure && self.schema_set_exact(schema) && !self.unfollowed_writes.contains(schema)
    }

    pub(super) fn schema_set_exact(&self, schema: &str) -> bool {
        self.ordered_schemas.contains(schema)
            || self.exact_schemas.contains(schema)
            || self.exact_sets.contains(schema)
    }

    // The frame a loop variable stands for in the current pass of an unrolled loop over frames.
    pub(super) fn unrolled_frame(&self, expr: &Expr) -> Option<Expr> {
        let Expr::Name(name) = expr else {
            return None;
        };
        let frame = self
            .unrolled_frames
            .iter()
            .rev()
            .find_map(|frames| frames.get(name.id.as_str()))?;
        let mut renamed = name.clone();
        renamed.id = frame.as_str().into();
        Some(Expr::Name(renamed))
    }

    // `d is train` / `d is not train` in a pass of a loop over frames: the same name is the same
    // frame; another frame tracked apart, and no alias of it, is not.
    pub(super) fn known_identity(&self, test: &Expr) -> Option<bool> {
        let Expr::Compare(compare) = test else {
            return None;
        };
        let ([op], [Expr::Name(left), Expr::Name(right)]) = (&*compare.ops, &*compare.operands)
        else {
            return None;
        };
        let negated = match op {
            ast::CmpOp::Is => false,
            ast::CmpOp::IsNot => true,
            _ => return None,
        };
        let frames = self.unrolled_frames.last()?;
        let actual = frames.get(left.id.as_str())?;
        let other = right.id.as_str();
        if actual == other {
            return Some(!negated);
        }
        let apart = |a: &str, b: &str| {
            let (Some(x), Some(y)) = (self.variables.get(a), self.variables.get(b)) else {
                return false;
            };
            let grouped = matches!((self.alias_groups.get(a), self.alias_groups.get(b)), (Some(g), Some(h)) if g == h);
            x.0 != y.0 && !grouped
        };
        apart(actual, other).then_some(negated)
    }
}

impl Linter {
    // `while "a" in df.columns: ...` with no `break`: the loop ends only once `df` lacks `a`.
    pub(super) fn refine_after_while(&mut self, while_stmt: &ast::StmtWhile) {
        let Expr::Compare(compare) = &*while_stmt.test else {
            return;
        };
        let ([ast::CmpOp::In], [left, container]) = (&*compare.ops, &*compare.operands) else {
            return;
        };
        let Some(column) = ast_extract::extract_string_literal(left) else {
            return;
        };
        let frame = match container {
            Expr::Attribute(attr) if attr.attr.as_str() == "columns" => &*attr.value,
            other => other,
        };
        let Expr::Name(name) = frame else {
            return;
        };
        if breaks_out(&while_stmt.body) {
            return;
        }
        let Some((schema, line)) = self.variables.get(name.id.as_str()).cloned() else {
            return;
        };
        if self.schema_is_unresolved(&schema) {
            return;
        }
        let Some(columns) = self.schemas.get(&schema).cloned() else {
            return;
        };
        if !columns.iter().any(|c| c == column) {
            return;
        }
        let kept: Vec<String> = columns.into_iter().filter(|c| c != column).collect();
        let dtypes = self.schema_frame_dtypes(&schema);
        let copy = self.make_inferred_schema(kept, name.id.as_str(), line);
        if let Some(mut table) = dtypes {
            table.remove(column);
            self.frame_dtypes.insert(copy.clone(), table);
        }
        self.variables.insert(name.id.to_string(), (copy, line));
    }
}

// A `break` that leaves this loop: one not inside a nested loop or function.
fn breaks_out(body: &[Stmt]) -> bool {
    body.iter().any(|stmt| match stmt {
        Stmt::Break(_) => true,
        Stmt::If(s) => {
            breaks_out(&s.body) || s.elif_else_clauses.iter().any(|c| breaks_out(&c.body))
        }
        Stmt::With(s) => breaks_out(&s.body),
        Stmt::Try(s) => {
            breaks_out(&s.body)
                || breaks_out(&s.orelse)
                || breaks_out(&s.finalbody)
                || s.handlers.iter().any(|h| {
                    let ast::ExceptHandler::ExceptHandler(h) = h;
                    breaks_out(&h.body)
                })
        }
        Stmt::Match(s) => s.cases.iter().any(|c| breaks_out(&c.body)),
        _ => false,
    })
}
