use super::*;

// The frame a loop's row variable comes from: `for _, row in df.iterrows()` (a Series indexed by
// the columns) or `for row in df.itertuples()` (a named tuple with a field per column).
pub(super) struct RowFrame {
    columns: Vec<String>,
    display: String,
    tuples: bool,
}

// What a named tuple from `itertuples()` has besides one field per column.
const TUPLE_MEMBERS: &[&str] = &[
    "Index",
    "count",
    "index",
    "_asdict",
    "_fields",
    "_replace",
    "_make",
    "_field_defaults",
];

// Names pandas renames to `_<position>` in an `itertuples()` row.
const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

// The literal labels the body stores into `row[..]`.
fn stored_labels(body: &[Stmt], row: &str) -> Vec<String> {
    let mut stores = Stores {
        row,
        labels: Vec::new(),
    };
    body.iter().for_each(|stmt| stores.visit_stmt(stmt));
    stores.labels
}

struct Stores<'a> {
    row: &'a str,
    labels: Vec<String>,
}

impl<'b> Visitor<'b> for Stores<'_> {
    fn visit_expr(&mut self, expr: &'b Expr) {
        let label = match expr {
            Expr::Subscript(sub)
                if sub.ctx.is_store()
                    && matches!(&*sub.value, Expr::Name(n) if n.id.as_str() == self.row) =>
            {
                ast_extract::extract_string_literal(&sub.slice)
            }
            _ => None,
        };
        self.labels.extend(label.map(str::to_string));
        ast_visitor::walk_expr(self, expr);
    }
}

impl Linter {
    // The row variable of a loop over a frame of known columns, when the body never rebinds it.
    pub(super) fn row_loop(&self, for_stmt: &ast::StmtFor) -> Option<(String, RowFrame)> {
        let Expr::Call(call) = &*for_stmt.iter else {
            return None;
        };
        let Expr::Attribute(attr) = &*call.func else {
            return None;
        };
        if !call.arguments.args.is_empty() {
            return None;
        }
        let (row, tuples) = match (attr.attr.as_str(), &*for_stmt.target) {
            ("iterrows", Expr::Tuple(pair)) if call.arguments.keywords.is_empty() => {
                match pair.elts.as_slice() {
                    [_, Expr::Name(row)] => (row.id.to_string(), false),
                    _ => return None,
                }
            }
            // `name=None` yields plain tuples, and `index=False` drops the `Index` field: only
            // the default shape is read.
            ("itertuples", Expr::Name(row)) if call.arguments.keywords.is_empty() => {
                (row.id.to_string(), true)
            }
            _ => return None,
        };
        let (mut columns, display) = self.expr_frame_columns(&attr.value)?;
        // `row["new"] = ..` on an `iterrows` row (a Series) adds that label.
        if !tuples {
            columns.extend(stored_labels(&for_stmt.body, &row));
        }
        // pandas renames a field that is no plain identifier (`_1`, ..).
        let plain = |c: &String| {
            !c.starts_with('_')
                && c != "Index"
                && !PYTHON_KEYWORDS.contains(&c.as_str())
                && c.chars().next().is_some_and(|ch| ch.is_alphabetic())
                && c.chars().all(|ch| ch.is_alphanumeric() || ch == '_')
        };
        if tuples && !columns.iter().all(plain) {
            return None;
        }
        if super::loop_reads::rebinds_any(&for_stmt.body, std::slice::from_ref(&row)) {
            return None;
        }
        Some((
            row,
            RowFrame {
                columns,
                display: format!("the rows of {display}"),
                tuples,
            },
        ))
    }

    // `row["zz"]` of an `iterrows()` row.
    pub(super) fn check_row_subscript(
        &self,
        subscript: &ast::ExprSubscript,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Name(name) = &*subscript.value else {
            return;
        };
        let Some(frame) = self.row_frames.get(name.id.as_str()).filter(|f| !f.tuples) else {
            return;
        };
        let Some(column) = ast_extract::extract_string_literal(&subscript.slice) else {
            return;
        };
        if !frame.columns.iter().any(|c| c == column) {
            self.report_unknown_column(
                column,
                &frame.columns,
                &frame.display,
                subscript.range().start(),
                errors,
            );
        }
    }

    // `row.zz` of an `itertuples()` row.
    pub(super) fn check_row_attribute(
        &self,
        attr: &ast::ExprAttribute,
        errors: &mut Vec<LintError>,
    ) {
        let Expr::Name(name) = &*attr.value else {
            return;
        };
        let Some(frame) = self.row_frames.get(name.id.as_str()).filter(|f| f.tuples) else {
            return;
        };
        let field = attr.attr.as_str();
        if !frame.columns.iter().any(|c| c == field) && !TUPLE_MEMBERS.contains(&field) {
            self.report_unknown_column(
                field,
                &frame.columns,
                &frame.display,
                attr.range().start(),
                errors,
            );
        }
    }
}
