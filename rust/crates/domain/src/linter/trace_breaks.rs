//! Where following SQL back to its text stops, said in words. Worked out only for a load whose
//! SQL could not be followed: the trace is run again, noting the innermost expression it could
//! not get past.

use super::traced_sql::Scope;
use super::*;
use ruff_text_size::Ranged;

impl Linter {
    /// Why `expr` could not be followed to a `.sql` file or literal SQL, if it could not.
    pub(super) fn sql_trace_break(&self, expr: &Expr) -> Option<String> {
        if ast_extract::extract_string_literal(expr).is_some() || expr.is_f_string_expr() {
            return None;
        }
        self.recording_breaks.set(true);
        *self.sql_break.borrow_mut() = None;
        let found = self.sql_object(&self.checked_scope(), expr, 0);
        self.recording_breaks.set(false);
        let noted = self.sql_break.borrow_mut().take();
        if found.is_some() {
            return None;
        }
        noted
    }

    pub(super) fn note_break(&self, scope: &Scope, expr: &Expr) {
        if self.sql_break.borrow().is_some() {
            return;
        }
        let what = match expr {
            // The attribute read off `self` is what failed.
            Expr::Name(n) if n.id.as_str() == "self" => return,
            Expr::Name(n) => format!("`{}` {}", n.id, self.name_break(scope, n.id.as_str())),
            Expr::Attribute(a) if self.is_rebound(&format!(".{}", a.attr)) => format!(
                "`.{}` is also set from elsewhere in the project, so it may hold other SQL",
                a.attr
            ),
            Expr::Attribute(a) => format!(
                "`.{}` could not be followed: it is set more than once, or to something the checker cannot follow",
                a.attr
            ),
            Expr::Call(_) => "a call the checker cannot follow".to_string(),
            Expr::Subscript(_) => "a subscript the checker cannot follow".to_string(),
            _ => "an expression the checker cannot follow".to_string(),
        };
        // Only the checked function's own expressions have a place in this file's source.
        let place = if scope.locals {
            let (line, _) = self.source_location(expr.range().start());
            format!("{}:{line}", self.relative(&scope.file))
        } else {
            self.relative(&scope.file)
        };
        *self.sql_break.borrow_mut() = Some(format!("{what} ({place})"));
    }

    fn name_break(&self, scope: &Scope, name: &str) -> String {
        if scope.args.contains_key(name)
            || scope.locals && self.sql_locals.get(name).is_some_and(Option::is_none)
        {
            return "is a parameter, or is bound by a loop, `with`, `:=` or unpacking".to_string();
        }
        if scope.locals && self.sql_locals.contains_key(name) {
            return "is assigned something the checker cannot follow".to_string();
        }
        if self.is_rebound(name) {
            return "is also set from elsewhere in the project, so it may hold other SQL"
                .to_string();
        }
        let Some(exports) = self.sql_exports_of(&scope.file) else {
            return "is in a module the checker has not read".to_string();
        };
        match exports.imports.get(name) {
            Some((level, module, _))
                if self.resolve_sql_module(&scope.file, *level, module).is_none() =>
            {
                format!("is imported from `{module}`, outside the project")
            }
            Some((_, module, _)) => format!(
                "is imported from `{module}`, where it is bound more than once, or to something the checker cannot follow"
            ),
            None => "is not a literal, or a `.sql` file read, the checker can follow".to_string(),
        }
    }

    // Why a SQL load's query could not be followed to its text: not when the text was found
    // (only to select `*` or to fail to parse).
    pub(super) fn untraced_sql_load(
        &mut self,
        kind: LoadKind,
        call: &ast::ExprCall,
    ) -> Option<String> {
        if kind != LoadKind::Sql || self.extract_sql_literal(call).is_some() {
            return None;
        }
        let keyword = call.arguments.keywords.iter().find(|k| {
            k.arg
                .as_ref()
                .is_some_and(|a| matches!(a.as_str(), "sql" | "query"))
        });
        let argument = keyword
            .map(|k| &k.value)
            .or_else(|| call.arguments.args.first())?;
        // `text(query)`: the query inside. A SQLAlchemy `select(...)` is no SQL text.
        let argument = match argument {
            Expr::Call(inner) => match (&*inner.func, inner.arguments.args.as_slice()) {
                (Expr::Name(f), [query]) if f.id.as_str() == "text" => query,
                (Expr::Attribute(f), [query]) if f.attr.as_str() == "text" => query,
                _ if is_orm_select(inner) => return None,
                _ => argument,
            },
            other => other,
        };
        let why = self.sql_trace_break(argument)?;
        if let Some(site) = self.untyped_sites.last_mut() {
            site.reason = format!("SQL not followed: {why}");
        }
        Some(why)
    }

    pub(super) fn untraced_sql_warning(&self, (line, col): (usize, usize), why: &str) -> LintError {
        LintError {
            line,
            col,
            code: CODE_UNTRACKED_DATAFRAME.to_string(),
            message: format!(
                "columns unknown at lint time: the SQL given here could not be followed to its text, as {why}; pass the query as a literal or as the text of a `.sql` file the checker can follow, or annotate the variable's type, e.g. `df: Annotated[pd.DataFrame, MySchema] = ...`"
            ),
            severity: "warning".to_string(),
        }
    }

    // A load handed `sql=` that cannot be followed. A frame the call is annotated to give stays
    // open, the break noted for `unverifiable-column`; else, when the result is plainly used as
    // a frame, it is an untracked frame, the warning saying where the trace stopped.
    pub(super) fn assign_untraced_load(
        &mut self,
        errors: &mut Vec<LintError>,
        assign: &ast::StmtAssign,
        (line, col): (usize, usize),
        call: &ast::ExprCall,
        certain: bool,
    ) -> bool {
        let Some(argument) = self.sql_keyword_argument(call) else {
            return false;
        };
        let Some(why) = self.sql_trace_break(argument) else {
            return false;
        };
        if certain {
            self.load_breaks.insert(line, why);
            return false;
        }
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return false;
        };
        let uses = self
            .result_uses
            .get(&self.current_function)
            .and_then(|uses| uses.get(target.id.as_str()));
        if !uses.is_some_and(|u| (u.as_frame || self.handed_to_frame(u)) && u.bindings == 1) {
            return false;
        }
        self.dataframes_total += 1;
        self.record_untyped_site(target.id.as_str(), line, col);
        if let Some(site) = self.untyped_sites.last_mut() {
            site.reason = format!("SQL not followed: {why}");
        }
        errors.push(self.untraced_sql_warning((line, col), &why));
        true
    }

    /// The SQL a call is handed by keyword, `sql=`, directly or through a call among its
    /// arguments (`QueryDto(sql=...)`).
    pub(super) fn sql_keyword_argument<'c>(&self, call: &'c ast::ExprCall) -> Option<&'c Expr> {
        let keywords = &call.arguments.keywords;
        if let Some(found) = keywords
            .iter()
            .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "sql"))
        {
            return Some(&found.value);
        }
        let mut arguments = call
            .arguments
            .args
            .iter()
            .chain(keywords.iter().map(|k| &k.value));
        arguments.find_map(|argument| match argument {
            Expr::Call(inner) => inner
                .arguments
                .keywords
                .iter()
                .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "sql"))
                .map(|k| &k.value),
            _ => None,
        })
    }
}

fn is_orm_select(call: &ast::ExprCall) -> bool {
    match &*call.func {
        Expr::Name(f) => f.id.as_str() == "select",
        Expr::Attribute(f) => f.attr.as_str() == "select",
        _ => false,
    }
}
