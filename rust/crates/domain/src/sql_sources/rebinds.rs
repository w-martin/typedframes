//! Ways a block binds a name besides a plain assignment, for `flow` to forget it by.

use super::*;
use ruff_python_ast::visitor::{self as ast_visitor, Visitor as _};
use std::collections::HashSet;

/// The names `stmt`'s own expressions bind by `:=`, including inside comprehensions, but not
/// those of the statements it holds.
pub(super) fn walrus_targets(stmt: &Stmt) -> Vec<&str> {
    struct Targets<'a> {
        top: bool,
        found: Vec<&'a str>,
    }
    impl<'a> ast_visitor::Visitor<'a> for Targets<'a> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            if std::mem::take(&mut self.top) {
                ast_visitor::walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &'a Expr) {
            match expr {
                Expr::Lambda(_) => return,
                Expr::Named(n) => {
                    if let Expr::Name(name) = &*n.target {
                        self.found.push(name.id.as_str());
                    }
                }
                _ => {}
            }
            ast_visitor::walk_expr(self, expr);
        }
    }
    // Most statements hold no `:=`; only those that may are walked.
    if !matches!(
        stmt,
        Stmt::Expr(_)
            | Stmt::Assign(_)
            | Stmt::AnnAssign(_)
            | Stmt::AugAssign(_)
            | Stmt::If(_)
            | Stmt::While(_)
            | Stmt::For(_)
            | Stmt::With(_)
            | Stmt::Match(_)
            | Stmt::Return(_)
    ) {
        return Vec::new();
    }
    let mut targets = Targets {
        top: true,
        found: Vec::new(),
    };
    targets.visit_stmt(stmt);
    targets.found
}

/// The names a `match`'s cases capture.
pub(super) fn captured_by_cases(stmt: &Stmt) -> Vec<&str> {
    struct Captures<'a>(Vec<&'a str>);
    impl<'a> ast_visitor::Visitor<'a> for Captures<'a> {
        fn visit_pattern(&mut self, pattern: &'a ast::Pattern) {
            let name = match pattern {
                ast::Pattern::MatchAs(p) => p.name.as_ref(),
                ast::Pattern::MatchStar(p) => p.name.as_ref(),
                ast::Pattern::MatchMapping(p) => p.rest.as_ref(),
                _ => None,
            };
            self.0.extend(name.map(|n| n.as_str()));
            ast_visitor::walk_pattern(self, pattern);
        }
    }
    let Stmt::Match(m) = stmt else {
        return Vec::new();
    };
    let mut captures = Captures(Vec::new());
    for case in &m.cases {
        captures.visit_pattern(&case.pattern);
    }
    captures.0
}

/// The names functions nested in `body` declare `global` or `nonlocal`.
pub(super) fn set_from_inside(body: &[Stmt]) -> HashSet<String> {
    struct Declared {
        depth: usize,
        found: HashSet<String>,
    }
    impl<'a> ast_visitor::Visitor<'a> for Declared {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            match stmt {
                Stmt::FunctionDef(_) => {
                    self.depth += 1;
                    ast_visitor::walk_stmt(self, stmt);
                    self.depth -= 1;
                    return;
                }
                Stmt::Global(g) if self.depth > 0 => {
                    self.found.extend(g.names.iter().map(ToString::to_string));
                }
                Stmt::Nonlocal(n) if self.depth > 0 => {
                    self.found.extend(n.names.iter().map(ToString::to_string));
                }
                _ => {}
            }
            ast_visitor::walk_stmt(self, stmt);
        }
    }
    let mut declared = Declared {
        depth: 0,
        found: HashSet::new(),
    };
    for stmt in body {
        declared.visit_stmt(stmt);
    }
    declared.found
}

/// How a module spells the standard library's `dataclass` (`dataclass`, `dc`,
/// `dataclasses.dataclass`): imported from `dataclasses` and bound nowhere else.
pub(crate) fn dataclass_spellings(body: &[Stmt]) -> Vec<String> {
    let imports_it = body.iter().any(|stmt| match stmt {
        Stmt::ImportFrom(i) => i.module.as_ref().is_some_and(|m| m == "dataclasses"),
        Stmt::Import(i) => i.names.iter().any(|a| a.name.as_str() == "dataclasses"),
        _ => false,
    });
    if !imports_it {
        return Vec::new();
    }
    let mut counts = HashMap::new();
    super::refs::count_bindings(body, false, &mut counts);
    let once = |name: &str| counts.get(name) == Some(&1);
    let mut found = Vec::new();
    for stmt in body {
        match stmt {
            Stmt::ImportFrom(i)
                if i.level == 0 && i.module.as_ref().is_some_and(|m| m == "dataclasses") =>
            {
                let names = i.names.iter().filter(|a| a.name.as_str() == "dataclass");
                for alias in names {
                    let local = alias.asname.as_ref().unwrap_or(&alias.name).as_str();
                    if once(local) {
                        found.push(local.to_string());
                    }
                }
            }
            Stmt::Import(i) => {
                for alias in i.names.iter().filter(|a| a.name.as_str() == "dataclasses") {
                    let local = alias.asname.as_ref().unwrap_or(&alias.name).as_str();
                    if once(local) {
                        found.push(format!("{local}.dataclass"));
                    }
                }
            }
            _ => {}
        }
    }
    found
}
