//! Names a store's origin is read with: the linter reads the origin at module level, so a
//! local or parameter that shadows a module-level name there would be read as that name.

use super::*;
use crate::fast_hash::FastSet;

/// The names a module binds outside its functions and classes, and whether a star import may
/// bind any other.
pub(super) struct ModuleNames<'a> {
    names: FastSet<&'a str>,
    star: bool,
}

impl<'a> ModuleNames<'a> {
    pub(super) fn of(body: &'a [Stmt]) -> Self {
        let mut found = Self {
            names: FastSet::default(),
            star: false,
        };
        for stmt in body {
            ast_visitor::Visitor::visit_stmt(&mut found, stmt);
        }
        found
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.star || self.names.contains(name)
    }
}

impl<'a> ast_visitor::Visitor<'a> for ModuleNames<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => {
                self.names.insert(f.name.as_str());
                return;
            }
            Stmt::ClassDef(c) => {
                self.names.insert(c.name.as_str());
                return;
            }
            Stmt::Import(i) => {
                for alias in &i.names {
                    let bound = alias.asname.as_ref().unwrap_or(&alias.name).as_str();
                    self.names.insert(bound.split('.').next().unwrap_or(bound));
                }
            }
            Stmt::ImportFrom(i) => {
                for alias in &i.names {
                    match alias.asname.as_ref().unwrap_or(&alias.name).as_str() {
                        "*" => self.star = true,
                        bound => {
                            self.names.insert(bound);
                        }
                    }
                }
            }
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Name(n) = expr {
            if n.ctx.is_store() {
                self.names.insert(n.id.as_str());
            }
        }
        ast_visitor::walk_expr(self, expr);
    }
}

/// The names `expr` reads.
pub(super) fn read_names(expr: &Expr) -> Vec<&str> {
    struct Reads<'a>(Vec<&'a str>);
    impl<'a> ast_visitor::Visitor<'a> for Reads<'a> {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Name(n) = expr {
                self.0.push(n.id.as_str());
            }
            ast_visitor::walk_expr(self, expr);
        }
    }
    let mut reads = Reads(Vec::new());
    ast_visitor::Visitor::visit_expr(&mut reads, expr);
    reads.0
}
