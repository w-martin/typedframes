//! The locals of the checked function that may stand for SQL: names bound only by plain
//! assignments, to what they are assigned.

use super::*;
use ruff_python_ast::visitor as ast_visitor;

impl Linter {
    // Entering `def`: its locals over the enclosing function's. Returns those to restore.
    pub(super) fn enter_sql_locals(
        &mut self,
        def: &ast::StmtFunctionDef,
    ) -> HashMap<String, Option<Vec<Expr>>> {
        let tracing = self.traces_sql();
        // Without SQL to follow, only the parameters, so a load given one can say so.
        let mut locals = if tracing {
            self.sql_locals.clone()
        } else {
            HashMap::new()
        };
        let mut own = HashMap::new();
        let parameters = &def.parameters;
        let names = parameters
            .posonlyargs
            .iter()
            .chain(&parameters.args)
            .chain(&parameters.kwonlyargs)
            .map(|p| &p.parameter)
            .chain(parameters.vararg.as_deref())
            .chain(parameters.kwarg.as_deref());
        for parameter in names {
            own.insert(parameter.name.to_string(), None);
        }
        if !tracing {
            return std::mem::replace(&mut self.sql_locals, own);
        }
        let mut globals = Vec::new();
        local_bindings(&def.body, &mut own, &mut globals);
        let mut walrus = Walrus(Vec::new());
        for stmt in &def.body {
            ast_visitor::Visitor::visit_stmt(&mut walrus, stmt);
        }
        for target in walrus.0 {
            bind(&mut own, &target, None);
        }
        for name in globals {
            own.remove(&name);
            locals.remove(&name);
        }
        locals.extend(own);
        std::mem::replace(&mut self.sql_locals, locals)
    }
}

type Locals = HashMap<String, Option<Vec<Expr>>>;

// Names bound by `name := value` in the function, outside nested scopes.
struct Walrus(Vec<String>);

impl<'a> ast_visitor::Visitor<'a> for Walrus {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        if !matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_)) {
            ast_visitor::walk_stmt(self, stmt);
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Named(named) => {
                if let Expr::Name(n) = &*named.target {
                    self.0.push(n.id.to_string());
                }
            }
            Expr::Lambda(_) => return,
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }
}

fn bind(out: &mut Locals, name: &str, value: Option<&Expr>) {
    let entry = out
        .entry(name.to_string())
        .or_insert_with(|| Some(Vec::new()));
    match (entry.as_mut(), value) {
        (Some(values), Some(value)) => values.push(value.clone()),
        _ => *entry = None,
    }
}

fn opaque(out: &mut Locals, target: &Expr) {
    match target {
        Expr::Name(n) => bind(out, n.id.as_str(), None),
        Expr::Tuple(t) => t.elts.iter().for_each(|e| opaque(out, e)),
        Expr::List(l) => l.elts.iter().for_each(|e| opaque(out, e)),
        Expr::Starred(s) => opaque(out, &s.value),
        _ => {}
    }
}

fn local_bindings(body: &[Stmt], out: &mut Locals, globals: &mut Vec<String>) {
    for stmt in body {
        match stmt {
            Stmt::Assign(a) => match &a.targets[..] {
                [Expr::Name(n)] => bind(out, n.id.as_str(), Some(&a.value)),
                targets => targets.iter().for_each(|t| opaque(out, t)),
            },
            Stmt::AnnAssign(a) => {
                if let (Expr::Name(n), Some(value)) = (&*a.target, &a.value) {
                    bind(out, n.id.as_str(), Some(value));
                }
            }
            Stmt::AugAssign(a) => opaque(out, &a.target),
            Stmt::Delete(d) => d.targets.iter().for_each(|t| opaque(out, t)),
            Stmt::For(f) => {
                opaque(out, &f.target);
                local_bindings(&f.body, out, globals);
                local_bindings(&f.orelse, out, globals);
            }
            Stmt::While(w) => {
                local_bindings(&w.body, out, globals);
                local_bindings(&w.orelse, out, globals);
            }
            Stmt::If(i) => {
                local_bindings(&i.body, out, globals);
                for clause in &i.elif_else_clauses {
                    local_bindings(&clause.body, out, globals);
                }
            }
            Stmt::With(w) => {
                for item in &w.items {
                    if let Some(vars) = &item.optional_vars {
                        opaque(out, vars);
                    }
                }
                local_bindings(&w.body, out, globals);
            }
            Stmt::Try(t) => {
                local_bindings(&t.body, out, globals);
                for handler in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    if let Some(name) = &h.name {
                        bind(out, name.as_str(), None);
                    }
                    local_bindings(&h.body, out, globals);
                }
                local_bindings(&t.orelse, out, globals);
                local_bindings(&t.finalbody, out, globals);
            }
            Stmt::Match(m) => {
                for case in &m.cases {
                    local_bindings(&case.body, out, globals);
                }
            }
            Stmt::Import(i) => i.names.iter().for_each(|a| {
                let name = a.asname.as_ref().unwrap_or(&a.name).as_str();
                bind(out, name.split('.').next().unwrap_or(name), None);
            }),
            Stmt::ImportFrom(i) => i
                .names
                .iter()
                .for_each(|a| bind(out, a.asname.as_ref().unwrap_or(&a.name).as_str(), None)),
            Stmt::FunctionDef(d) => {
                bind(out, d.name.as_str(), None);
                // `nonlocal name` in a nested function rebinds this function's local.
                let mut rebound = Vec::new();
                nonlocals(&d.body, &mut rebound);
                rebound.iter().for_each(|name| bind(out, name, None));
            }
            Stmt::ClassDef(c) => bind(out, c.name.as_str(), None),
            Stmt::Global(g) => globals.extend(g.names.iter().map(ToString::to_string)),
            Stmt::Nonlocal(n) => n
                .names
                .iter()
                .for_each(|name| bind(out, name.as_str(), None)),
            _ => {}
        }
    }
}

fn nonlocals(body: &[Stmt], out: &mut Vec<String>) {
    for stmt in body {
        match stmt {
            Stmt::Nonlocal(n) => out.extend(n.names.iter().map(ToString::to_string)),
            Stmt::FunctionDef(d) => nonlocals(&d.body, out),
            Stmt::If(i) => {
                nonlocals(&i.body, out);
                i.elif_else_clauses
                    .iter()
                    .for_each(|c| nonlocals(&c.body, out));
            }
            Stmt::For(f) => nonlocals(&f.body, out),
            Stmt::While(w) => nonlocals(&w.body, out),
            Stmt::With(w) => nonlocals(&w.body, out),
            Stmt::Try(t) => {
                nonlocals(&t.body, out);
                nonlocals(&t.orelse, out);
                nonlocals(&t.finalbody, out);
            }
            _ => {}
        }
    }
}
