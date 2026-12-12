//! Loops over a parameter's items: `for f in frames:`, `for i, f in enumerate(frames):`,
//! `for k, f in frames.items():`.

use super::*;

pub(super) fn loop_items<'a>(body: &'a [Stmt], params: &[&'a str]) -> Vec<(&'a str, &'a str)> {
    let mut found = Vec::new();
    collect(body, params, &mut found);
    found
}

fn collect<'a>(body: &'a [Stmt], params: &[&'a str], found: &mut Vec<(&'a str, &'a str)>) {
    for stmt in body {
        match stmt {
            Stmt::For(f) => {
                if let Some((param, item)) = iterated(&f.iter, &f.target, params) {
                    found.push((item, param));
                }
                collect(&f.body, params, found);
                collect(&f.orelse, params, found);
            }
            Stmt::If(i) => {
                collect(&i.body, params, found);
                for clause in &i.elif_else_clauses {
                    collect(&clause.body, params, found);
                }
            }
            Stmt::While(w) => collect(&w.body, params, found),
            Stmt::With(w) => collect(&w.body, params, found),
            Stmt::Try(t) => {
                collect(&t.body, params, found);
                for handler in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    collect(&h.body, params, found);
                }
                collect(&t.orelse, params, found);
                collect(&t.finalbody, params, found);
            }
            _ => {}
        }
    }
}

// The parameter `iter` goes over, and the name `target` binds to each of its items.
fn iterated<'a>(
    iter: &'a Expr,
    target: &'a Expr,
    params: &[&'a str],
) -> Option<(&'a str, &'a str)> {
    let param = |e: &Expr| match e {
        Expr::Name(n) => params.iter().find(|p| **p == n.id.as_str()).copied(),
        _ => None,
    };
    let last = |t: &'a Expr| match t {
        Expr::Tuple(t) => t.elts.last().and_then(Expr::as_name_expr),
        _ => None,
    };
    match iter {
        Expr::Name(_) => Some((param(iter)?, target.as_name_expr()?.id.as_str())),
        Expr::Call(c) => match &*c.func {
            Expr::Name(f) if f.id.as_str() == "enumerate" => {
                Some((param(c.arguments.args.first()?)?, last(target)?.id.as_str()))
            }
            Expr::Attribute(f) if f.attr.as_str() == "values" => {
                Some((param(&f.value)?, target.as_name_expr()?.id.as_str()))
            }
            Expr::Attribute(f) if f.attr.as_str() == "items" => {
                Some((param(&f.value)?, last(target)?.id.as_str()))
            }
            _ => None,
        },
        _ => None,
    }
}

// Methods that change their frame in place.
const IN_PLACE: &[&str] = &[
    "__delitem__",
    "__setitem__",
    "drop_in_place",
    "insert",
    "insert_column",
    "pop",
    "replace_column",
    "update",
];

/// Whether the function edits anything in place (`x[..] = ..`, `x.insert(..)`,
/// `inplace=True`, `setattr`) or hands part of a parameter on (`inner(frames[0])`).
struct Reach<'p> {
    params: Vec<&'p str>,
    found: bool,
}
impl<'a> ruff_python_ast::visitor::Visitor<'a> for Reach<'_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        if self.found {
            return;
        }
        let edits = |t: &Expr| match t {
            Expr::Subscript(_) => true,
            Expr::Attribute(a) => {
                !matches!(&*a.value, Expr::Name(r) if matches!(r.id.as_str(), "self" | "cls"))
            }
            _ => false,
        };
        self.found |= match stmt {
            Stmt::Assign(a) => a.targets.iter().any(edits),
            Stmt::AugAssign(a) => edits(&a.target),
            Stmt::AnnAssign(a) => a.value.is_some() && edits(&a.target),
            Stmt::Delete(d) => d.targets.iter().any(edits),
            _ => false,
        };
        ruff_python_ast::visitor::walk_stmt(self, stmt);
    }
    fn visit_expr(&mut self, expr: &'a Expr) {
        if self.found {
            return;
        }
        if let Expr::Call(c) = expr {
            let name = match &*c.func {
                Expr::Name(f) => f.id.as_str(),
                Expr::Attribute(f) => f.attr.as_str(),
                _ => "",
            };
            let in_place = IN_PLACE.contains(&name)
                || matches!(name, "setattr" | "setitem")
                || c.arguments
                    .keywords
                    .iter()
                    .any(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "inplace"));
            let looks = matches!(
                name,
                "len" | "print" | "repr" | "str" | "isinstance" | "type" | "id" | "hash" | "bool"
            );
            let part_handed = !in_place
                && !looks
                && c.arguments
                    .args
                    .iter()
                    .chain(c.arguments.keywords.iter().map(|k| &k.value))
                    .any(|a| !a.is_name_expr() && self.mentions_param(a));
            self.found |= in_place || part_handed;
        }
        ruff_python_ast::visitor::walk_expr(self, expr);
    }
}
impl Reach<'_> {
    fn mentions_param(&self, expr: &Expr) -> bool {
        ruff_python_ast::helpers::any_over_expr(
            expr,
            &|e: &Expr| matches!(e, Expr::Name(n) if self.params.contains(&n.id.as_str())),
        )
    }
}

pub(super) fn reaches_items(def: &ast::StmtFunctionDef) -> bool {
    let parameters = &def.parameters;
    let params = parameters
        .posonlyargs
        .iter()
        .chain(&parameters.args)
        .chain(&parameters.kwonlyargs)
        .map(|p| p.parameter.name.as_str())
        .chain(parameters.vararg.iter().map(|p| p.name.as_str()))
        .chain(parameters.kwarg.iter().map(|p| p.name.as_str()))
        .filter(|p| !matches!(*p, "self" | "cls"))
        .collect::<Vec<_>>();
    // Nothing it is given to reach.
    if params.is_empty() {
        return false;
    }
    let mut reach = Reach {
        params,
        found: false,
    };
    for stmt in &def.body {
        ruff_python_ast::visitor::Visitor::visit_stmt(&mut reach, stmt);
    }
    reach.found
}

/// `obj.fn(d)` for a property `fn`: what it hands out may do anything with `d`.
pub(super) fn property_changes(def: &ast::StmtFunctionDef) -> std::collections::BTreeSet<String> {
    let property = def.decorator_list.iter().any(|d| {
        matches!(&d.expression, Expr::Name(n) if matches!(n.id.as_str(), "property" | "cached_property"))
    });
    property.then(|| "*".to_string()).into_iter().collect()
}
