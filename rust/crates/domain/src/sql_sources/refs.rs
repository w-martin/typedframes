//! Expressions a module binds that may stand for SQL through other modules: kept as written,
//! to be followed where the names they use can be looked up.

use super::*;
use ruff_python_ast::visitor as ast_visitor;
use ruff_text_size::{Ranged, TextSize};
use std::collections::HashSet;

// Longer expressions are not followed.
const MAX_REF_LEN: usize = 240;

/// An expression as written, and the parameters of the function it is returned from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Ref {
    pub(crate) text: String,
    pub(crate) params: Vec<String>,
    pub(crate) function: bool,
}

/// What a module records of its own names, functions and classes that may stand for SQL.
/// `counts`: as `count_bindings` gives them.
pub(super) fn module_refs(
    module: &ast::ModModule,
    source: &str,
    counts: &HashMap<&str, usize>,
    out: &mut SqlExports,
) {
    let bound: HashSet<&str> = counts.keys().copied().collect();
    for stmt in &module.body {
        match stmt {
            Stmt::Assign(a) => {
                let [Expr::Name(target)] = &a.targets[..] else {
                    continue;
                };
                let name = target.id.as_str();
                if counts.get(name) != Some(&1) || !rooted_in(&a.value, |r| bound.contains(r)) {
                    continue;
                }
                if let Some(text) = text_of(source, &a.value) {
                    out.names
                        .insert(name.to_string(), SqlName::Ref(plain(text)));
                }
            }
            Stmt::FunctionDef(def) => {
                let params = params_of(def, 0);
                let allowed =
                    |root: &str| bound.contains(root) && !params.iter().any(|p| p == root);
                if let Some(text) = returned_ref(def, source, allowed) {
                    let found = Ref {
                        text,
                        params,
                        function: true,
                    };
                    out.names.insert(def.name.to_string(), SqlName::Ref(found));
                }
            }
            Stmt::ClassDef(class) => {
                if let Some(class_refs) = class_refs(class, source, &bound) {
                    out.classes.insert(class.name.to_string(), class_refs);
                }
            }
            _ => {}
        }
    }
}

fn plain(text: String) -> Ref {
    Ref {
        text,
        params: Vec::new(),
        function: false,
    }
}

// The constructor parameters, `self.<field> = <ref>` fields and members returning a reference
// of a class; `None` when it has neither fields nor such members.
fn class_refs(class: &ast::StmtClassDef, source: &str, bound: &HashSet<&str>) -> Option<SqlClass> {
    let mut assigned: HashMap<String, Vec<&Expr>> = HashMap::new();
    let methods: Vec<&ast::StmtFunctionDef> = class
        .body
        .iter()
        .filter_map(|s| match s {
            Stmt::FunctionDef(def) => Some(def),
            _ => None,
        })
        .collect();
    for def in &methods {
        self_assignments(&def.body, &mut assigned);
    }
    let mut fields = HashMap::new();
    for (field, values) in assigned {
        if let [value] = values[..] {
            if rooted_in(value, |r| bound.contains(r)) {
                if let Some(text) = text_of(source, value) {
                    fields.insert(field, plain(text));
                }
            }
        }
    }
    let mut returns = HashMap::new();
    for def in methods.iter().filter(|d| d.name.as_str() != "__init__") {
        let allowed = |root: &str| bound.contains(root) || root == "self";
        if let Some(text) = returned_ref(def, source, allowed) {
            let through_field = text
                .strip_prefix("self.")
                .is_none_or(|rest| fields.keys().any(|f| rest.starts_with(f.as_str())));
            if through_field {
                returns.insert(def.name.to_string(), (plain(text), !is_property(def)));
            }
        }
    }
    if fields.is_empty() && returns.is_empty() {
        return None;
    }
    Some(SqlClass {
        name: class.name.to_string(),
        params: constructor_params(class),
        fields,
        returns,
        ..SqlClass::default()
    })
}

pub(super) fn constructor_params(class: &ast::StmtClassDef) -> Vec<String> {
    let init = class.body.iter().find_map(|s| match s {
        Stmt::FunctionDef(def) if def.name.as_str() == "__init__" => Some(def),
        _ => None,
    });
    if let Some(init) = init {
        return params_of(init, 1);
    }
    class
        .body
        .iter()
        .filter_map(|s| match s {
            Stmt::AnnAssign(a) => match &*a.target {
                Expr::Name(n) => Some(n.id.to_string()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

pub(super) fn params_of(def: &ast::StmtFunctionDef, skip: usize) -> Vec<String> {
    def.parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .skip(skip)
        .map(|p| p.parameter.name.to_string())
        .collect()
}

pub(super) fn is_property(def: &ast::StmtFunctionDef) -> bool {
    def.decorator_list.iter().any(|d| match &d.expression {
        Expr::Name(n) => matches!(n.id.as_str(), "property" | "cached_property"),
        Expr::Attribute(a) => matches!(a.attr.as_str(), "property" | "cached_property"),
        _ => false,
    })
}

// The reference every `return` of `def` gives, when they agree and it starts from a name
// `allowed` accepts.
fn returned_ref(
    def: &ast::StmtFunctionDef,
    source: &str,
    allowed: impl Fn(&str) -> bool,
) -> Option<String> {
    let mut returns = Vec::new();
    collect_returns(&def.body, &mut returns);
    let first = *returns.first()?;
    let text = text_of(source, first?)?;
    for other in &returns[1..] {
        if text_of(source, (*other)?)? != text {
            return None;
        }
    }
    rooted_in(first?, allowed).then_some(text)
}

/// The statement blocks `stmt` holds, every branch, handler and case among them; none for a
/// function or class, whose bodies run apart from it.
pub(super) fn nested_bodies(stmt: &Stmt) -> Vec<&[Stmt]> {
    match stmt {
        Stmt::If(i) => std::iter::once(i.body.as_slice())
            .chain(i.elif_else_clauses.iter().map(|c| c.body.as_slice()))
            .collect(),
        Stmt::With(w) => vec![&w.body],
        Stmt::For(f) => vec![&f.body, &f.orelse],
        Stmt::While(w) => vec![&w.body, &w.orelse],
        Stmt::Try(t) => std::iter::once(t.body.as_slice())
            .chain(t.handlers.iter().map(|h| {
                let ast::ExceptHandler::ExceptHandler(h) = h;
                h.body.as_slice()
            }))
            .chain([t.orelse.as_slice(), t.finalbody.as_slice()])
            .collect(),
        Stmt::Match(m) => m.cases.iter().map(|c| c.body.as_slice()).collect(),
        _ => Vec::new(),
    }
}

fn collect_returns<'a>(body: &'a [Stmt], out: &mut Vec<Option<&'a Expr>>) {
    for stmt in body {
        match stmt {
            Stmt::Return(r) => out.push(r.value.as_deref()),
            other => {
                for inner in nested_bodies(other) {
                    collect_returns(inner, out);
                }
            }
        }
    }
}

pub(super) fn self_assignments<'a>(body: &'a [Stmt], out: &mut HashMap<String, Vec<&'a Expr>>) {
    for stmt in body {
        match stmt {
            Stmt::Assign(a) => {
                for target in &a.targets {
                    if let Some(field) = self_field(target) {
                        out.entry(field).or_default().push(&a.value);
                    }
                }
            }
            Stmt::AnnAssign(a) => {
                if let (Some(field), Some(value)) = (self_field(&a.target), &a.value) {
                    out.entry(field).or_default().push(value);
                }
            }
            Stmt::AugAssign(a) => {
                if let Some(field) = self_field(&a.target) {
                    // Changed in place: stands for nothing it was first set to.
                    out.entry(field.clone()).or_default().push(&a.value);
                    out.entry(field).or_default().push(&a.value);
                }
            }
            other => {
                for inner in nested_bodies(other) {
                    self_assignments(inner, out);
                }
            }
        }
    }
}

fn self_field(target: &Expr) -> Option<String> {
    match target {
        Expr::Attribute(a) if matches!(&*a.value, Expr::Name(n) if n.id.as_str() == "self") => {
            Some(a.attr.to_string())
        }
        _ => None,
    }
}

// How often each name is bound at module level, outside function and class bodies: by any
// target, `del`, `:=`, `except .. as`, a `case` capture, an import, `def` or `class`. A star
// import after a name's first binding may bind it again. `walrus`: whether the module may hold
// a `:=`, without which only targets bind.
pub(super) fn count_bindings<'a>(
    body: &'a [Stmt],
    walrus: bool,
    counts: &mut HashMap<&'a str, usize>,
) {
    let mut found = ModuleBindings {
        counts,
        first: HashMap::new(),
        last_star: None,
        walrus,
    };
    for stmt in body {
        ast_visitor::Visitor::visit_stmt(&mut found, stmt);
    }
    let Some(star) = found.last_star else {
        return;
    };
    for (name, at) in found.first {
        if at < star {
            *found.counts.entry(name).or_default() += 1;
        }
    }
}

struct ModuleBindings<'a, 'c> {
    counts: &'c mut HashMap<&'a str, usize>,
    first: HashMap<&'a str, TextSize>,
    last_star: Option<TextSize>,
    walrus: bool,
}

impl<'a> ModuleBindings<'a, '_> {
    fn bind(&mut self, name: &'a str, at: TextSize) {
        *self.counts.entry(name).or_default() += 1;
        self.first.entry(name).or_insert(at);
    }
}

impl<'a> ast_visitor::Visitor<'a> for ModuleBindings<'a, '_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        let at = stmt.range().start();
        match stmt {
            Stmt::FunctionDef(def) => return self.bind(def.name.as_str(), at),
            Stmt::ClassDef(class) => return self.bind(class.name.as_str(), at),
            Stmt::Import(i) => {
                for alias in &i.names {
                    let name = match &alias.asname {
                        Some(asname) => asname.as_str(),
                        None => alias.name.as_str().split('.').next().unwrap_or_default(),
                    };
                    self.bind(name, at);
                }
            }
            Stmt::ImportFrom(i) => {
                for alias in &i.names {
                    match alias.asname.as_ref().unwrap_or(&alias.name).as_str() {
                        "*" => self.last_star = Some(at),
                        name => self.bind(name, at),
                    }
                }
            }
            // `name: int` alone binds nothing.
            Stmt::AnnAssign(a) if a.value.is_none() => return,
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Name(n) => {
                if !n.ctx.is_load() {
                    self.bind(n.id.as_str(), n.range().start());
                }
            }
            Expr::Tuple(_) | Expr::List(_) | Expr::Starred(_) => ast_visitor::walk_expr(self, expr),
            _ if self.walrus => ast_visitor::walk_expr(self, expr),
            _ => {}
        }
    }

    fn visit_except_handler(&mut self, handler: &'a ast::ExceptHandler) {
        let ast::ExceptHandler::ExceptHandler(h) = handler;
        if let Some(name) = &h.name {
            self.bind(name.as_str(), h.range().start());
        }
        ast_visitor::walk_except_handler(self, handler);
    }

    fn visit_pattern(&mut self, pattern: &'a ast::Pattern) {
        let name = match pattern {
            ast::Pattern::MatchAs(p) => p.name.as_ref(),
            ast::Pattern::MatchStar(p) => p.name.as_ref(),
            ast::Pattern::MatchMapping(p) => p.rest.as_ref(),
            _ => None,
        };
        if let Some(name) = name {
            self.bind(name.as_str(), pattern.range().start());
        }
        ast_visitor::walk_pattern(self, pattern);
    }
}

/// Whether `expr` is a reference -- names, attributes, subscripts and calls whose arguments
/// are literals or references -- starting from a name `allowed` accepts.
pub(crate) fn rooted_in(expr: &Expr, allowed: impl Fn(&str) -> bool) -> bool {
    is_reference(expr) && root(expr).is_some_and(allowed)
}

fn is_reference(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => is_reference(&a.value),
        Expr::Subscript(s) => is_reference(&s.value) && is_argument(&s.slice),
        Expr::Call(c) => {
            is_reference(&c.func)
                && c.arguments.args.iter().all(is_argument)
                && c.arguments
                    .keywords
                    .iter()
                    .all(|k| k.arg.is_some() && is_argument(&k.value))
        }
        _ => false,
    }
}

fn is_argument(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::StringLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_)
    ) || is_reference(expr)
}

fn root(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Name(n) => Some(n.id.as_str()),
        Expr::Attribute(a) => root(&a.value),
        Expr::Subscript(s) => root(&s.value),
        Expr::Call(c) => root(&c.func),
        _ => None,
    }
}

fn text_of(source: &str, expr: &Expr) -> Option<String> {
    let range = expr.range();
    let text = source.get(usize::from(range.start())..usize::from(range.end()))?;
    (text.len() <= MAX_REF_LEN).then(|| text.to_string())
}
