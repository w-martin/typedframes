//! What a statement does with the objects and containers frames are stored in: whether it may
//! run code of the project, and whether it refers to a store.

use super::escaped_frames::{CONTAINER_MAKERS, PLAIN_BUILTINS, STORING};
use super::*;
use ruff_python_ast::visitor::{walk_expr, Visitor};

// `K()[df]`: frames used as the key of an object that is not a frame.
pub(super) struct Keys<'l>(pub(super) &'l Linter, pub(super) Vec<String>);

impl<'a> Visitor<'a> for Keys<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Subscript(s) = expr {
            if !self.0.frame_rooted(&s.value) {
                self.1.extend(self.0.contained_frames(&s.slice));
            }
        }
        walk_expr(self, expr);
    }
}

pub(super) struct RunsCode<'l> {
    pub(super) linter: &'l Linter,
    pub(super) found: bool,
}

impl<'a> Visitor<'a> for RunsCode<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if self.found {
            return;
        }
        let linter = self.linter;
        self.found = match expr {
            // A frame's method or a builtin given anything but frames and constants may call it.
            Expr::Call(c) => {
                let known = match &*c.func {
                    Expr::Name(f) => PLAIN_BUILTINS.contains(&f.id.as_str()),
                    func => linter.frame_rooted(func),
                };
                !known
                    || !c
                        .arguments
                        .args
                        .iter()
                        .chain(c.arguments.keywords.iter().map(|k| &k.value))
                        .all(|a| linter.plain_value(a))
            }
            Expr::Attribute(a) => !linter.frame_rooted(&a.value),
            Expr::Subscript(s) => !linter.frame_rooted(&s.value),
            Expr::Compare(c) => !c.operands.iter().all(|o| linter.plain_value(o)),
            Expr::BinOp(b) => !(linter.plain_value(&b.left) && linter.plain_value(&b.right)),
            _ => false,
        };
        walk_expr(self, expr);
    }
}

// `box` for `box.d`, `box.items[0]`, `self.df`.
pub(super) fn store_root(target: &Expr) -> Option<&str> {
    match target {
        Expr::Attribute(a) => store_root(&a.value),
        Expr::Subscript(s) => store_root(&s.value),
        Expr::Name(n) => Some(n.id.as_str()),
        _ => None,
    }
}

pub(super) fn is_literal_container(value: &Expr) -> bool {
    matches!(
        value,
        Expr::List(_) | Expr::Tuple(_) | Expr::Set(_) | Expr::Dict(_)
    )
}

pub(super) fn container_maker(call: &ast::ExprCall) -> bool {
    match &*call.func {
        Expr::Name(f) => CONTAINER_MAKERS.contains(&f.id.as_str()),
        Expr::Attribute(f) => CONTAINER_MAKERS.contains(&f.attr.as_str()),
        _ => false,
    }
}

// Whether the statement refers to `root` other than to loop over, measure or grow a container
// the function made itself.
pub(super) fn uses_root(stmt: &Stmt, root: &str, container: bool) -> bool {
    let mut uses = RootUses {
        root,
        container,
        found: false,
    };
    match stmt {
        // `for d in xs:` over the container itself: its items, which the loop follows.
        Stmt::For(f) if container && iterates(&f.iter, root) => {}
        _ => {
            for expr in statement_expressions(stmt) {
                uses.visit_expr(expr);
            }
        }
    }
    uses.found
}

fn iterates(iter: &Expr, root: &str) -> bool {
    match iter {
        Expr::Name(n) => n.id.as_str() == root,
        Expr::Call(c) => match &*c.func {
            Expr::Attribute(f) if matches!(f.attr.as_str(), "items" | "values") => {
                matches!(&*f.value, Expr::Name(n) if n.id.as_str() == root)
            }
            Expr::Name(f) if f.id.as_str() == "enumerate" => {
                c.arguments.args.first().is_some_and(|a| iterates(a, root))
            }
            _ => false,
        },
        _ => false,
    }
}

struct RootUses<'r> {
    root: &'r str,
    container: bool,
    found: bool,
}

impl<'a> Visitor<'a> for RootUses<'_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if self.found {
            return;
        }
        if self.container {
            // `len(xs)`, `xs.append(..)`: a list the function made runs no code.
            if let Expr::Call(c) = expr {
                let grows = matches!(&*c.func, Expr::Attribute(f)
                    if STORING.contains(&f.attr.as_str())
                        && matches!(&*f.value, Expr::Name(n) if n.id.as_str() == self.root));
                let measured = matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "len")
                    && matches!(c.arguments.args.first(), Some(Expr::Name(n)) if n.id.as_str() == self.root);
                if grows || measured {
                    let root = self.root;
                    let others = c.arguments.args.iter();
                    let others =
                        others.filter(|a| !matches!(a, Expr::Name(n) if n.id.as_str() == root));
                    others.for_each(|a| self.visit_expr(a));
                    return;
                }
            }
        }
        if let Expr::Name(n) = expr {
            self.found = n.id.as_str() == self.root;
        }
        walk_expr(self, expr);
    }
}

// The statement's own expressions, targets included (`box.d["c"] = 1` uses `box`).
pub(super) fn statement_expressions(stmt: &Stmt) -> Vec<&Expr> {
    let mut exprs = own_expressions(stmt);
    match stmt {
        Stmt::Assign(s) => exprs.extend(&s.targets),
        Stmt::AnnAssign(s) => exprs.push(&s.target),
        Stmt::AugAssign(s) => exprs.push(&s.target),
        Stmt::Delete(s) => exprs.extend(&s.targets),
        Stmt::Assert(s) => exprs.extend(std::iter::once(&*s.test).chain(s.msg.as_deref())),
        Stmt::Raise(s) => exprs.extend(s.exc.as_deref()),
        Stmt::Match(s) => exprs.push(&s.subject),
        _ => {}
    }
    exprs
}

// Every name the node mentions, at any depth.
#[derive(Default)]
pub(super) struct Mentions(pub(super) Vec<String>);

impl<'a> Visitor<'a> for Mentions {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Name(n) = expr {
            self.0.push(n.id.to_string());
        }
        ruff_python_ast::visitor::walk_expr(self, expr);
    }
}
