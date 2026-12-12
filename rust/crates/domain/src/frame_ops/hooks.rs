//! Hooks Python calls with a frame as an operand (`k == df`, `df in k`, `isinstance(df, C)`)
//! that may change it.

use super::*;

// Hooks Python calls with another object as an operand.
pub(crate) const OPERAND_HOOKS: &[&str] = &[
    "__add__",
    "__class_getitem__",
    "__and__",
    "__contains__",
    "__delitem__",
    "__eq__",
    "__floordiv__",
    "__getitem__",
    "__ge__",
    "__gt__",
    "__iadd__",
    "__ior__",
    "__imul__",
    "__instancecheck__",
    "__isub__",
    "__le__",
    "__lshift__",
    "__lt__",
    "__matmul__",
    "__mod__",
    "__mul__",
    "__ne__",
    "__or__",
    "__pow__",
    "__radd__",
    "__rand__",
    "__rfloordiv__",
    "__rmatmul__",
    "__rmod__",
    "__rmul__",
    "__ror__",
    "__rpow__",
    "__rshift__",
    "__rsub__",
    "__rtruediv__",
    "__rxor__",
    "__setitem__",
    "__set__",
    "__setattr__",
    "__sub__",
    "__subclasscheck__",
    "__truediv__",
    "__xor__",
];

// Whether the hook may change the operand it is handed: its last positional parameter.
fn changes_operand_param(def: &ast::StmtFunctionDef) -> bool {
    let Some(operand) = def
        .parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .last()
        .map(|p| p.parameter.name.as_str())
    else {
        return true;
    };
    summarize_helper(def).is_some_and(|s| !s.in_place.is_empty())
        && def.parameters.args.len() + def.parameters.posonlyargs.len() <= 2
        || super::param_scan::columns_may_change(def, operand)
        || edits_operand(def, operand)
}

// `operand["c"] = ..`, `operand.insert(..)`: an edit of the operand in the hook's body.
pub(crate) fn edits_operand(def: &ast::StmtFunctionDef, operand: &str) -> bool {
    struct Edits<'o>(&'o str, bool);
    impl<'a> Visitor<'a> for Edits<'_> {
        fn visit_stmt(&mut self, stmt: &'a Stmt) {
            let rooted = |e: &Expr| {
                let mut e = e;
                loop {
                    e = match e {
                        Expr::Subscript(s) => &s.value,
                        Expr::Attribute(a) => &a.value,
                        Expr::Call(c) => &c.func,
                        Expr::Name(n) => return n.id.as_str() == self.0,
                        _ => return false,
                    };
                }
            };
            match stmt {
                Stmt::Assign(a) if a.targets.iter().any(|t| !t.is_name_expr() && rooted(t)) => {
                    self.1 = true;
                }
                Stmt::Delete(d) if d.targets.iter().any(rooted) => self.1 = true,
                Stmt::Expr(e) if matches!(&*e.value, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(f) if rooted(&f.value))) =>
                {
                    self.1 = true;
                }
                _ => {}
            }
            ast_visitor::walk_stmt(self, stmt);
        }
    }
    let mut edits = Edits(operand, false);
    for stmt in &def.body {
        Visitor::visit_stmt(&mut edits, stmt);
    }
    edits.1
}

/// Whether `def` is such a hook that may change the operand it is handed.
pub(crate) fn changes_operand(def: &ast::StmtFunctionDef) -> bool {
    OPERAND_HOOKS.contains(&def.name.as_str()) && changes_operand_param(def)
}
