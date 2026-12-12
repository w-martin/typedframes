//! What a frame hands out that refers back to it: groupings, indexers, stylers.

use super::param_uses::plain_dotted;
use super::*;

// Methods and accessors whose result refers back to the frame (`.obj`, `.data`, `.df`).
const HOLDING: &[&str] = &[
    "at",
    "ewm",
    "expanding",
    "flags",
    "group_by",
    "group_by_dynamic",
    "groupby",
    "iat",
    "iloc",
    "loc",
    "plot",
    "resample",
    "rolling",
    "style",
];

// Of those, the groupings, whose items (`g[["a"]]`) are groupings of the same frame.
const GROUPING: &[&str] = &[
    "ewm",
    "expanding",
    "group_by",
    "group_by_dynamic",
    "groupby",
    "resample",
    "rolling",
];

/// The frame `expr` holds a reference back to: `m.frame` for `m.frame.groupby("a")`,
/// `m.frame.groupby("a")[["b"]]` or `m.frame.groupby("a").rolling(2)`, `df` for `df.loc`,
/// `df.style` or `df.style.format(..)`, whose methods give back the styler.
pub(crate) fn holder_of(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Subscript(s) if grouping(&s.value) => holder_of(&s.value),
        Expr::Call(c) => {
            let f = c.func.as_attribute_expr()?;
            if HOLDING.contains(&f.attr.as_str()) {
                through(f)
            } else if styled(&f.value) {
                holder_of(&f.value)
            } else {
                None
            }
        }
        Expr::Attribute(a) if HOLDING.contains(&a.attr.as_str()) => through(a),
        _ => None,
    }
}

fn through(a: &ast::ExprAttribute) -> Option<&Expr> {
    if plain_dotted(&a.value) {
        Some(&*a.value)
    } else {
        holder_of(&a.value)
    }
}

pub(crate) fn grouping(expr: &Expr) -> bool {
    match expr {
        Expr::Call(c) => {
            matches!(&*c.func, Expr::Attribute(f) if GROUPING.contains(&f.attr.as_str()))
        }
        Expr::Subscript(s) => grouping(&s.value),
        _ => false,
    }
}

pub(crate) fn styled(expr: &Expr) -> bool {
    match expr {
        Expr::Attribute(a) => a.attr.as_str() == "style",
        Expr::Call(c) => matches!(&*c.func, Expr::Attribute(f) if styled(&f.value)),
        _ => false,
    }
}
