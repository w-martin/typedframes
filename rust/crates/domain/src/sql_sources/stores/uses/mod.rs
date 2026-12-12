//! Uses of an object's attribute that may change the frame it holds, or put another there, in
//! ways the stores do not show. A frame field's columns are trusted only when no use of an
//! attribute of its name is one of these: what is not known to leave the frame alone counts.

use super::held::INDEXERS;
use super::*;
use crate::fast_hash::{FastMap, FastSet};
use crate::frame_ops;

mod expressions;
mod lists;
mod statements;

pub(crate) use lists::is_pure;
use lists::*;

/// Where in `body` the local `name` is used in a way that may change what it holds.
pub(super) fn escapes_of(body: &[Stmt], name: &str) -> Vec<TextSize> {
    let mut uses = Uses {
        positions_of: Some(name),
        ..Uses::default()
    };
    uses.stmts(body);
    uses.positions
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum How {
    // Only looked at.
    Read,
    // Handed to a call, which the field's evaluation follows (`Slot::Passed`).
    Pass,
    // Kept, returned, or given to what may change it.
    Escape,
}

/// The attributes `module` uses in a way that may change or replace what they hold, each with
/// the line of its first such use: `attr`, or `C.attr` through `self` in a method of `C`; `*`
/// (`C.*`) when any attribute may be.
pub(super) fn unsafe_uses(
    module: &ast::ModModule,
    source: &str,
) -> std::collections::BTreeMap<String, usize> {
    let mut uses = Uses::default();
    // `df.where(add_tier)`: functions that may change what they are given, worked out when
    // one is handed to a call.
    for stmt in &module.body {
        if let Stmt::FunctionDef(def) = stmt {
            uses.functions.insert(def.name.as_str(), def);
        }
    }
    uses.stmts(&module.body);
    for name in &uses.escaped_names {
        for (key, at) in uses.aliases.get(name).into_iter().flatten() {
            uses.found.entry(*key).or_insert(*at);
        }
    }
    let starts: Vec<usize> = source
        .bytes()
        .enumerate()
        .filter(|(_, b)| *b == b'\n')
        .map(|(i, _)| i + 1)
        .collect();
    let line = |at: TextSize| 1 + starts.partition_point(|&s| s <= usize::from(at));
    uses.found
        .into_iter()
        .map(|((class, name), at)| {
            let key = class.map_or_else(|| name.to_string(), |c| format!("{c}.{name}"));
            (key, line(at))
        })
        .collect()
}

// An attribute, and the class whose methods reach it through `self`, if they do.
type Key<'a> = (Option<&'a str>, &'a str);

#[derive(Default)]
pub(super) struct Uses<'a> {
    found: FastMap<Key<'a>, TextSize>,
    // The class whose body is walked, and the name its methods' instance goes by.
    class: Option<&'a str>,
    receiver: Option<&'a str>,
    // Locals bound to an attribute (`df = m.frame`), anywhere in the module.
    aliases: FastMap<&'a str, Vec<(Key<'a>, TextSize)>>,
    // Locals used in a way that may change what they hold.
    escaped_names: FastSet<&'a str>,
    // Names bound to what a frame hands out (`g = m.frame.groupby(..)`).
    holders: FastSet<&'a str>,
    // The local whose escapes are placed, if any, and where they are.
    positions_of: Option<&'a str>,
    positions: Vec<TextSize>,
    // Names imported for a call that rebuilds an object: `from dataclasses import replace as r`.
    dynamic: FastSet<&'a str>,
    functions: FastMap<&'a str, &'a ast::StmtFunctionDef>,
    changing: std::cell::RefCell<FastMap<&'a str, bool>>,
    // Names imported into the module, and names bound to a callable (`f = add`).
    imported: FastSet<&'a str>,
    bound: FastMap<&'a str, &'a Expr>,
}

impl<'a> Uses<'a> {
    pub(super) fn mark(&mut self, owner: Option<&'a str>, attr: &'a str, at: TextSize) {
        self.found.entry((owner, attr)).or_insert(at);
    }

    // The class `receiver` is an instance of, when it is a method's `self`.
    pub(super) fn owner(&self, receiver: &Expr) -> Option<&'a str> {
        match receiver {
            Expr::Name(n) if self.receiver == Some(n.id.as_str()) => self.class,
            _ => None,
        }
    }
}

// `getattr(obj, "frame")`: the attribute and the object.
pub(super) fn got_attribute(call: &ast::ExprCall) -> Option<(&str, &Expr)> {
    if !matches!(&*call.func, Expr::Name(f) if f.id.as_str() == "getattr") {
        return None;
    }
    let [receiver, attr, ..] = &call.arguments.args[..] else {
        return None;
    };
    Some((ast_extract::extract_string_literal(attr)?, receiver))
}

// What is inside a container is kept by it unless the container is only looked at.
pub(super) fn contained(how: How) -> How {
    if how == How::Read {
        How::Read
    } else {
        How::Escape
    }
}

pub(super) struct Children<'u, 'a>(pub(super) &'u mut Uses<'a>);

impl<'a> ast_visitor::Visitor<'a> for Children<'_, 'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        self.0.expr(expr, How::Read);
    }

    fn visit_pattern(&mut self, pattern: &'a ast::Pattern) {
        self.0.pattern(pattern);
    }
}
