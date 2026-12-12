//! What names and calls may hold a parameter, and what calls do with the parameters given.

use super::super::param_uses::{
    Callable, BACK_REFERENCES, CHANGING, HANDING_SELF, READING_MODULES,
};
use super::{Ctx, ParamScan};
use crate::frame_ops::*;

// Functions whose result holds no reference to what they are given.
const SCALAR: &[&str] = &[
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "callable",
    "chr",
    "divmod",
    "float",
    "format",
    "hasattr",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "len",
    "oct",
    "ord",
    "pow",
    "print",
    "repr",
    "round",
    "str",
    "sum",
    "type",
];

// Functions that store or change what they are given.
const STORING_FUNCTIONS: &[&str] = &[
    "__delitem__",
    "__setitem__",
    "delattr",
    "delitem",
    "setattr",
    "setitem",
];

// Methods that keep what they are given in their object (`xs.append(d)`).
const STORING_METHODS: &[&str] = &[
    "add",
    "append",
    "appendleft",
    "extend",
    "insert",
    "put",
    "setdefault",
    "update",
];

impl ParamScan<'_> {
    // The parameter a name holding one holds.
    pub(super) fn held(&self, expr: &Expr) -> Option<usize> {
        let Expr::Name(n) = expr else {
            return None;
        };
        self.holding
            .iter()
            .rev()
            .find(|(name, _)| name == n.id.as_str())
            .map(|(_, i)| *i)
    }

    // The parameters the value of `expr` may hold: a call given one (`ident(d)`,
    // `SimpleNamespace(f=d)`) other than a function known only to look or a reading module's,
    // what a parameter hands out (`d.groupby(..)`), or an item or attribute of either.
    pub(super) fn holds(&self, expr: &Expr) -> Vec<usize> {
        if let Some(i) = holder_of(expr).and_then(|frame| self.index(frame).or(self.held(frame))) {
            return vec![i];
        }
        match expr {
            Expr::Name(_) => self.held(expr).into_iter().collect(),
            Expr::Subscript(s) => self.holds(&s.value),
            Expr::Attribute(a) if !a.value.is_call_expr() => self.holds(&a.value),
            Expr::Call(c) => {
                let reads = match &*c.func {
                    // A function of the module that neither changes nor gives out its frame.
                    Expr::Name(f) => {
                        SCALAR.contains(&f.id.as_str())
                            || (self.resolve)(f.id.as_str()) == Callable::Looks
                    }
                    Expr::Attribute(f) => {
                        let mut root = &*f.value;
                        while let Expr::Attribute(a) = root {
                            root = &a.value;
                        }
                        matches!(root, Expr::Name(n) if READING_MODULES.contains(&n.id.as_str()))
                            || self.index(root).is_some()
                    }
                    _ => false,
                };
                if reads || matches!(&*c.func, Expr::Attribute(_)) && !self.storing_call(c) {
                    return Vec::new();
                }
                c.arguments
                    .args
                    .iter()
                    .chain(c.arguments.keywords.iter().map(|k| &k.value))
                    .filter_map(|a| match a {
                        Expr::Starred(s) => self.index(&s.value).or(self.held(&s.value)),
                        other => self.index(other).or(self.held(other)),
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    pub(super) fn mark_held(&mut self, indices: &[usize]) {
        for i in indices {
            self.changed[*i] = true;
        }
    }

    // `e = ident(d)`: `name` now may hold what `value` holds.
    pub(super) fn bind(&mut self, name: &str, value: &Expr) {
        self.holding.retain(|(n, _)| n != name);
        for i in self.holds(value) {
            self.holding.push((name.to_string(), i));
        }
    }

    pub(super) fn bind_target(&mut self, target: &Expr, value: &Expr) {
        match target {
            Expr::Name(n) => self.bind(n.id.as_str(), value),
            // `g, n = d.groupby(..), 1`: any part of the value.
            Expr::Tuple(t) => t.elts.iter().for_each(|e| self.bind_target(e, value)),
            Expr::List(l) => l.elts.iter().for_each(|e| self.bind_target(e, value)),
            Expr::Starred(s) => self.bind_target(&s.value, value),
            _ => {}
        }
    }

    // `xs.append(d)`, `setattr(ns, "f", d)`: the receiver now holds the parameter.
    pub(super) fn stored_by_call(&mut self, expr: &Expr) {
        let Expr::Call(c) = expr else {
            return;
        };
        let given: Vec<usize> = c
            .arguments
            .args
            .iter()
            .chain(c.arguments.keywords.iter().map(|k| &k.value))
            .filter_map(|a| self.index(a).or(self.held(a)))
            .collect();
        if given.is_empty() {
            return;
        }
        let Expr::Attribute(f) = &*c.func else {
            return;
        };
        if !STORING_METHODS.contains(&f.attr.as_str()) || self.index(&f.value).is_some() {
            return;
        }
        let mut root = &*f.value;
        loop {
            root = match root {
                Expr::Attribute(a) => &a.value,
                Expr::Subscript(s) => &s.value,
                _ => break,
            };
        }
        if let Expr::Name(n) = root {
            self.holding
                .extend(given.into_iter().map(|i| (n.id.to_string(), i)));
        }
    }

    // A function of a reading module (`pd.concat`), or one whose result holds nothing it is given.
    pub(super) fn reading_call(&self, c: &ast::ExprCall) -> bool {
        match &*c.func {
            Expr::Name(f) => SCALAR.contains(&f.id.as_str()),
            Expr::Attribute(f) => {
                let mut root = &*f.value;
                while let Expr::Attribute(a) = root {
                    root = &a.value;
                }
                matches!(root, Expr::Name(n) if READING_MODULES.contains(&n.id.as_str()))
            }
            _ => false,
        }
    }

    // `SimpleNamespace(f=d)`, `dict(f=d)`, `ns.setdefault("f", d)`: a call whose result may be
    // what it was given.
    pub(super) fn storing_call(&self, c: &ast::ExprCall) -> bool {
        matches!(&*c.func, Expr::Attribute(f) if STORING_METHODS.contains(&f.attr.as_str()) || f.attr.as_str() == "get")
    }

    // `lambda: d`, `lambda: d if c else d.head()`: gives a parameter out when called.
    pub(super) fn gives_out(&self, body: &Expr) -> bool {
        match body {
            Expr::If(i) => self.gives_out(&i.body) || self.gives_out(&i.orelse),
            Expr::BoolOp(b) => b.values.iter().any(|v| self.gives_out(v)),
            other => self.is_param(other) || !self.holds(other).is_empty(),
        }
    }

    // A call's callee, and what it does with parameters given to it: `setattr(ns, "f", d)`,
    // `operator.setitem(d, ..)`, `getattr(d, "insert")`.
    pub(super) fn call(&mut self, c: &ast::ExprCall) {
        let callee = match &*c.func {
            Expr::Name(f) => f.id.as_str(),
            Expr::Attribute(f) => f.attr.as_str(),
            _ => "",
        };
        if STORING_FUNCTIONS.contains(&callee) {
            for argument in &c.arguments.args {
                self.mark(argument);
            }
        }
        // `inner(x=d)`, `inner(1, d)`: a function of the module that changes what it is given
        // there; the first positional argument is followed as a delegate.
        if let Expr::Name(f) = &*c.func {
            if (self.resolve)(f.id.as_str()) == Callable::Changes {
                for argument in c.arguments.args.iter().skip(1) {
                    self.mark(argument);
                }
                for keyword in &c.arguments.keywords {
                    self.mark(&keyword.value);
                }
            }
        }
        if callee == "getattr" {
            let named = match c.arguments.args.get(1) {
                Some(Expr::StringLiteral(s)) => {
                    let name = s.value.to_str();
                    CHANGING.contains(&name)
                        || HANDING_SELF.contains(&name)
                        || BACK_REFERENCES.contains(&name)
                        || name.starts_with('_') && !name.starts_with("__")
                }
                _ => true,
            };
            if named {
                if let Some(first) = c.arguments.args.first() {
                    self.mark(first);
                }
            }
        }
        // A method of the parameter itself is looked at as its receiver, not taken off it.
        match &*c.func {
            Expr::Attribute(f) => self.expr(&f.value, Ctx::Read),
            func => self.expr(func, Ctx::Read),
        }
    }
}
