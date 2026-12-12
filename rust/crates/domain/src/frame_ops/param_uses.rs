//! Ways a frame's columns may change that no edit spells out: an object kept off it that
//! refers back to it, a callable it hands itself to, and, inside a function, the frame given
//! as a parameter reaching a name, container or closure the function then works through.

use super::param_scan::columns_may_change;
use super::*;

// Attributes of what a frame hands out that refer back to the frame itself:
// `df.groupby(..).obj`, `df.loc.obj`, `df.style.data`, polars `df.group_by(..).df`.
pub(crate) const BACK_REFERENCES: &[&str] = &["data", "df", "obj"];

// Accessors on a frame whose own attributes are not columns.
pub(super) const ACCESSORS: &[&str] = &[
    "at", "cat", "dt", "flags", "iat", "iloc", "list", "loc", "plot", "sparse", "str", "struct",
    "style",
];

// Methods that change their object in place.
pub(super) const CHANGING: &[&str] = &[
    "__delitem__",
    "__setattr__",
    "__setitem__",
    "clear",
    "drop_in_place",
    "insert",
    "insert_column",
    "pop",
    "replace_column",
    "update",
];

// Functions known only to look at what they are given.
pub(super) const LOOKING: &[&str] = &[
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hasattr",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
];

// Modules whose functions read the frames they are given.
pub(crate) const READING_MODULES: &[&str] = &[
    "math",
    "np",
    "numpy",
    "pd",
    "pandas",
    "pl",
    "polars",
    "statistics",
];

// Methods of the arrays behind a frame that change them in place (`d.columns.values.put(..)`).
const ARRAY_CHANGING: &[&str] = &["fill", "itemset", "put", "resize", "setflags"];

// Methods that call what they are given with the frame itself (or, for `pipe`, with it or a
// shallow copy of it).
pub(super) const HANDING_SELF: &[&str] = &["mask", "pipe", "where"];

/// What a name used as a callable is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Callable {
    /// A function or lambda that may change what it is given.
    Changes,
    /// A function known only to look at what it is given.
    Looks,
    /// Brought in from elsewhere, or otherwise unknown.
    Unknown,
    /// Not known to be a callable (a mask, a list of columns).
    Other,
}

/// What each name used as a callable is, as the caller knows it.
pub(crate) type Resolve<'r> = &'r dyn Fn(&str) -> Callable;

/// Nothing known about any name.
pub(crate) fn unresolved(_: &str) -> Callable {
    Callable::Other
}

/// The frame `expr` changes without an edit naming it: `df.groupby(..).obj[..] = ..`,
/// `m.frame._df.insert_column(..)`, `df.where(lambda d: d.insert(..))`, `df.pipe(tag)`, with
/// `resolve` saying what names handed to the frame are (`df.where(add_tier)`). Gives the frame
/// as the chain spells it (`df`, `m.frame`).
pub(crate) fn indirectly_changed_by<'e>(expr: &'e Expr, resolve: Resolve) -> Option<&'e Expr> {
    if !may_trigger(expr) {
        return None;
    }
    let (frame, past_frame, triggered) = chain(expr, resolve);
    (triggered && past_frame).then_some(frame?)
}

// Whether anything on `expr`'s chain could give the frame away: checked before the chain is
// laid out, as almost no chain does.
fn may_trigger(expr: &Expr) -> bool {
    let mut node = expr;
    loop {
        node = match node {
            Expr::Attribute(a) => {
                let attr = a.attr.as_str();
                if attr.starts_with('_') && !attr.starts_with("__")
                    || BACK_REFERENCES.contains(&attr)
                {
                    return true;
                }
                &a.value
            }
            Expr::Call(c) => {
                if !c.arguments.args.is_empty() || !c.arguments.keywords.is_empty() {
                    return true;
                }
                &c.func
            }
            Expr::Subscript(s) => {
                if matches!(&*s.slice, Expr::Lambda(_) | Expr::Name(_) | Expr::Call(_)) {
                    return true;
                }
                &s.value
            }
            _ => return false,
        };
    }
}

/// Whether `def` changes the frame it is given first, by an edit or otherwise.
pub(crate) fn changes_first_param(def: &ast::StmtFunctionDef) -> bool {
    let names = def
        .parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .map(|p| p.parameter.name.as_str());
    // `def tag(*frames)`: what it does with them.
    let variadic = [&def.parameters.vararg, &def.parameters.kwarg]
        .into_iter()
        .flatten()
        .map(|p| p.name.as_str());
    let mut names = names
        .skip_while(|p| matches!(*p, "self" | "cls"))
        .chain(variadic);
    let Some(first) = names.next() else {
        return false;
    };
    summarize_helper(def).is_some_and(|s| !s.in_place.is_empty()) || columns_may_change(def, first)
}

// `m.frame`, `df`: names and attributes that are neither accessors nor private.
pub(super) fn plain_dotted(expr: &Expr) -> bool {
    match expr {
        Expr::Name(_) => true,
        Expr::Attribute(a) => {
            let attr = a.attr.as_str();
            !ACCESSORS.contains(&attr) && !attr.starts_with('_') && plain_dotted(&a.value)
        }
        _ => false,
    }
}

// The dotted prefix of `expr`'s chain before its first call, subscript or accessor; whether
// the chain goes past it; and whether it changes that prefix as `indirectly_changed` says.
fn chain<'e>(expr: &'e Expr, resolve: Resolve) -> (Option<&'e Expr>, bool, bool) {
    let mut links: Vec<&Expr> = Vec::new();
    let mut base = expr;
    loop {
        links.push(base);
        base = match base {
            Expr::Attribute(a) => &a.value,
            Expr::Call(c) => &c.func,
            Expr::Subscript(s) => &s.value,
            _ => break,
        };
    }
    links.reverse();
    // `links[0]` is the chain's root; the frame is the dotted prefix before the first call,
    // subscript, accessor or the attribute giving the frame away.
    let mut frame: Option<&Expr> = None;
    let mut past_frame = false;
    let mut triggered = false;
    for (i, link) in links.iter().enumerate() {
        let next_is_call = links.get(i + 1).is_some_and(|n| n.is_call_expr());
        match link {
            Expr::Name(_) => frame = Some(link),
            Expr::Attribute(a) => {
                let attr = a.attr.as_str();
                let private = attr.starts_with('_') && !attr.starts_with("__");
                // `self._frame`, `self.repo._load()`: an object's own private parts; past an
                // accessor or a call (`df.flags._obj()`), or a field's (`m.frame._df`), the
                // frame's.
                if private && (past_frame || i >= 2 && !next_is_call) {
                    triggered = true;
                }
                if past_frame && BACK_REFERENCES.contains(&attr) {
                    triggered = true;
                }
                if !past_frame {
                    if next_is_call || ACCESSORS.contains(&attr) || private && i >= 2 {
                        past_frame = true;
                    } else {
                        frame = Some(link);
                    }
                }
            }
            Expr::Call(c) => {
                past_frame = true;
                triggered |= hands_on(c, resolve);
            }
            Expr::Subscript(s) => {
                past_frame = true;
                triggered |= changing_key(&s.slice, resolve);
            }
            _ => return (None, false, false),
        }
    }
    (frame, past_frame, triggered)
}

// `df[lambda d: d.pop("a")]`, `df[add]`: a key the frame is handed to.
fn changing_key(key: &Expr, resolve: Resolve) -> bool {
    match key {
        Expr::Lambda(_) => may_change_through(key, resolve),
        Expr::Name(n) => resolve(n.id.as_str()) == Callable::Changes,
        Expr::Call(c) => made_callable(c, resolve),
        _ => false,
    }
}

// `partial(add, ..)` of a function that may change what it is given, or an instance of a class
// (`Adder()`), whose `__call__` may.
fn made_callable(call: &ast::ExprCall, resolve: Resolve) -> bool {
    match &*call.func {
        Expr::Name(f) if matches!(f.id.as_str(), "partial" | "methodcaller") => call
            .arguments
            .args
            .first()
            .is_none_or(|a| callable_may_change(a, resolve, true)),
        Expr::Name(f) => f.id.chars().next().is_some_and(char::is_uppercase),
        // `pd.DataFrame(..)` builds data, not a callable.
        Expr::Attribute(f) => {
            f.attr.as_str() == "partial"
                || f.attr.chars().next().is_some_and(char::is_uppercase)
                    && !matches!(&*f.value, Expr::Name(m) if READING_MODULES.contains(&m.id.as_str()))
        }
        _ => false,
    }
}

// Whether `callable`, given a frame, may change it; `handed_self` when the method hands it the
// frame itself, where anything but a lambda or a function known only to look may.
fn callable_may_change(callable: &Expr, resolve: Resolve, handed_self: bool) -> bool {
    match callable {
        Expr::Lambda(_) => may_change_through(callable, resolve),
        Expr::Name(n) => match resolve(n.id.as_str()) {
            Callable::Changes => true,
            Callable::Unknown => handed_self,
            Callable::Looks | Callable::Other => false,
        },
        Expr::Attribute(_) => handed_self,
        Expr::Call(c) => made_callable(c, resolve),
        Expr::Starred(s) => match &*s.value {
            Expr::List(l) => l
                .elts
                .iter()
                .any(|e| callable_may_change(e, resolve, handed_self)),
            Expr::Tuple(t) => t
                .elts
                .iter()
                .any(|e| callable_may_change(e, resolve, handed_self)),
            _ => handed_self,
        },
        _ => false,
    }
}

// A call handing a callable that may change what it is given (`where(lambda d: d.insert(..))`);
// for `pipe`, any callable other than a lambda that only looks and gives back something new.
fn hands_on(call: &ast::ExprCall, resolve: Resolve) -> bool {
    let method = match &*call.func {
        Expr::Attribute(f) => f.attr.as_str(),
        _ => "",
    };
    let handed_self = HANDING_SELF.contains(&method);
    let arguments = call
        .arguments
        .args
        .iter()
        .chain(call.arguments.keywords.iter().map(|k| &k.value));
    let mut first = true;
    for argument in arguments {
        if method == "pipe" && std::mem::take(&mut first) {
            let Expr::Lambda(lambda) = argument else {
                return true;
            };
            // `df.pipe(lambda d: d)`: polars hands over the frame itself.
            if gives_back_param(lambda) {
                return true;
            }
        }
        if callable_may_change(argument, resolve, handed_self) {
            return true;
        }
    }
    false
}

// `lambda d: d`, `lambda d: d if c else d.head()`: a lambda that may give back what it is given.
pub(crate) fn gives_back_param(lambda: &ast::ExprLambda) -> bool {
    let params: Vec<&str> = lambda
        .parameters
        .iter()
        .flat_map(|p| p.iter())
        .map(|p| p.name().as_str())
        .collect();
    fn back(expr: &Expr, params: &[&str]) -> bool {
        match expr {
            Expr::Name(n) => params.contains(&n.id.as_str()),
            Expr::If(i) => back(&i.body, params) || back(&i.orelse, params),
            Expr::BoolOp(b) => b.values.iter().any(|v| back(v, params)),
            Expr::Named(n) => back(&n.value, params),
            other => holder_of(other).is_some_and(|h| back(h, params)),
        }
    }
    back(&lambda.body, &params)
}

/// A lambda whose body may change what it is given: a changing method or `inplace=True`, a
/// private method, the lambda's parameters handed to a function not known only to look, or a
/// walrus.
pub(crate) fn may_change_through(expr: &Expr, resolve: Resolve) -> bool {
    let Expr::Lambda(lambda) = expr else {
        return false;
    };
    let params: Vec<&str> = lambda
        .parameters
        .iter()
        .flat_map(|p| p.iter())
        .map(|p| p.name().as_str())
        .collect();
    let mut changes = Changes {
        params: &params,
        resolve,
        changes: false,
    };
    changes.visit_expr(&lambda.body);
    changes.changes
}
struct Changes<'p, 'r> {
    params: &'p [&'p str],
    resolve: Resolve<'r>,
    changes: bool,
}

impl Changes<'_, '_> {
    fn mentions(&self, expr: &Expr) -> bool {
        struct Finds<'p>(&'p [&'p str], bool);
        impl<'a> Visitor<'a> for Finds<'_> {
            fn visit_expr(&mut self, expr: &'a Expr) {
                if matches!(expr, Expr::Name(n) if self.0.contains(&n.id.as_str())) {
                    self.1 = true;
                }
                ast_visitor::walk_expr(self, expr);
            }
        }
        let mut finds = Finds(self.params, false);
        finds.visit_expr(expr);
        finds.1
    }

    fn call_changes(&self, call: &ast::ExprCall) -> bool {
        let in_place = call.arguments.keywords.iter().any(|k| match &k.arg {
            Some(a) => {
                matches!(a.as_str(), "inplace" | "in_place")
                    && !matches!(k.value, Expr::BooleanLiteral(ref b) if !b.value)
            }
            None => true,
        });
        if in_place {
            return true;
        }
        let given = call.arguments.args.iter().any(|a| self.mentions(a))
            || call
                .arguments
                .keywords
                .iter()
                .any(|k| self.mentions(&k.value));
        match &*call.func {
            Expr::Attribute(f) => {
                let attr = f.attr.as_str();
                if CHANGING.contains(&attr)
                    || ARRAY_CHANGING.contains(&attr)
                    || attr.starts_with('_') && !attr.starts_with("__")
                {
                    return true;
                }
                if hands_on(call, self.resolve) {
                    return true;
                }
                // `np.mean(s)`, `d.notna()`: a reading module's function or the frame's own
                // method; `ns.add(d)`, `operator.setitem(d, ..)`: anything else given it.
                let mut root = &*f.value;
                while let Expr::Attribute(a) = root {
                    root = &a.value;
                }
                let reading = matches!(root, Expr::Name(n) if READING_MODULES.contains(&n.id.as_str()))
                    || self.mentions(&f.value);
                given && !reading
            }
            Expr::Name(f) => {
                let name = f.id.as_str();
                if LOOKING.contains(&name) {
                    return false;
                }
                match (self.resolve)(name) {
                    Callable::Changes => true,
                    Callable::Looks => false,
                    Callable::Unknown | Callable::Other => given,
                }
            }
            other => given || self.mentions(other),
        }
    }
}

impl<'a> Visitor<'a> for Changes<'_, '_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if self.changes {
            return;
        }
        match expr {
            Expr::Call(call) if self.call_changes(call) => self.changes = true,
            Expr::Named(_) => self.changes = true,
            _ => ast_visitor::walk_expr(self, expr),
        }
    }
}
