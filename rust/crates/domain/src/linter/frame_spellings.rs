//! Changes of a frame the statement walk does not see as such: a changing method reached
//! another way, or an in-place edit inside a larger expression.

use super::indirect_scan::{Scan, BOUND_CHANGING, LOOKING, READING_DUNDERS};
use super::*;

// Frame methods that change it in place.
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

impl Scan<'_> {
    // Frames a call may change other than through a parameter: holders stored elsewhere that
    // any code it runs may reach, and the frame's own changes by other spellings.
    pub(super) fn changed_by_call(&self, call: &ast::ExprCall) -> Vec<String> {
        let looks = match &*call.func {
            Expr::Name(f) => LOOKING.contains(&f.id.as_str()),
            Expr::Attribute(f) => matches!(&*f.value, Expr::Name(r) if self.tracked(r.id.as_str())),
            _ => false,
        };
        let mut frames: Vec<String> = if looks {
            Vec::new()
        } else {
            self.linter
                .indirect
                .escaped_holders
                .iter()
                .cloned()
                .collect()
        };
        frames.extend(self.remade(call));
        frames.extend(self.changed_another_way(call));
        frames.extend(self.nested_in_place(call));
        frames
    }

    // `[tag(d) for d in [df]]`, `{k: v.insert(..) for k, v in {"a": df}.items()}`: the frames
    // a comprehension's items may be.
    pub(super) fn comprehended_frames(&self, expr: &Expr) -> Vec<String> {
        let mut frames = self.linter.contained_frames(expr);
        let generators = match expr {
            Expr::ListComp(c) => &c.generators[..],
            Expr::SetComp(c) => &c.generators[..],
            Expr::DictComp(c) => &c.generators[..],
            Expr::Generator(c) => &c.generators[..],
            _ => return frames,
        };
        for generator in generators {
            frames.extend(self.linter.loose_frames(&generator.iter));
        }
        frames
    }

    // `type(df).__setitem__(df, ..)`, `df.__class__.insert(df, ..)`, `pd.DataFrame.insert(df, ..)`,
    // `[df][0].insert(..)`, `getattr(df, "insert")(..)`, `map(lambda d: d.insert(..), [df])`.
    pub(super) fn changed_another_way(&self, call: &ast::ExprCall) -> Vec<String> {
        let args = || {
            call.arguments
                .args
                .iter()
                .chain(call.arguments.keywords.iter().map(|k| &k.value))
        };
        let mut frames = Vec::new();
        match &*call.func {
            Expr::Attribute(f)
                if BOUND_CHANGING.contains(&f.attr.as_str())
                    && !matches!(&*f.value, Expr::Name(r) if self.tracked(r.id.as_str())) =>
            {
                frames.extend(self.linter.loose_frames(&f.value));
                frames.extend(args().flat_map(|a| self.linter.loose_frames(a)));
            }
            Expr::Call(g) if matches!(&*g.func, Expr::Name(n) if n.id.as_str() == "getattr") => {
                let changing = match g.arguments.args.get(1) {
                    Some(Expr::StringLiteral(s)) => {
                        let name = s.value.to_str();
                        BOUND_CHANGING.contains(&name)
                            || name.starts_with("__") && !READING_DUNDERS.contains(&name)
                    }
                    _ => true,
                };
                if let Some(object) = g.arguments.args.first().filter(|_| changing) {
                    frames.extend(self.linter.loose_frames(object));
                }
            }
            _ => {}
        }
        let changing_lambda = args().any(|a| {
            matches!(a, Expr::Lambda(l) if ruff_python_ast::helpers::any_over_expr(&l.body, &|e: &Expr| {
                matches!(e, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(f)
                    if BOUND_CHANGING.contains(&f.attr.as_str())))
            }))
        });
        if changing_lambda {
            frames.extend(args().flat_map(|a| self.linter.loose_frames(a)));
        }
        frames
    }

    // `[df.insert(0, "c", 1) for _ in xs]`, `f(df.pop("a"))`: an in-place edit that is not the
    // statement's own call.
    pub(super) fn nested_in_place(&self, call: &ast::ExprCall) -> Option<String> {
        let Expr::Attribute(f) = &*call.func else {
            return None;
        };
        let in_place = IN_PLACE.contains(&f.attr.as_str())
            || call
                .arguments
                .keywords
                .iter()
                .any(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "inplace"));
        let own = self.summarized == Some(call.range()) || self.followed == Some(call.range());
        let frame = f.value.as_name_expr()?.id.as_str();
        (in_place && !own && self.tracked(frame)).then(|| frame.to_string())
    }
}
