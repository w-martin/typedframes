//! Library calls that give back the very frame they are given.

use super::*;

/// `typing.cast(T, df)`, `df.pandera.add_schema(S)`, `S.validate(df, inplace=True)`: the frame
/// the call gives back as itself.
pub(crate) fn identity_operand(call: &ast::ExprCall) -> Option<&Expr> {
    let args = &call.arguments.args;
    match &*call.func {
        Expr::Name(f) if f.id.as_str() == "cast" => args.get(1),
        // `typing.cast`, `tp.cast` for `import typing as tp`; a frame's own `cast` takes one.
        Expr::Attribute(f)
            if f.attr.as_str() == "cast"
                && (is_typing(&f.value) || f.value.is_name_expr() && args.len() == 2) =>
        {
            args.get(1)
        }
        Expr::Attribute(f) if f.attr.as_str() == "add_schema" => Some(match &*f.value {
            Expr::Attribute(a) if a.attr.as_str() == "pandera" => &a.value,
            other => other,
        }),
        Expr::Attribute(f) if f.attr.as_str() == "validate" && in_place(call) => args.first(),
        _ => None,
    }
}

fn is_typing(expr: &Expr) -> bool {
    matches!(expr, Expr::Name(n) if matches!(n.id.as_str(), "typing" | "t"))
}

fn in_place(call: &ast::ExprCall) -> bool {
    call.arguments.keywords.iter().any(|k| {
        k.arg.as_ref().is_some_and(|a| a.as_str() == "inplace")
            && matches!(k.value, Expr::BooleanLiteral(ref b) if b.value)
    })
}

/// `weakref.proxy(d)`: the object itself, reached through the proxy.
pub(crate) fn proxies(call: &ast::ExprCall) -> bool {
    match &*call.func {
        Expr::Name(f) => f.id.as_str() == "proxy",
        Expr::Attribute(f) => f.attr.as_str() == "proxy",
        _ => false,
    }
}
