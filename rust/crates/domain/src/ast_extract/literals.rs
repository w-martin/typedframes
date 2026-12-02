use super::*;

/// The Python type of a scalar literal, as polars' constructors see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiteralClass {
    Int,
    Float,
    Bool,
    Str,
    Bytes,
}

impl LiteralClass {
    pub(crate) fn python_name(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
            Self::Bool => "bool",
            Self::Str => "str",
            Self::Bytes => "bytes",
        }
    }
}

/// One element of a column's literal data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiteralElement {
    Null,
    Scalar(LiteralClass),
    // A non-literal, a container, or an int polars would not read as Int64.
    Unknown,
}

pub(crate) fn classify_literal(expr: &Expr) -> LiteralElement {
    let class = match expr {
        Expr::NoneLiteral(_) => return LiteralElement::Null,
        Expr::NumberLiteral(n) => match &n.value {
            ast::Number::Int(i) if i.as_i64().is_some() => LiteralClass::Int,
            ast::Number::Float(_) => LiteralClass::Float,
            _ => return LiteralElement::Unknown,
        },
        Expr::UnaryOp(unary)
            if matches!(unary.op, ast::UnaryOp::USub | ast::UnaryOp::UAdd)
                && matches!(&*unary.operand, Expr::NumberLiteral(_)) =>
        {
            return classify_literal(&unary.operand);
        }
        Expr::BooleanLiteral(_) => LiteralClass::Bool,
        Expr::StringLiteral(_) | Expr::FString(_) => LiteralClass::Str,
        Expr::BytesLiteral(_) => LiteralClass::Bytes,
        _ => return LiteralElement::Unknown,
    };
    LiteralElement::Scalar(class)
}
