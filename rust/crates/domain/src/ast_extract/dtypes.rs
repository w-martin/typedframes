use super::*;
use serde::{Deserialize, Serialize};

/// A column dtype, as polars names it. An unknown dtype is the column's absence from a table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) enum Dtype {
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Boolean,
    String,
    Binary,
    Date,
    Datetime,
    Time,
    Duration,
    Null,
}

pub(crate) type DtypeTable = HashMap<String, Dtype>;

/// A dtype a schema declares. `Column(type=int)` takes any integer width and `type=float` any
/// float width; a polars dtype (`x: pl.Int32`) takes only itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct Declared {
    pub(crate) dtype: Dtype,
    pub(crate) any_width: bool,
}

pub(crate) type DeclaredTable = HashMap<String, Declared>;

impl Declared {
    pub(crate) fn accepts(self, got: Dtype) -> bool {
        got == self.dtype
            || (self.any_width
                && (got.is_integer() && self.dtype.is_integer()
                    || got.is_float() && self.dtype.is_float()))
    }

    pub(crate) fn describe(self) -> String {
        match (
            self.any_width,
            self.dtype.is_integer(),
            self.dtype.is_float(),
        ) {
            (true, true, _) => "an integer (`int`)".to_string(),
            (true, _, true) => "a float (`float`)".to_string(),
            _ => self.dtype.name().to_string(),
        }
    }

    /// The dtype a frame annotated with this schema has, where the declaration fixes one.
    pub(crate) fn exact(self) -> Option<Dtype> {
        let widened = self.any_width && (self.dtype.is_integer() || self.dtype.is_float());
        (!widened).then_some(self.dtype)
    }
}

impl Dtype {
    pub(crate) fn is_integer(self) -> bool {
        matches!(
            self,
            Self::Int8
                | Self::Int16
                | Self::Int32
                | Self::Int64
                | Self::UInt8
                | Self::UInt16
                | Self::UInt32
                | Self::UInt64
        )
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8",
            Self::Int16 => "Int16",
            Self::Int32 => "Int32",
            Self::Int64 => "Int64",
            Self::UInt8 => "UInt8",
            Self::UInt16 => "UInt16",
            Self::UInt32 => "UInt32",
            Self::UInt64 => "UInt64",
            Self::Float32 => "Float32",
            Self::Float64 => "Float64",
            Self::Boolean => "Boolean",
            Self::String => "String",
            Self::Binary => "Binary",
            Self::Date => "Date",
            Self::Datetime => "Datetime",
            Self::Time => "Time",
            Self::Duration => "Duration",
            Self::Null => "Null",
        }
    }

    fn from_polars_name(name: &str) -> Option<Self> {
        Some(match name {
            "Int8" => Self::Int8,
            "Int16" => Self::Int16,
            "Int32" => Self::Int32,
            "Int64" => Self::Int64,
            "UInt8" => Self::UInt8,
            "UInt16" => Self::UInt16,
            "UInt32" => Self::UInt32,
            "UInt64" => Self::UInt64,
            "Float32" => Self::Float32,
            "Float64" => Self::Float64,
            "Boolean" => Self::Boolean,
            "String" | "Utf8" => Self::String,
            "Binary" => Self::Binary,
            "Date" => Self::Date,
            "Datetime" => Self::Datetime,
            "Time" => Self::Time,
            "Duration" => Self::Duration,
            "Null" => Self::Null,
            _ => return None,
        })
    }

    /// The dtype polars infers for a Python type, the mapping pyrefly uses for `Column(type=)`.
    fn from_python_type(name: &str) -> Option<Self> {
        Some(match name {
            "int" => Self::Int64,
            "float" => Self::Float64,
            "str" => Self::String,
            "bool" => Self::Boolean,
            "bytes" => Self::Binary,
            "date" => Self::Date,
            "datetime" => Self::Datetime,
            "time" => Self::Time,
            "timedelta" => Self::Duration,
            _ => return None,
        })
    }

    pub(crate) fn of_literal(class: LiteralClass) -> Self {
        match class {
            LiteralClass::Int => Self::Int64,
            LiteralClass::Float => Self::Float64,
            LiteralClass::Bool => Self::Boolean,
            LiteralClass::Str => Self::String,
            LiteralClass::Bytes => Self::Binary,
        }
    }
}

/// `pl.Int64`, `pl.Datetime("us")`, `polars.String`: the dtype it names, units aside. A
/// nested or parametrised type (`pl.List(..)`, `pl.Enum(..)`) is unknown.
pub(crate) fn polars_dtype(expr: &Expr) -> Option<Dtype> {
    let (target, called) = match expr {
        Expr::Call(call) => (&*call.func, true),
        other => (other, false),
    };
    let Expr::Attribute(attr) = target else {
        return None;
    };
    if !matches!(&*attr.value, Expr::Name(n) if matches!(n.id.as_str(), "pl" | "polars")) {
        return None;
    }
    let dtype = Dtype::from_polars_name(attr.attr.as_str())?;
    // Only the temporal types take parameters that leave the dtype itself unchanged.
    (!called || matches!(dtype, Dtype::Datetime | Dtype::Duration)).then_some(dtype)
}

/// `type=int` / `type=datetime.date` in a `Column(...)`.
pub(crate) fn python_type_dtype(expr: &Expr) -> Option<Dtype> {
    let name = match expr {
        Expr::Name(n) => n.id.as_str(),
        Expr::Attribute(a) => a.attr.as_str(),
        _ => return None,
    };
    Dtype::from_python_type(name)
}

/// A pandas/numpy dtype spelling in `astype`/`read_csv(dtype=)`: `"int64"`, `int`, `"string"`,
/// `np.float64`, `pl.Int64`. `object`, `"category"` and nullable extension types are unknown.
pub(crate) fn pandas_dtype(expr: &Expr) -> Option<Dtype> {
    if let Some(dtype) = polars_dtype(expr).or_else(|| python_type_dtype(expr)) {
        return Some(dtype);
    }
    let name = match expr {
        Expr::StringLiteral(s) => s.value.to_str(),
        Expr::Attribute(a) if matches!(&*a.value, Expr::Name(n) if matches!(n.id.as_str(), "np" | "numpy")) => {
            a.attr.as_str()
        }
        _ => return None,
    };
    Some(match name {
        "int8" => Dtype::Int8,
        "int16" => Dtype::Int16,
        "int32" => Dtype::Int32,
        "int64" | "int" => Dtype::Int64,
        "uint8" => Dtype::UInt8,
        "uint16" => Dtype::UInt16,
        "uint32" => Dtype::UInt32,
        "uint64" => Dtype::UInt64,
        "float32" => Dtype::Float32,
        "float64" | "float" => Dtype::Float64,
        "bool" | "bool_" => Dtype::Boolean,
        "str" | "string" | "str_" => Dtype::String,
        "datetime64" => Dtype::Datetime,
        "timedelta64" => Dtype::Duration,
        other if other.starts_with("datetime64[") => Dtype::Datetime,
        other if other.starts_with("timedelta64[") => Dtype::Duration,
        _ => return None,
    })
}

/// The dtype polars' strict constructor gives a column of literal elements: the first
/// non-null element's, when every element is a literal and none is null-only.
pub(crate) fn polars_literal_column_dtype(elements: &[Expr]) -> Option<Dtype> {
    let mut first = None;
    for element in elements {
        match classify_literal(element) {
            LiteralElement::Unknown => return None,
            LiteralElement::Null => {}
            LiteralElement::Scalar(class) => {
                first.get_or_insert(class);
            }
        }
    }
    first.map(Dtype::of_literal)
}

/// The dtype pandas gives a column of literal elements, where it is one of ours: a single
/// type with no nulls (a null makes ints float), or ints mixed with floats.
pub(crate) fn pandas_literal_column_dtype(elements: &[Expr]) -> Option<Dtype> {
    let mut classes = Vec::new();
    for element in elements {
        match classify_literal(element) {
            LiteralElement::Scalar(class) => classes.push(class),
            _ => return None,
        }
    }
    let first = *classes.first()?;
    if classes.iter().all(|c| *c == first) {
        return (first != LiteralClass::Bytes).then(|| Dtype::of_literal(first));
    }
    classes
        .iter()
        .all(|c| matches!(c, LiteralClass::Int | LiteralClass::Float))
        .then_some(Dtype::Float64)
}

/// `{"a": pl.Int64, ...}` or `pl.Schema({...})`: the dtypes of the columns it names.
pub(crate) fn dtype_mapping(expr: &Expr, read: fn(&Expr) -> Option<Dtype>) -> Option<DtypeTable> {
    let dict = match expr {
        Expr::Dict(dict) => dict,
        Expr::Call(call) if matches!(&*call.func, Expr::Attribute(a) if a.attr.as_str() == "Schema") => {
            match call.arguments.args.first()? {
                Expr::Dict(dict) => dict,
                _ => return None,
            }
        }
        _ => return None,
    };
    let mut table = DtypeTable::new();
    for item in &dict.items {
        let key = extract_string_literal(item.key.as_ref()?)?;
        if let Some(dtype) = read(&item.value) {
            table.insert(key.to_string(), dtype);
        }
    }
    Some(table)
}

/// The dtypes a schema class declares for its own columns: `x = Column(type=int)`,
/// `x: pl.String = Column(type=str, alias="y")`, or pyrefly's `x: pl.Int64`.
pub(crate) fn class_declared_dtypes(class_def: &ast::StmtClassDef) -> DeclaredTable {
    let mut table = DeclaredTable::new();
    for stmt in &class_def.body {
        let (target, annotation, value) = match stmt {
            Stmt::AnnAssign(ann) => (&*ann.target, Some(&*ann.annotation), ann.value.as_deref()),
            Stmt::Assign(assign) => match assign.targets.as_slice() {
                [target] => (target, None, Some(&*assign.value)),
                _ => continue,
            },
            _ => continue,
        };
        let Expr::Name(name) = target else {
            continue;
        };
        let column = value.and_then(column_call);
        let column_name = column
            .and_then(|call| keyword_value(call, "alias"))
            .and_then(extract_string_literal)
            .map_or_else(|| name.id.to_string(), str::to_string);
        let exact = |dtype| Declared {
            dtype,
            any_width: false,
        };
        let declared = match column {
            Some(call) => keyword_value(call, "type").and_then(|t| {
                python_type_dtype(t)
                    .map(|dtype| Declared {
                        dtype,
                        any_width: true,
                    })
                    .or_else(|| polars_dtype(t).map(exact))
            }),
            None if value.is_none() => annotation.and_then(polars_dtype).map(exact),
            None => None,
        };
        if let Some(declared) = declared {
            table.insert(column_name, declared);
        }
    }
    table
}

fn column_call(expr: &Expr) -> Option<&ast::ExprCall> {
    let Expr::Call(call) = expr else {
        return None;
    };
    let name = match &*call.func {
        Expr::Name(n) => n.id.as_str(),
        Expr::Attribute(a) => a.attr.as_str(),
        _ => return None,
    };
    (name == "Column").then_some(call)
}

pub(super) fn keyword_value<'a>(call: &'a ast::ExprCall, name: &str) -> Option<&'a Expr> {
    call.arguments
        .keywords
        .iter()
        .find(|k| k.arg.as_ref().map(|a| a.as_str()) == Some(name))
        .map(|k| &k.value)
}
