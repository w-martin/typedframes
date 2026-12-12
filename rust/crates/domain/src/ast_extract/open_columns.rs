use super::dtypes::keyword_value;
use super::*;
use std::cell::RefCell;

/// What a schema allows beyond the columns it names.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct OpenColumns {
    /// Any column at all: a pandera model without `strict`.
    pub(crate) any: bool,
    /// Columns one of these regexes matches, as Python's `re.match` does.
    pub(crate) patterns: Vec<String>,
    /// The named columns, in any case.
    #[serde(default)]
    pub(crate) any_case: bool,
    /// `strict="filter"`: validation drops the columns not declared. Not itself open.
    #[serde(default)]
    pub(crate) filter: bool,
}

impl OpenColumns {
    pub(crate) fn is_open(&self) -> bool {
        self.any || self.any_case || !self.patterns.is_empty()
    }

    pub(crate) fn include(&mut self, other: &OpenColumns) {
        self.any |= other.any;
        self.any_case |= other.any_case;
        self.filter |= other.filter;
        for pattern in &other.patterns {
            if !self.patterns.contains(pattern) {
                self.patterns.push(pattern.clone());
            }
        }
    }

    pub(crate) fn matches(&self, column: &str) -> bool {
        self.patterns.iter().any(|p| matches_start(p, column))
    }
}

thread_local! {
    static COMPILED: RefCell<HashMap<String, Option<regex::Regex>>> = RefCell::default();
}

// A pattern only Python's engine accepts (look-around, backreferences) may match anything.
fn matches_start(pattern: &str, column: &str) -> bool {
    COMPILED.with_borrow_mut(|compiled| {
        if !compiled.contains_key(pattern) {
            let regex = regex::Regex::new(&format!("^(?:{pattern})")).ok();
            compiled.insert(pattern.to_string(), regex);
        }
        compiled[pattern]
            .as_ref()
            .is_none_or(|regex| regex.is_match(column))
    })
}

pub(crate) fn is_regex(call: &ast::ExprCall) -> bool {
    matches!(keyword_value(call, "regex"), Some(Expr::BooleanLiteral(b)) if b.value)
}

fn constructor_name(call: &ast::ExprCall) -> Option<&str> {
    match &*call.func {
        Expr::Name(n) => Some(n.id.as_str()),
        Expr::Attribute(a) => Some(a.attr.as_str()),
        _ => None,
    }
}

/// `strict=`: `True` and `"filter"` both leave only declared columns. Anything the checker
/// cannot read counts as not strict.
pub(crate) fn is_strict(value: &Expr) -> bool {
    match value {
        Expr::BooleanLiteral(b) => b.value,
        Expr::StringLiteral(s) => s.value.to_str() == "filter",
        _ => false,
    }
}

pub(crate) fn is_filter(value: &Expr) -> bool {
    matches!(value, Expr::StringLiteral(s) if s.value.to_str() == "filter")
}

// A pandera model's own `class Config: strict = ...`.
fn config_strict(class_def: &ast::StmtClassDef) -> Option<&Expr> {
    let config = class_def.body.iter().find_map(|stmt| match stmt {
        Stmt::ClassDef(c) if c.name.as_str() == "Config" => Some(c),
        _ => None,
    })?;
    config.body.iter().rev().find_map(|stmt| {
        let (target, value) = match stmt {
            Stmt::Assign(a) => (a.targets.first()?, &*a.value),
            Stmt::AnnAssign(a) => (&*a.target, a.value.as_deref()?),
            _ => return None,
        };
        matches!(target, Expr::Name(n) if n.id.as_str() == "strict").then_some(value)
    })
}

/// What a schema class allows beyond the columns it names; `bases` is what each base schema
/// this file knows allows.
pub(crate) fn class_open_columns(
    class_def: &ast::StmtClassDef,
    bases: &[OpenColumns],
) -> OpenColumns {
    let mut open = OpenColumns::default();
    for base in bases {
        open.include(base);
    }
    let is_model = class_def.bases().iter().any(|base| match base {
        Expr::Name(n) => n.id.as_str() == "DataFrameModel",
        Expr::Attribute(a) => a.attr.as_str() == "DataFrameModel",
        _ => false,
    });
    let strict = config_strict(class_def);
    open.any = strict.map_or(open.any || is_model, |strict| !is_strict(strict));
    open.filter = strict.map_or(open.filter, is_filter);
    for stmt in &class_def.body {
        let value = match stmt {
            Stmt::AnnAssign(a) => a.value.as_deref(),
            Stmt::Assign(a) => Some(&*a.value),
            _ => None,
        };
        if let Some(Expr::Call(call)) = value {
            member_open_columns(call, &mut open);
        }
    }
    open
}

fn member_open_columns(call: &ast::ExprCall, open: &mut OpenColumns) {
    match constructor_name(call) {
        Some("Field") => {
            if let Some(alias) = keyword_value(call, "alias") {
                match extract_string_literal(alias) {
                    Some(pattern) if is_regex(call) => open.patterns.push(pattern.to_string()),
                    Some(_) => {}
                    // The column's name is not known, so no name can be ruled out.
                    None => open.any = true,
                }
            }
        }
        Some("ColumnSet") if is_regex(call) => match keyword_value(call, "members") {
            Some(Expr::List(members)) => open.patterns.extend(
                members
                    .elts
                    .iter()
                    .filter_map(extract_string_literal)
                    .map(str::to_string),
            ),
            Some(member) => match extract_string_literal(member) {
                Some(pattern) => open.patterns.push(pattern.to_string()),
                None => open.any = true,
            },
            None => {}
        },
        _ => {}
    }
}
