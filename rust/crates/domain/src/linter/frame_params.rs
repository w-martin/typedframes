//! Parameters, constructor fields and attributes annotated as frames: places where a value
//! handed over is certainly a frame.

use super::*;

/// Callable -> its parameters annotated as frames, by position (`usize::MAX` for keyword-only)
/// and name. A function is keyed `f`, a class `C` (its constructor) and a method `C.m`;
/// positions leave out `self`.
pub(crate) type FrameParams = HashMap<String, Vec<(usize, String)>>;

/// Class -> its attributes annotated as frames.
pub(crate) type FrameAttributes = HashMap<String, Vec<String>>;

/// A class with frame attributes, or one that may derive from one: its constructor's
/// parameters, leaving out `self`, whether an `__init__` (rather than its annotated fields)
/// gives them, and its bases as written.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Constructor {
    pub(crate) params: Vec<String>,
    pub(crate) init: bool,
    #[serde(default)]
    pub(crate) bases: Vec<String>,
    /// Holds no frame itself: only a base may.
    #[serde(default)]
    pub(crate) subclass_only: bool,
    /// A dataclass whose generated constructor's positions are not its fields in order:
    /// `field(init=False)`, `KW_ONLY`, `InitVar` or decorator options.
    #[serde(default)]
    pub(crate) irregular: bool,
    /// Code of the class's own that may change or replace what its fields hold: a decorator
    /// other than `dataclass`, a metaclass, a dunder hook such as `__setattr__` or
    /// `__post_init__`, or a decorated method such as a validator.
    #[serde(default)]
    pub(crate) hooks: bool,
    /// Fields given a value in the class body, and constructor parameters with a default: what
    /// a field holds when the caller leaves it out.
    #[serde(default)]
    pub(crate) defaults: Vec<String>,
}

pub(crate) type FrameConstructors = HashMap<String, Constructor>;

#[derive(Default)]
pub(crate) struct FrameSites {
    pub(crate) params: FrameParams,
    pub(crate) attributes: FrameAttributes,
    pub(crate) constructors: FrameConstructors,
}

/// `pd.DataFrame`, `Annotated[pl.DataFrame, S]`, `DataFrame[S]`, optionally `| None`.
pub(crate) fn is_frame_annotation(expr: &Expr) -> bool {
    if ast_extract::extract_frame_parameter_type(expr)
        || ast_extract::extract_schema_from_annotation(expr).is_some()
    {
        return true;
    }
    match expr {
        Expr::BinOp(op) if matches!(op.op, ast::Operator::BitOr) => {
            is_frame_annotation(&op.left) || is_frame_annotation(&op.right)
        }
        Expr::Subscript(s) if matches!(&*s.value, Expr::Name(n) if n.id.as_str() == "Optional") => {
            is_frame_annotation(&s.slice)
        }
        _ => false,
    }
}

pub(crate) fn frame_params(module: &ModModule) -> FrameSites {
    let mut sites = FrameSites::default();
    let dataclass = crate::sql_sources::dataclass_spellings(&module.body);
    for stmt in &module.body {
        match stmt {
            Stmt::FunctionDef(def) => {
                let found = annotated_params(def, 0);
                if !found.is_empty() {
                    sites.params.insert(def.name.to_string(), found);
                }
            }
            Stmt::ClassDef(class) => class_frames(class, &dataclass, &mut sites),
            _ => {}
        }
    }
    sites
}

fn annotated_params(def: &ast::StmtFunctionDef, skip: usize) -> Vec<(usize, String)> {
    let is_frame = |p: &ast::ParameterWithDefault| {
        p.parameter
            .annotation
            .as_deref()
            .is_some_and(is_frame_annotation)
    };
    let positional = def
        .parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .skip(skip)
        .enumerate()
        .filter(|(_, p)| is_frame(p))
        .map(|(i, p)| (i, p.parameter.name.to_string()));
    let keyword = def
        .parameters
        .kwonlyargs
        .iter()
        .filter(|p| is_frame(p))
        .map(|p| (usize::MAX, p.parameter.name.to_string()));
    positional.chain(keyword).collect()
}

fn class_frames(class: &ast::StmtClassDef, dataclass: &[String], sites: &mut FrameSites) {
    let name = class.name.as_str();
    let mut all_fields = Vec::new();
    let mut fields = Vec::new();
    let mut attrs = Vec::new();
    let mut init = None;
    for stmt in &class.body {
        match stmt {
            Stmt::AnnAssign(a) => {
                if let Expr::Name(target) = &*a.target {
                    if is_frame_annotation(&a.annotation) {
                        fields.push((all_fields.len(), target.id.to_string()));
                        attrs.push(target.id.to_string());
                    }
                    if !is_class_var(&a.annotation) {
                        all_fields.push(target.id.to_string());
                    }
                }
            }
            Stmt::FunctionDef(def) if def.name.as_str() == "__init__" => init = Some(def),
            Stmt::FunctionDef(def) => {
                let found = annotated_params(def, 1);
                if !found.is_empty() {
                    sites.params.insert(format!("{name}.{}", def.name), found);
                }
            }
            _ => {}
        }
    }
    let (constructor, signature) = match init {
        Some(init) => {
            let found = annotated_params(init, 1);
            attrs.extend(init_frame_attributes(init, &found));
            let params = init
                .parameters
                .posonlyargs
                .iter()
                .chain(&init.parameters.args)
                .skip(1)
                .map(|p| p.parameter.name.to_string())
                .collect();
            let signature = Constructor {
                params,
                init: true,
                ..Constructor::default()
            };
            (found, signature)
        }
        None => (
            fields,
            Constructor {
                params: all_fields,
                ..Constructor::default()
            },
        ),
    };
    let signature = Constructor {
        bases: class_bases(class),
        subclass_only: attrs.is_empty(),
        irregular: irregular(class),
        hooks: hooks(class, dataclass),
        defaults: defaults(class, init),
        ..signature
    };
    if !constructor.is_empty() {
        sites.params.insert(name.to_string(), constructor);
    }
    if !signature.subclass_only || !signature.bases.is_empty() {
        sites.constructors.insert(name.to_string(), signature);
    }
    if !attrs.is_empty() {
        sites.attributes.insert(name.to_string(), attrs);
    }
}

// The bases that may be classes of the project: `Base` or `module.Base`.
fn class_bases(class: &ast::StmtClassDef) -> Vec<String> {
    class
        .bases()
        .iter()
        .filter_map(|base| match base {
            Expr::Name(n) if matches!(n.id.as_str(), "object" | "Protocol" | "Generic") => None,
            _ => dotted(base),
        })
        .collect()
}

fn dotted(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) => Some(n.id.to_string()),
        Expr::Attribute(a) => Some(format!("{}.{}", dotted(&a.value)?, a.attr)),
        _ => None,
    }
}

// Dunder methods that only describe or compare an object.
const PLAIN_DUNDERS: &[&str] = &[
    "__init__",
    "__repr__",
    "__str__",
    "__eq__",
    "__ne__",
    "__hash__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__len__",
    "__bool__",
    "__iter__",
    "__contains__",
    "__format__",
];

// Method decorators that change nothing about the object's fields.
const PLAIN_DECORATORS: &[&str] = &[
    "property",
    "staticmethod",
    "classmethod",
    "cached_property",
    "abstractmethod",
    "override",
];

// Whether the class has code of its own that may change what its fields hold.
// `dataclass`: how the module spells the standard library's (see `dataclass_spellings`).
fn hooks(class: &ast::StmtClassDef, dataclass: &[String]) -> bool {
    let name_of = |expr: &Expr| -> Option<String> {
        let head = match expr {
            Expr::Call(c) => &*c.func,
            other => other,
        };
        match head {
            Expr::Name(n) => Some(n.id.to_string()),
            Expr::Attribute(a) => Some(a.attr.to_string()),
            _ => None,
        }
    };
    let spelled = |expr: &Expr| match expr {
        Expr::Call(c) => crate::sql_sources::callee_text(&c.func, None),
        other => crate::sql_sources::callee_text(other, None),
    };
    let decorated = class
        .decorator_list
        .iter()
        .any(|d| !dataclass.contains(&spelled(&d.expression)));
    let methods = class.body.iter().any(|stmt| {
        let Stmt::FunctionDef(def) = stmt else {
            return false;
        };
        let name = def.name.as_str();
        let dunder = name.starts_with("__") && name.ends_with("__");
        let plain_decorators = def.decorator_list.iter().all(|d| match &d.expression {
            // `@frame.setter`: a property's own setter.
            Expr::Attribute(a) if matches!(a.attr.as_str(), "setter" | "deleter") => false,
            e => name_of(e).is_some_and(|n| PLAIN_DECORATORS.contains(&n.as_str())),
        });
        dunder && !PLAIN_DUNDERS.contains(&name) || !plain_decorators
    });
    // `tag = tag`: a function bound in the body; `super().__init__(..)`: a base's constructor run
    // with what the method chooses.
    let bound = class.body.iter().any(|stmt| match stmt {
        Stmt::Assign(a) => !is_literal(&a.value),
        Stmt::AnnAssign(a) => a
            .value
            .as_deref()
            .is_some_and(|v| matches!(v, Expr::Name(_) | Expr::Attribute(_) | Expr::Lambda(_))),
        _ => false,
    });
    let runs_init = class.body.iter().any(|stmt| match stmt {
        Stmt::FunctionDef(def) => calls_init(&def.body),
        _ => false,
    });
    // Another base's methods may set the field (`class C(Loader, MemberFrame)`).
    let trivial = |base: &Expr| {
        let base = match base {
            Expr::Subscript(s) => &*s.value,
            other => other,
        };
        name_of(base)
            .is_some_and(|n| matches!(n.as_str(), "object" | "Generic" | "Protocol" | "ABC"))
    };
    let mixed = class.bases().iter().filter(|b| !trivial(b)).count() > 1;
    decorated || !class.keywords().is_empty() || methods || bound || runs_init || mixed
}

fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::StringLiteral(_)
        | Expr::BytesLiteral(_)
        | Expr::NumberLiteral(_)
        | Expr::BooleanLiteral(_)
        | Expr::NoneLiteral(_)
        | Expr::EllipsisLiteral(_) => true,
        Expr::Tuple(t) => t.elts.iter().all(is_literal),
        Expr::List(l) => l.elts.iter().all(is_literal),
        Expr::UnaryOp(u) => is_literal(&u.operand),
        _ => false,
    }
}

fn calls_init(body: &[Stmt]) -> bool {
    struct Finds(bool);
    impl<'a> ruff_python_ast::visitor::Visitor<'a> for Finds {
        fn visit_expr(&mut self, expr: &'a Expr) {
            if let Expr::Call(c) = expr {
                if matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "__init__") {
                    self.0 = true;
                }
            }
            ruff_python_ast::visitor::walk_expr(self, expr);
        }
    }
    let mut finds = Finds(false);
    for stmt in body {
        ruff_python_ast::visitor::Visitor::visit_stmt(&mut finds, stmt);
    }
    finds.0
}

fn defaults(class: &ast::StmtClassDef, init: Option<&ast::StmtFunctionDef>) -> Vec<String> {
    let fields = class.body.iter().filter_map(|stmt| match stmt {
        Stmt::AnnAssign(a) if a.value.is_some() => match &*a.target {
            Expr::Name(n) => Some(n.id.to_string()),
            _ => None,
        },
        _ => None,
    });
    let params = init.into_iter().flat_map(|init| {
        init.parameters
            .iter_non_variadic_params()
            .filter(|p| p.default.is_some())
            .map(|p| p.parameter.name.to_string())
    });
    fields.chain(params).collect()
}

// Whether a dataclass's fields are not simply its constructor's parameters in order.
fn irregular(class: &ast::StmtClassDef) -> bool {
    let named = |expr: &Expr, names: &[&str]| match expr {
        Expr::Name(n) => names.contains(&n.id.as_str()),
        Expr::Attribute(a) => names.contains(&a.attr.as_str()),
        _ => false,
    };
    // `kw_only=True`, `init=False`: the generated constructor's positions are not the fields'.
    let configured = class.decorator_list.iter().any(|d| match &d.expression {
        Expr::Call(c) => c.arguments.keywords.iter().any(|k| {
            k.arg
                .as_ref()
                .is_some_and(|a| matches!(a.as_str(), "kw_only" | "init"))
        }),
        _ => false,
    });
    let special = class.body.iter().any(|stmt| {
        let Stmt::AnnAssign(a) = stmt else {
            return false;
        };
        let head = match &*a.annotation {
            Expr::Subscript(s) => &*s.value,
            other => other,
        };
        named(head, &["KW_ONLY", "InitVar"])
            || matches!(a.value.as_deref(), Some(Expr::Call(c)) if named(&c.func, &["field"]))
    });
    configured || special
}

fn is_class_var(annotation: &Expr) -> bool {
    let base = match annotation {
        Expr::Subscript(s) => &*s.value,
        other => other,
    };
    match base {
        Expr::Name(n) => n.id.as_str() == "ClassVar",
        Expr::Attribute(a) => a.attr.as_str() == "ClassVar",
        _ => false,
    }
}

// `self.frame: pd.DataFrame = ...`, or `self.frame = frame` from a frame parameter.
fn init_frame_attributes(
    init: &ast::StmtFunctionDef,
    frame_params: &[(usize, String)],
) -> Vec<String> {
    let mut found = Vec::new();
    for stmt in &init.body {
        let (target, value, annotated) = match stmt {
            Stmt::AnnAssign(a) => (
                &*a.target,
                a.value.as_deref(),
                is_frame_annotation(&a.annotation),
            ),
            Stmt::Assign(a) if a.targets.len() == 1 => (&a.targets[0], Some(&*a.value), false),
            _ => continue,
        };
        let Expr::Attribute(attr) = target else {
            continue;
        };
        if !matches!(&*attr.value, Expr::Name(n) if n.id.as_str() == "self") {
            continue;
        }
        let from_frame_param = matches!(value, Some(Expr::Name(v))
            if frame_params.iter().any(|(_, p)| p == v.id.as_str()));
        if annotated || from_frame_param {
            found.push(attr.attr.to_string());
        }
    }
    found
}

impl Linter {
    // Whether a value used as `uses` describes is handed to a parameter, constructor field or
    // attribute annotated as a frame.
    pub(super) fn handed_to_frame(&self, uses: &call_sites::ResultUse) -> bool {
        let to_param = uses.passed.iter().any(|(callee, position, keyword)| {
            self.frame_params_of(callee).is_some_and(|params| {
                params
                    .iter()
                    .any(|(i, name)| Some(*i) == *position || keyword.as_deref() == Some(name))
            })
        });
        let to_attribute = || {
            let class = self.current_class_name.as_deref();
            let attrs = class.and_then(|c| self.frame_attributes.get(c));
            uses.stored
                .iter()
                .any(|attr| attrs.is_some_and(|a| a.contains(attr)))
        };
        to_param || to_attribute()
    }

    fn frame_params_of(&self, callee: &str) -> Option<Vec<(usize, String)>> {
        let (class, method) = match callee.split_once('.') {
            None => (callee.to_string(), None),
            Some(("self", method)) => (self.current_class_name.clone()?, Some(method)),
            Some((receiver, method)) if !method.contains('.') => {
                (self.instance_classes.get(receiver)?.clone(), Some(method))
            }
            Some(_) => return None,
        };
        let key = |c: &str| method.map_or_else(|| c.to_string(), |m| format!("{c}.{m}"));
        if let Some(found) = self.frame_params.get(&key(&class)) {
            return Some(found.clone());
        }
        let (file, original) = self.imported_module_files.get(&class)?;
        let entry = self.project_index.as_ref()?.files.get(file)?;
        entry.frame_params.get(&key(original)).cloned()
    }
}
