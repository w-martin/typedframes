//! Where a module may put a frame into another object's field: constructor arguments,
//! attribute assignments, and changes made to a field in place. Each records where the stored
//! value came from, when the code says.

use super::*;
use crate::ast_extract;
use crate::fast_hash::{FastMap, FastSet};
use ruff_python_ast::visitor::{self as ast_visitor, Visitor as _};
use ruff_text_size::{Ranged, TextSize};
use std::cell::OnceCell;

mod bindings;
mod calls;
mod class_refs;
mod finder;
mod held;
mod indirect;
mod loops;
mod origins;
mod rebound;
mod shadows;
mod uses;

use bindings::{single_bindings, Bound};
use calls::constructor;
use class_refs::class_aliases;
use finder::Finder;
pub(crate) use held::callee_text;
pub(crate) use uses::is_pure;

/// What a statement does to a field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Slot {
    /// A constructor argument, by keyword or position.
    Keyword(String),
    Position(usize),
    /// `obj.<field> = value`.
    Attribute(String),
    /// `obj.<field>["column"] = ...`: adds a column.
    Adds(String, String),
    /// Changed in place in a way that may remove columns.
    Changes(String),
    /// `C(*args)`, `C(**kwargs)` or the class handed on (`partial(C, ..)`): any constructor field.
    Unpacked,
    /// The field's frame handed to `callee` (see `callee_text`), which may change it.
    Passed(String, Forward),
}

/// `Forward::keyword` for a frame that may reach any parameter (an item of a container).
pub(crate) const ANY_PARAMETER: &str = "*";

/// A frame handed to `callee` (see `callee_text`) at `position` or as `keyword`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Forward {
    pub(crate) callee: String,
    pub(crate) position: Option<usize>,
    pub(crate) keyword: Option<String>,
    /// Whether the caller keeps what the call gives back.
    #[serde(default = "kept")]
    pub(crate) kept: bool,
}

fn kept() -> bool {
    true
}

/// What a function, method or class constructor may do to the frames it is given: its
/// positional parameters in order (without `self`), those it changes or lets escape (`*` for
/// all), and those it hands on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ParamEffects {
    pub(crate) params: Vec<String>,
    pub(crate) changed: std::collections::BTreeSet<String>,
    pub(crate) forwards: Vec<(String, Forward)>,
    /// Those it may hand back as its result: changed wherever the caller keeps the result.
    #[serde(default)]
    pub(crate) returned: std::collections::BTreeSet<String>,
    /// Edits anything in place or hands part of a parameter on (see `loops::reaches_items`).
    #[serde(default)]
    pub(crate) reaches: bool,
}

/// A store into a field of an object of `class` (as this module names it; empty when the
/// object's class is unknown).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct FieldStore {
    pub(crate) class: String,
    pub(crate) slot: Slot,
    pub(crate) line: usize,
    /// The expression the stored frame was made by, as written, when nothing else changed it.
    pub(crate) origin: Option<String>,
    /// `self.<field> = <param>` in `__init__`: what the constructor is given for `param`.
    #[serde(default)]
    pub(crate) param: Option<String>,
    /// The calls the local the frame was made in is also handed to.
    #[serde(default)]
    pub(crate) passes: Vec<Forward>,
}

const IN_PLACE: &str = "inplace";

/// A field a store names only at run time: any field.
pub(crate) const ANY_FIELD: &str = "*";

/// The callee of a `Forward` that stores the frame into another object or container.
pub(crate) const STORED: &str = "=";

// Methods that set or remove a container's items.
const CHANGES_ITEMS: &[&str] = &[
    "update",
    "pop",
    "popitem",
    "setdefault",
    "clear",
    "__setitem__",
    "__delitem__",
];

// Frame methods that always change the frame they are called on.
const MUTATORS: &[&str] = &["insert", "pop", "update", "__setitem__", "__delitem__"];

/// What a module stores into other objects.
#[derive(Default)]
pub(crate) struct Stores {
    /// Into fields of objects of unknown class, and of the classes `relevant` accepts.
    pub(crate) fields: Vec<FieldStore>,
    /// Names set from outside the code that defines them, so what SQL they were bound to may
    /// not be what they hold: `.attr` for an attribute set on another object or outside
    /// `__init__`, `name` for a module's name (set through the module, declared `global`, or a
    /// container whose items are set other than at module level).
    /// `*` (`.*`) stands for any name (attribute), set under a name the code computes.
    pub(crate) rebound: std::collections::BTreeSet<String>,
    /// Each function (`f`), method (`C.m`) and constructor (`C`): what it does to its frames.
    pub(crate) effects: HashMap<String, ParamEffects>,
    /// Attributes used in ways that may change or replace their frame, with the first such line.
    pub(crate) unsafe_uses: std::collections::BTreeMap<String, usize>,
    // Names imported inside functions.
    local_imports: FastSet<String>,
    // `from app.model import MemberFrame as MF` inside a function: `MF` is `MemberFrame`.
    local_aliases: FastMap<String, String>,
    // Classes already noted as handed on: one such store says it.
    escaped_classes: FastSet<String>,
}

/// The stores `module` makes into fields of objects of unknown class, and of the classes
/// `relevant` accepts (as the module names them), and the names it sets from outside.
pub(crate) fn field_stores(
    module: &ast::ModModule,
    source: &str,
    relevant: &dyn Fn(&str) -> bool,
    imported: &dyn Fn(&str) -> bool,
) -> Stores {
    let mut out = Stores::default();
    let lines = OnceCell::new();
    let aliases = class_aliases(&module.body);
    let module_names = OnceCell::new();
    let mut scope = StoreScope {
        source,
        relevant,
        imported,
        lines: &lines,
        aliases: &aliases,
        module_names: &module_names,
        module_body: &module.body,
        enclosing: FastSet::default(),
        class: None,
        derived: false,
        body: &module.body,
        origins: OnceCell::new(),
        holders: FastMap::default(),
        init_params: Vec::new(),
        params: Vec::new(),
        variadic: Vec::new(),
        loop_items: Vec::new(),
        locally_bound: OnceCell::new(),
        effects_key: None,
        place: Place::Module,
        out: &mut out,
    };
    for stmt in &module.body {
        scope.statement(stmt);
    }
    out.unsafe_uses = uses::unsafe_uses(module, source);
    out
}

struct StoreScope<'a, 'o> {
    source: &'a str,
    relevant: &'a dyn Fn(&str) -> bool,
    imported: &'a dyn Fn(&str) -> bool,
    // Where each line after the first starts, worked out at the first store.
    lines: &'a OnceCell<Vec<usize>>,
    aliases: &'a FastMap<&'a str, String>,
    // Worked out at the first origin read inside a function.
    module_names: &'a OnceCell<shadows::ModuleNames<'a>>,
    module_body: &'a [Stmt],
    // The locals and parameters of the functions this one is nested in.
    enclosing: FastSet<&'a str>,
    class: Option<&'a str>,
    // Whether `class` derives from another, whose attributes its `__init__` may set again.
    derived: bool,
    // The function being walked, whose locals bound once and never changed in place are
    // followed to what they were bound to.
    body: &'a [Stmt],
    origins: OnceCell<Bound<'a>>,
    // Parameters annotated with a class name, to that name.
    holders: FastMap<&'a str, &'a str>,
    // The parameters of the `__init__` being walked, not rebound or changed before stored.
    init_params: Vec<&'a str>,
    // The function's parameters, and its key in `Stores::effects`.
    params: Vec<&'a str>,
    // Of those, `*args` and `**kwargs`.
    variadic: Vec<&'a str>,
    // `for f in frames:`: loop names bound to the items of a parameter, to it.
    loop_items: Vec<(&'a str, &'a str)>,
    // Every name the function binds.
    locally_bound: OnceCell<FastSet<&'a str>>,
    effects_key: Option<String>,
    place: Place,
    out: &'o mut Stores,
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Module,
    Init,
    Function,
}

impl<'a> StoreScope<'a, '_> {
    fn function(&mut self, def: &'a ast::StmtFunctionDef) {
        let method = self.class.is_some() && !held::is_static(def);
        let params: Vec<&str> = def
            .parameters
            .iter()
            .map(|p| p.name().as_str())
            .skip(usize::from(method))
            .collect();
        let effects_key = match (self.class, def.name.as_str()) {
            (Some(class), "__init__") => class.to_string(),
            (Some(class), name) => format!("{class}.{name}"),
            (None, name) => name.to_string(),
        };
        let positional = def
            .parameters
            .posonlyargs
            .iter()
            .chain(&def.parameters.args);
        let positional = positional.skip(usize::from(method));
        let effects = ParamEffects {
            params: positional.map(|p| p.parameter.name.to_string()).collect(),
            reaches: loops::reaches_items(def),
            changed: loops::property_changes(def),
            ..ParamEffects::default()
        };
        self.out.effects.insert(effects_key.clone(), effects);
        let mut enclosing = self.enclosing.clone();
        if self.place != Place::Module {
            enclosing.extend(self.params.iter().copied());
            enclosing.extend(bindings::touched_names(self.body));
        }
        let loop_items = loops::loop_items(&def.body, &params);
        let mut inner = StoreScope {
            source: self.source,
            relevant: self.relevant,
            imported: self.imported,
            lines: self.lines,
            aliases: self.aliases,
            module_names: self.module_names,
            module_body: self.module_body,
            enclosing,
            class: self.class,
            derived: self.derived,
            body: &def.body,
            origins: OnceCell::new(),
            holders: holders(def),
            init_params: match (self.class, def.name.as_str()) {
                (Some(_), "__init__") => {
                    let touched = bindings::touched_names(&def.body);
                    def.parameters
                        .iter_non_variadic_params()
                        .skip(1)
                        .map(|p| p.parameter.name.as_str())
                        .filter(|p| !touched.contains(p))
                        .collect()
                }
                _ => Vec::new(),
            },
            params,
            variadic: [&def.parameters.vararg, &def.parameters.kwarg]
                .into_iter()
                .flatten()
                .map(|p| p.name.as_str())
                .collect(),
            loop_items,
            locally_bound: OnceCell::new(),
            effects_key: Some(effects_key.clone()),
            place: match (self.class, def.name.as_str()) {
                (Some(_), "__init__") => Place::Init,
                _ => Place::Function,
            },
            out: &mut *self.out,
        };
        for stmt in &def.body {
            inner.statement(stmt);
            // `d = d.copy()`: what `d` names from here on is not the caller's frame.
            if let Some(param) = held::copied_param(stmt, &inner.params) {
                inner.params.retain(|p| *p != param);
            }
        }
        self.note_indirect_changes(def, &effects_key);
    }

    // `receiver.<attr>` set here: from outside unless `receiver` is `self` in `__init__`.
    // `receiver` may be a module (`app.queries`, `sys.modules[..]`, an imported name), whose
    // `attr` is then a module-level name.
    pub(super) fn note_attribute(&mut self, receiver: &Expr, attr: &str) {
        // `q.env.loader = ..`: also changes what the global `env` gives (see `SqlExports::globals`).
        let Expr::Name(n) = receiver else {
            if let Expr::Attribute(a) = receiver {
                self.out.rebound.insert(format!("{}.", a.attr));
            }
            self.out.rebound.insert(attr.to_string());
            self.out.rebound.insert(format!(".{attr}"));
            return;
        };
        let name = n.id.as_str();
        let own = matches!(name, "self" | "cls");
        // `object.__setattr__(self, k, v)`: only this class's objects, and not as `__init__`
        // first fills them.
        if let (true, "*", Some(class)) = (own, attr, self.class) {
            if !(self.place == Place::Init && !self.derived) {
                self.out.rebound.insert(format!("{class}.*"));
            }
            return;
        }
        // A name not known to hold an object of a class may hold a module
        // (`mod = sys.modules[..]`): its attributes are module names.
        if (self.imported)(name)
            || self.out.local_imports.contains(name)
            || !own && !self.holders.contains_key(name)
        {
            self.out.rebound.insert(attr.to_string());
            self.out.rebound.insert(format!("{name}."));
        }
        if !(own && self.place == Place::Init && !self.derived) {
            self.out.rebound.insert(format!(".{attr}"));
        }
    }

    // Items of `container` set here, under `key` when the code spells it: the module-level walk
    // follows its own module's. Items of `obj.__dict__` or `vars(obj)` are `obj`'s attributes.
    fn note_items(&mut self, container: &Expr, key: Option<&str>) {
        match container {
            Expr::Name(n) if self.place != Place::Module => {
                self.out.rebound.insert(n.id.to_string());
                // `q = queries.QUERIES`, then `q["members"] = ..`: the table `q` was bound to.
                for value in bindings::values_of(self.body, n.id.as_str()) {
                    if !matches!(value, Expr::Name(v) if v.id == n.id) {
                        self.note_items(value, key);
                    }
                }
            }
            Expr::Attribute(a) if a.attr.as_str() == "__dict__" => {
                self.note_attribute(&a.value, key.unwrap_or("*"));
            }
            Expr::Call(c) if matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "vars") => {
                if let [receiver] = &c.arguments.args[..] {
                    self.note_attribute(receiver, key.unwrap_or("*"));
                }
            }
            Expr::Attribute(a) => self.note_attribute(&a.value, a.attr.as_str()),
            // `globals()["MEMBERS_SQL"] = ..`: the module's name.
            Expr::Call(c) if matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "globals") => {
                self.out.rebound.insert(key.unwrap_or("*").to_string());
            }
            _ => {}
        }
    }

    // The class `name` stands for, by an alias of it.
    fn class_alias(&self, name: &str) -> Option<String> {
        self.aliases
            .get(name)
            .or_else(|| self.out.local_aliases.get(name))
            .cloned()
    }

    // The attributes `name` was bound to.
    fn aliased(&self, name: &Expr) -> Vec<&'a ast::ExprAttribute> {
        let Expr::Name(n) = name else {
            return Vec::new();
        };
        self.bound()
            .attributes
            .get(n.id.as_str())
            .cloned()
            .unwrap_or_default()
    }

    fn statement(&mut self, stmt: &'a Stmt) {
        let mut finder = Finder {
            scope: self,
            looking: false,
            discarded: None,
        };
        ast_visitor::Visitor::visit_stmt(&mut finder, stmt);
    }

    fn bound(&self) -> &Bound<'a> {
        self.origins.get_or_init(|| single_bindings(self.body))
    }

    // The class of the object `receiver` names, as this module names it; empty when unknown.
    fn class_of(&self, receiver: &Expr) -> Option<String> {
        match receiver {
            Expr::Name(n) if n.id.as_str() == "self" => self.class.map(str::to_string),
            Expr::Name(n) => Some(
                self.holders
                    .get(n.id.as_str())
                    .map_or_else(String::new, |c| c.to_string()),
            ),
            _ => Some(String::new()),
        }
    }

    fn push(&mut self, class: String, slot: Slot, at: &impl Ranged, origin: Option<String>) {
        self.push_param(class, slot, at, origin, None);
    }

    // A store whose frame was made by `origin`, a local also handed to other calls.
    fn push_origin(
        &mut self,
        class: String,
        slot: Slot,
        at: &impl Ranged,
        origin: Option<(String, Vec<Forward>)>,
        param: Option<String>,
    ) {
        let (origin, passes) = origin.map_or((None, Vec::new()), |(o, p)| (Some(o), p));
        self.push_param(class, slot, at, origin, param);
        if let Some(store) = self.out.fields.last_mut() {
            store.passes = passes;
        }
    }

    fn push_param(
        &mut self,
        class: String,
        slot: Slot,
        at: &impl Ranged,
        origin: Option<String>,
        param: Option<String>,
    ) {
        // A store into an object's attribute may be into a frame class's field through a
        // mixin or a holder of any class: kept, by field, wherever made.
        let constructs = matches!(slot, Slot::Keyword(_) | Slot::Position(_) | Slot::Unpacked);
        let root = class.split('.').next().unwrap_or_default();
        let imported_here = self.out.local_imports.contains(root);
        if constructs && !class.is_empty() && !imported_here && !(self.relevant)(&class) {
            return;
        }
        let lines = self.lines.get_or_init(|| {
            let newlines = self.source.bytes().enumerate().filter(|(_, b)| *b == b'\n');
            newlines.map(|(i, _)| i + 1).collect()
        });
        let offset = usize::from(at.range().start());
        self.out.fields.push(FieldStore {
            class,
            slot,
            line: 1 + lines.partition_point(|&start| start <= offset),
            origin,
            param,
            passes: Vec::new(),
        });
    }
}

// Parameters annotated with a bare class name: `members: MemberFrame`.
fn holders(def: &ast::StmtFunctionDef) -> FastMap<&str, &str> {
    def.parameters
        .posonlyargs
        .iter()
        .chain(&def.parameters.args)
        .chain(&def.parameters.kwonlyargs)
        .filter_map(|p| match p.parameter.annotation.as_deref() {
            Some(Expr::Name(class)) => Some((p.parameter.name.as_str(), class.id.as_str())),
            // `"MemberFrame"`; not `"MemberFrame | None"`, whose class is not followed.
            Some(Expr::StringLiteral(class))
                if class.value.to_str().split('.').all(|part| {
                    !part.is_empty() && part.chars().all(|c| c.is_alphanumeric() || c == '_')
                }) =>
            {
                Some((p.parameter.name.as_str(), class.value.to_str()))
            }
            _ => None,
        })
        .collect()
}
