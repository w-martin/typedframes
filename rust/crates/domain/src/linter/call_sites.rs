use super::*;

// AST visitor collecting every bare-Name variable subscripted (`x["col"]`) or having a
// RESERVED_METHODS-named method called on it (`x.groupby(...)`) anywhere in the module
// — see `Linter::dataframe_shaped_usage`. Implements `Visitor` for the same reason as
// `StringBindingCollector`: nested bodies (if/for/while/with/try) are covered by the
// trait's default recursion for free. Flat and file-wide rather than scope-aware,
// matching `string_var_candidates`'s own tradeoff (see its docs) — a name collision
// across scopes can only make this signal slightly noisier, never silently miss a
// genuine one.
#[derive(Default)]
pub(super) struct DataFrameShapedUsageCollector {
    pub(super) names: std::collections::HashSet<String>,
    pub(super) uses: ResultUses,
    // Columns written by name, on any frame.
    pub(super) written: std::collections::BTreeSet<String>,
    function: Option<ruff_text_size::TextSize>,
    returns_frame: bool,
}

/// How the names of each function (by its start; `None` for the module) are used.
pub(super) type ResultUses = HashMap<Option<ruff_text_size::TextSize>, HashMap<String, ResultUse>>;

#[derive(Default)]
pub(super) struct ResultUse {
    // Something only a frame allows is done with it.
    pub(super) as_frame: bool,
    pub(super) keys: Vec<String>,
    // Times it is bound to something other than a later state of itself (`df = df.merge(..)`).
    pub(super) bindings: usize,
    // Attributes read off it that no frame has.
    pub(super) unframelike: Vec<String>,
    // Calls it is handed to: the callee as written, and its position or keyword.
    pub(super) passed: Vec<(String, Option<usize>, Option<String>)>,
    // `self.<attr> = it`.
    pub(super) stored: Vec<String>,
}

// Methods a Series, dict, list, string or database cursor does not share, `groupby` aside.
const FRAME_ONLY: &[&str] = &[
    "assign",
    "group_by",
    "groupby",
    "iterrows",
    "itertuples",
    "melt",
    "merge",
    "pivot",
    "pivot_table",
    "set_index",
    "to_parquet",
    "unpivot",
    "with_columns",
];

impl<'a> Visitor<'a> for DataFrameShapedUsageCollector {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(func) => {
                let returns_frame = func
                    .returns
                    .as_deref()
                    .is_some_and(ast_extract::extract_bare_dataframe_type);
                let outer = (self.function, self.returns_frame);
                (self.function, self.returns_frame) = (Some(func.range().start()), returns_frame);
                ast_visitor::walk_stmt(self, stmt);
                (self.function, self.returns_frame) = outer;
                return;
            }
            Stmt::Assign(assign) => {
                for name in assign.targets.iter().filter_map(Expr::as_name_expr) {
                    if !is_derived_from(&assign.value, name.id.as_str()) {
                        self.use_of(name).bindings += 1;
                    }
                }
                if let (Expr::Name(value), [Expr::Attribute(target)]) =
                    (&*assign.value, &assign.targets[..])
                {
                    if matches!(&*target.value, Expr::Name(n) if n.id.as_str() == "self") {
                        self.use_of(value).stored.push(target.attr.to_string());
                    }
                }
            }
            Stmt::Return(ret) if self.returns_frame => {
                if let Some(Expr::Name(name)) = ret.value.as_deref() {
                    self.use_of(name).as_frame = true;
                }
            }
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Subscript(subscript) => {
                if subscript.ctx.is_store() {
                    self.note_written(&subscript.slice);
                }
                if let Expr::Name(base) = &*subscript.value {
                    self.names.insert(base.id.to_string());
                    if let Some(key) = ast_extract::extract_string_literal(&subscript.slice) {
                        self.use_of(base).keys.push(key.to_string());
                    } else if subscript.slice.is_list_expr() {
                        self.use_of(base).as_frame = true;
                    }
                }
            }
            Expr::Call(call) => {
                self.note_written_by(call);
                self.note_reserved_method_call(call);
                self.note_passed(call);
            }
            Expr::Attribute(attr) => self.note_attribute(attr),
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }
}

// `name.merge(..)`, `name[mask]` and the like, but not a value taken from it by key.
fn is_derived_from(value: &Expr, name: &str) -> bool {
    match value {
        Expr::Name(n) => n.id.as_str() == name,
        Expr::Attribute(attr) => is_derived_from(&attr.value, name),
        Expr::Call(call) => call.func.is_attribute_expr() && is_derived_from(&call.func, name),
        Expr::Subscript(s) => !s.slice.is_string_literal_expr() && is_derived_from(&s.value, name),
        _ => false,
    }
}

impl DataFrameShapedUsageCollector {
    fn use_of(&mut self, name: &ast::ExprName) -> &mut ResultUse {
        self.uses
            .entry(self.function)
            .or_default()
            .entry(name.id.to_string())
            .or_default()
    }

    fn note_written(&mut self, key: &Expr) {
        // `frame.loc[rows, "column"] = ...`
        let key = key
            .as_tuple_expr()
            .and_then(|t| t.elts.last())
            .unwrap_or(key);
        if let Some(column) = ast_extract::extract_string_literal(key) {
            self.written.insert(column.to_string());
        }
        self.written
            .extend(ast_extract::extract_string_list(key).into_iter().flatten());
    }

    // `assign(x=..)`, `agg(x=..)`, `with_columns(x=..)`, `.alias("x")`, `rename(columns={..: "x"})`
    fn note_written_by(&mut self, call: &ast::ExprCall) {
        let Expr::Attribute(method) = &*call.func else {
            return;
        };
        match method.attr.as_str() {
            "assign" | "agg" | "aggregate" | "with_columns" | "select" => {
                let names = call
                    .arguments
                    .keywords
                    .iter()
                    .filter_map(|k| k.arg.as_ref());
                self.written.extend(names.map(|name| name.to_string()));
            }
            "alias" => {
                if let Some(name) = call.arguments.args.first() {
                    self.note_written(name);
                }
            }
            "rename" => {
                let keywords = call.arguments.keywords.iter().map(|k| &k.value);
                for mapping in call.arguments.args.iter().chain(keywords) {
                    for item in mapping.as_dict_expr().into_iter().flat_map(|d| &d.items) {
                        self.note_written(&item.value);
                    }
                }
            }
            _ => {}
        }
    }

    fn note_attribute(&mut self, attr: &ast::ExprAttribute) {
        let name = attr.attr.as_str();
        let Expr::Name(base) = &*attr.value else {
            return;
        };
        if matches!(base.id.as_str(), "self" | "cls") {
            return;
        }
        if FRAME_ONLY.contains(&name) {
            self.use_of(base).as_frame = true;
        } else if crate::constants::frame_attribute_libraries(name).is_none()
            && !RESERVED_METHODS.contains(&name)
        {
            self.use_of(base).unframelike.push(name.to_string());
        }
    }

    fn note_passed(&mut self, call: &ast::ExprCall) {
        let callee = match &*call.func {
            Expr::Name(n) => n.id.to_string(),
            Expr::Attribute(a) => match &*a.value {
                Expr::Name(receiver) => format!("{}.{}", receiver.id, a.attr),
                _ => return,
            },
            _ => return,
        };
        for (position, argument) in call.arguments.args.iter().enumerate() {
            if let Expr::Name(name) = argument {
                let passed = (callee.clone(), Some(position), None);
                self.use_of(name).passed.push(passed);
            }
        }
        for keyword in &call.arguments.keywords {
            if let (Some(arg), Expr::Name(name)) = (&keyword.arg, &keyword.value) {
                let passed = (callee.clone(), None, Some(arg.to_string()));
                self.use_of(name).passed.push(passed);
            }
        }
    }

    fn note_reserved_method_call(&mut self, call: &ruff_python_ast::ExprCall) {
        if let Expr::Attribute(attr) = &*call.func {
            if let Expr::Name(base) = &*attr.value {
                if RESERVED_METHODS.contains(&attr.attr.as_str()) {
                    self.names.insert(base.id.to_string());
                }
            }
        }
    }
}

// Syntactic position a DataFrame-shaped call was found in, tracked by
// `LoadCallSiteCollector` as it descends. Purely descriptive text for
// `--coverage-detail=explain`'s "why wasn't this counted" message -- it never
// affects `dataframes_total`/`dataframes_typed`, which come entirely from the
// targeted Assign/AnnAssign-only counting logic elsewhere in this file. Because of
// that separation, a site labelled `DirectAssignment` here is not a guarantee it WAS
// counted (an unusual annotation on an AnnAssign might still not resolve, e.g.) --
// only that its position matches the one shape the counting logic looks at. Counted
// vs not-counted is decided downstream, by cross-referencing `all_dataframe_calls`
// against `typed_sites`/`untyped_sites` by line.
#[derive(Clone, Copy)]
pub(super) enum CallContext {
    DirectAssignment,
    ReturnValue,
    CallArgument,
    CollectionElement,
    Other,
}

impl CallContext {
    pub(super) fn describe(self) -> &'static str {
        match self {
            CallContext::DirectAssignment => {
                "the direct value of a plain `x = ...` / `x: T = ...` assignment"
            }
            CallContext::ReturnValue => "a `return` value, not assigned to a variable first",
            CallContext::CallArgument => "passed directly as a call argument",
            CallContext::CollectionElement => "an element of a list/tuple/set/dict literal",
            CallContext::Other => {
                "nested inside another expression (an operator, attribute chain, \
                 comprehension, or similar)"
            }
        }
    }
}

// AST visitor collecting every `<LOAD_MODULES>.<LOAD_FUNCTIONS>(...)`-shaped call
// anywhere in the module -- see `Linter::all_dataframe_calls`. Deliberately does NOT
// try to replicate the targeted counting logic's full pattern matching (merge/concat,
// `DataFrame[Schema](...)`, `Schema.from_pandas(df)`, SQL connectors, ...): this is a
// dumb, unconditional, position-independent scan by design, so it can never drift out
// of sync with what the real counting logic recognizes as the project evolves.
// Classifying a found site as COUNTED vs NOT COUNTED happens downstream (cli.py, by
// cross-referencing line numbers against `typed_sites`/`untyped_sites`) -- this
// collector's only job is finding sites and describing WHERE syntactically each one
// was found, via `current_context`.
pub(super) struct LoadCallSiteCollector<'a> {
    pub(super) linter: &'a Linter,
    pub(super) sites: Vec<DataFrameCallSite>,
    pub(super) current_context: CallContext,
}

impl<'a> LoadCallSiteCollector<'a> {
    fn load_call_label(call: &ast::ExprCall) -> Option<String> {
        let Expr::Attribute(attr) = &*call.func else {
            return None;
        };
        let Expr::Name(base) = &*attr.value else {
            return None;
        };
        let module = base.id.as_str();
        let func = attr.attr.as_str();
        if LOAD_MODULES.contains(&module) && LOAD_FUNCTIONS.contains(&func) {
            Some(format!("{module}.{func}"))
        } else {
            None
        }
    }

    // Visit `expr` with `ctx` as the context for THIS node only -- restored
    // afterward, so a call found deeper inside `expr` (e.g. a nested load call in an
    // argument) gets its own, more specific context rather than inheriting `ctx`.
    fn visit_in_context(&mut self, expr: &'a Expr, ctx: CallContext) {
        let previous = self.current_context;
        self.current_context = ctx;
        self.visit_expr(expr);
        self.current_context = previous;
    }
}

impl<'a> Visitor<'a> for LoadCallSiteCollector<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Call(call) => {
                if let Some(label) = Self::load_call_label(call) {
                    let (line, col) = self.linter.source_location(call.range().start());
                    self.sites.push(DataFrameCallSite {
                        line,
                        col,
                        label,
                        context: self.current_context.describe().to_string(),
                    });
                }
                // Recurse into the call's own pieces with their own, more specific
                // contexts instead of falling through to the generic walk_expr
                // below, which would recurse everything with whatever context this
                // Call node itself inherited -- wrong for the arguments, a
                // different syntactic position than the call as a whole.
                if let Expr::Attribute(attr) = &*call.func {
                    self.visit_in_context(&attr.value, CallContext::Other);
                } else {
                    self.visit_in_context(&call.func, CallContext::Other);
                }
                for arg in &call.arguments.args {
                    self.visit_in_context(arg, CallContext::CallArgument);
                }
                for kw in &call.arguments.keywords {
                    self.visit_in_context(&kw.value, CallContext::CallArgument);
                }
            }
            Expr::List(list) => {
                for el in &list.elts {
                    self.visit_in_context(el, CallContext::CollectionElement);
                }
            }
            Expr::Tuple(tuple) => {
                for el in &tuple.elts {
                    self.visit_in_context(el, CallContext::CollectionElement);
                }
            }
            Expr::Set(set) => {
                for el in &set.elts {
                    self.visit_in_context(el, CallContext::CollectionElement);
                }
            }
            Expr::Dict(dict) => {
                for item in &dict.items {
                    if let Some(key) = &item.key {
                        self.visit_in_context(key, CallContext::Other);
                    }
                    self.visit_in_context(&item.value, CallContext::CollectionElement);
                }
            }
            // Everything else (BinOp, BoolOp, Compare, Subscript, Attribute,
            // comprehensions, lambdas, f-strings, ...): descend via the trait's
            // default recursion, resetting to Other first so a call found several
            // levels down isn't mislabeled with a context that only applied to an
            // ancestor several nodes back.
            _ => {
                self.current_context = CallContext::Other;
                ast_visitor::walk_expr(self, expr);
            }
        }
    }

    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Return(ret) => {
                if let Some(value) = &ret.value {
                    self.visit_in_context(value, CallContext::ReturnValue);
                }
            }
            Stmt::Assign(assign) if matches!(assign.targets.as_slice(), [Expr::Name(_)]) => {
                self.visit_in_context(&assign.value, CallContext::DirectAssignment);
            }
            Stmt::AnnAssign(ann) if matches!(&*ann.target, Expr::Name(_)) => {
                if let Some(value) = &ann.value {
                    self.visit_in_context(value, CallContext::DirectAssignment);
                }
            }
            _ => {
                self.current_context = CallContext::Other;
                ast_visitor::walk_stmt(self, stmt);
            }
        }
    }
}
