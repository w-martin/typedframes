use super::*;
use ast_extract::Declared;
use ruff_python_ast::visitor::walk_expr;

// Methods that change a frame in place.
pub(super) const MUTATING_METHODS: &[&str] = &[
    "insert",
    "pop",
    "update",
    "insert_column",
    "replace_column",
    "drop_in_place",
    "__setitem__",
];

// Builtins that read a frame without changing it.
const READING_BUILTINS: &[&str] = &[
    "print",
    "len",
    "isinstance",
    "type",
    "repr",
    "str",
    "id",
    "display",
    "hash",
    "bool",
];

impl Linter {
    // A required column whose dtype both sides know, and that differs.
    pub(super) fn check_dtype_fit(
        &self,
        frame: &Expr,
        required: &[(String, Declared)],
        fit: &exact_frames::FrameFit,
        errors: &mut Vec<LintError>,
    ) {
        if required.is_empty() {
            return;
        }
        let Some(have) = self.frame_dtypes_of(frame) else {
            return;
        };
        for (column, want) in required {
            let Some(got) = have.get(column) else {
                continue;
            };
            if want.accepts(*got) {
                continue;
            }
            errors.push(LintError {
                line: fit.at.0,
                col: fit.at.1,
                code: CODE_COLUMN_TYPE_MISMATCH.to_string(),
                message: format!(
                    "Column '{column}' of '{}' {} is {}, but its schema declares {}",
                    fit.label,
                    fit.target,
                    got.name(),
                    want.describe()
                ),
                severity: "error".to_string(),
            });
        }
    }

    // The declared dtypes of a schema, sorted by column, for a requirement.
    pub(crate) fn declared_requirement(&self, schema: &str) -> Vec<(String, Declared)> {
        let mut required: Vec<(String, Declared)> = self
            .declared_dtypes
            .get(schema)
            .map(|table| table.iter().map(|(c, d)| (c.clone(), *d)).collect())
            .unwrap_or_default();
        required.sort();
        required
    }

    fn is_frame_name(&self, name: &str) -> bool {
        self.variables.contains_key(name) || self.untracked_dtypes.contains_key(name)
    }

    // Before a statement: a name it rebinds no longer holds the frame whose dtypes were known.
    pub(super) fn forget_rebound_dtypes(&mut self, stmt: &Stmt) {
        if self.untracked_dtypes.is_empty() && self.alias_groups.is_empty() {
            return;
        }
        let mut targets: Vec<&Expr> = match stmt {
            Stmt::Assign(s) => s.targets.iter().collect(),
            Stmt::AugAssign(s) => vec![&*s.target],
            Stmt::AnnAssign(s) => vec![&*s.target],
            Stmt::Delete(s) => s.targets.iter().collect(),
            Stmt::For(s) => vec![&*s.target],
            Stmt::With(s) => s
                .items
                .iter()
                .filter_map(|i| i.optional_vars.as_deref())
                .collect(),
            _ => Vec::new(),
        };
        let mut names = Vec::new();
        while let Some(target) = targets.pop() {
            match target {
                Expr::Name(n) => names.push(n.id.to_string()),
                Expr::Tuple(t) => targets.extend(t.elts.iter()),
                Expr::List(l) => targets.extend(l.elts.iter()),
                Expr::Starred(s) => targets.push(&s.value),
                _ => {}
            }
        }
        match stmt {
            Stmt::FunctionDef(def) => names.push(def.name.to_string()),
            Stmt::ClassDef(def) => names.push(def.name.to_string()),
            Stmt::Import(_) | Stmt::ImportFrom(_) | Stmt::Global(_) | Stmt::Nonlocal(_) => {
                self.untracked_dtypes.clear();
            }
            _ => {}
        }
        let mut walrus = WalrusCollector { names: Vec::new() };
        for expr in own_expressions(stmt) {
            ruff_python_ast::visitor::Visitor::visit_expr(&mut walrus, expr);
        }
        names.extend(walrus.names);
        for name in names {
            self.untracked_dtypes.remove(&name);
            self.alias_groups.remove(&name);
        }
    }

    // After a statement: every frame it may have written to has no known dtypes from here on.
    // Before a statement runs: the frames it may write to, with the schemas they hold now (a
    // write may rebind the name to a fresh one).
    pub(super) fn dtype_writes_before(&self, stmt: &Stmt) -> Vec<(String, Option<String>, bool)> {
        let mut written: Vec<String> = Vec::new();
        let mut followed: Vec<String> = Vec::new();
        let targets: Vec<&Expr> = match stmt {
            Stmt::Assign(s) => s.targets.iter().collect(),
            Stmt::AugAssign(s) => vec![&*s.target],
            Stmt::AnnAssign(s) => vec![&*s.target],
            Stmt::Delete(s) => s.targets.iter().collect(),
            _ => Vec::new(),
        };
        for target in targets {
            if let Expr::Subscript(_) | Expr::Attribute(_) = target {
                // `df["x"] = ..`, `df.loc[.., "x"] = ..`: a column write the checker follows,
                // unless a function writes a frame it reads from outside (the write lands on
                // the outer frame, which the checker does not update).
                match column_write_target(target) {
                    Some((recv, _))
                        if !matches!(stmt, Stmt::Delete(_)) && !self.outer_frame(&recv) =>
                    {
                        followed.push(recv);
                    }
                    _ => written.extend(root_name(target)),
                }
            }
        }
        let mut calls = WriteCalls {
            linter: self,
            written: &mut written,
        };
        for expr in own_expressions(stmt) {
            calls.visit_expr(expr);
        }
        let schema = |name: &String| self.variables.get(name).map(|(s, _)| s.clone());
        let followed = followed
            .into_iter()
            .filter(|name| !written.contains(name))
            .map(|name| (name.clone(), schema(&name), true));
        written
            .iter()
            .map(|name| (name.clone(), schema(name), false))
            .chain(followed)
            .collect()
    }

    // After it ran: those frames, under whatever schema they hold before or after, no longer have
    // known dtypes, and another name for the same frame no longer has known columns either.
    pub(super) fn note_dtype_writes(&mut self, written: Vec<(String, Option<String>, bool)>) {
        for (name, before, followed) in written {
            if !followed {
                self.unfollowed_writes.extend(before.clone());
                if let Some((schema, _)) = self.variables.get(&name) {
                    self.unfollowed_writes.insert(schema.clone());
                }
            }
            self.untracked_dtypes.remove(&name);
            self.dtype_unknown.extend(before);
            if let Some((schema, _)) = self.variables.get(&name) {
                self.dtype_unknown.insert(schema.clone());
            }
            self.forget_other_aliases(&name);
        }
    }

    // `frame.insert_column(..)`, `frame.drop_in_place(..)`, `frame.replace_column(..)`,
    // `frame.hstack(.., in_place=True)`: polars changes the columns in place, which the checker
    // does not follow, so they are unknown from here on.
    pub(super) fn forget_polars_in_place_edits(&mut self, stmt: &Stmt) {
        let Stmt::Expr(expr_stmt) = stmt else {
            return;
        };
        let Expr::Call(call) = &*expr_stmt.value else {
            return;
        };
        let Expr::Attribute(attr) = &*call.func else {
            return;
        };
        let Expr::Name(frame) = &*attr.value else {
            return;
        };
        let in_place = match attr.attr.as_str() {
            "insert_column" | "drop_in_place" | "replace_column" => true,
            "hstack" => keyword(call, "in_place").is_some(),
            _ => false,
        };
        if in_place && self.is_polars_receiver(&attr.value) {
            self.variables.remove(frame.id.as_str());
        }
    }

    // `w = src` then a write through `w`: the checker follows the write on `w` only.
    fn forget_other_aliases(&mut self, name: &str) {
        let Some(group) = self.alias_groups.get(name).copied() else {
            return;
        };
        let others: Vec<String> = self
            .alias_groups
            .iter()
            .filter(|(n, g)| **g == group && n.as_str() != name)
            .map(|(n, _)| n.clone())
            .collect();
        for other in others {
            self.alias_groups.remove(&other);
            self.variables.remove(&other);
            self.open_frames.remove(&other);
            self.untracked_dtypes.remove(&other);
        }
        self.alias_groups.remove(name);
    }
}

fn root_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(name) => Some(name.id.to_string()),
        Expr::Subscript(sub) => root_name(&sub.value),
        Expr::Attribute(attr) => root_name(&attr.value),
        _ => None,
    }
}

// A frame changed by a call: an in-place method on it, or handing it to a function, which may
// write to it.
struct WriteCalls<'a> {
    linter: &'a Linter,
    written: &'a mut Vec<String>,
}

impl WriteCalls<'_> {
    // Whether the call is a frame's own method (noting it when it writes in place), or a
    // library or builtin function that leaves its arguments alone.
    fn leaves_arguments_alone(&mut self, call: &ast::ExprCall) -> bool {
        match &*call.func {
            Expr::Attribute(attr) => match &*attr.value {
                Expr::Name(receiver) if self.linter.is_frame_name(receiver.id.as_str()) => {
                    if keyword(call, "inplace").is_some()
                        || MUTATING_METHODS.contains(&attr.attr.as_str())
                    {
                        self.written.push(receiver.id.to_string());
                    }
                    true
                }
                Expr::Name(module) => {
                    matches!(module.id.as_str(), "pd" | "pl" | "pandas" | "polars")
                }
                _ => false,
            },
            Expr::Name(function) => {
                READING_BUILTINS.contains(&function.id.as_str())
                    || self
                        .linter
                        .non_writing_functions
                        .contains(function.id.as_str())
            }
            _ => false,
        }
    }

    // A frame handed to a function that may change it. A polars frame changes only through its
    // own in-place methods, so only a function of this file seen calling one counts for it.
    fn note_handed_on(&mut self, arg: &Expr, callee: &Expr) {
        let Expr::Name(name) = arg else {
            return;
        };
        if !self.linter.is_frame_name(name.id.as_str()) {
            return;
        }
        let writes = !self.linter.is_polars_receiver(arg)
            || matches!(callee, Expr::Name(f) if self.linter.writing_functions.contains(f.id.as_str()));
        if writes {
            self.written.push(name.id.to_string());
        }
    }
}

impl WriteCalls<'_> {
    fn visit_call_arguments(&mut self, call: &ast::ExprCall) {
        let safe = self.leaves_arguments_alone(call);
        ruff_python_ast::visitor::Visitor::visit_expr(self, &call.func);
        for arg in call
            .arguments
            .args
            .iter()
            .chain(call.arguments.keywords.iter().map(|k| &k.value))
        {
            if !safe {
                self.note_handed_on(arg, &call.func);
            }
            match container_elements(arg) {
                Some(elements) if safe => elements
                    .into_iter()
                    .for_each(|e| ruff_python_ast::visitor::Visitor::visit_expr(self, e)),
                _ => ruff_python_ast::visitor::Visitor::visit_expr(self, arg),
            }
        }
    }

    fn note_escaping(&mut self, element: &Expr) {
        if let Expr::Name(name) = element {
            if self.linter.is_frame_name(name.id.as_str()) {
                self.written.push(name.id.to_string());
            }
        }
    }
}

fn container_elements(expr: &Expr) -> Option<Vec<&Expr>> {
    Some(match expr {
        Expr::List(l) => l.elts.iter().collect(),
        Expr::Tuple(t) => t.elts.iter().collect(),
        Expr::Set(s) => s.elts.iter().collect(),
        Expr::Dict(d) => d
            .items
            .iter()
            .flat_map(|i| i.key.iter().chain(std::iter::once(&i.value)))
            .collect(),
        _ => return None,
    })
}

impl<'a> ruff_python_ast::visitor::Visitor<'a> for WriteCalls<'_> {
    // A frame put in a container (bound, iterated or handed on) or unpacked into a call can be
    // written through it later; a list handed straight to a library call (`pl.concat([a, b])`)
    // is not kept.
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Call(call) = expr {
            self.visit_call_arguments(call);
            return;
        }
        if let Some(elements) = container_elements(expr) {
            for element in elements {
                self.note_escaping(element);
            }
        }
        if let Expr::Starred(starred) = expr {
            self.note_escaping(&starred.value);
        }
        walk_expr(self, expr);
    }
}

// Module-level functions whose body certainly leaves every parameter unchanged: none is
// assigned into, deleted from, changed by an in-place method, or handed on to another call.
// The module-level functions of `body`, split into those that certainly leave every parameter
// unchanged and those that may not.
pub(super) fn functions_by_writes(
    body: &[Stmt],
) -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
) {
    let mut non_writing = std::collections::HashSet::new();
    let mut writing = std::collections::HashSet::new();
    for stmt in body {
        if let Stmt::FunctionDef(def) = stmt {
            if writes_a_parameter(def) {
                writing.insert(def.name.to_string());
            } else {
                non_writing.insert(def.name.to_string());
            }
        }
    }
    (non_writing, writing)
}

fn writes_a_parameter(def: &ast::StmtFunctionDef) -> bool {
    let parameters: std::collections::HashSet<String> = def
        .parameters
        .iter()
        .map(|p| p.name().to_string())
        .collect();
    let mut scan = ParameterWrites {
        parameters: &parameters,
        writes: false,
    };
    for stmt in &def.body {
        ruff_python_ast::visitor::Visitor::visit_stmt(&mut scan, stmt);
    }
    scan.writes
}

struct ParameterWrites<'a> {
    parameters: &'a std::collections::HashSet<String>,
    writes: bool,
}

impl ParameterWrites<'_> {
    fn is_bare_parameter(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Name(n) if self.parameters.contains(n.id.as_str()))
    }

    fn is_parameter(&self, expr: &Expr) -> bool {
        root_name(expr).is_some_and(|name| self.parameters.contains(&name))
    }
}

impl<'a> ruff_python_ast::visitor::Visitor<'a> for ParameterWrites<'_> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        let targets: Vec<&Expr> = match stmt {
            Stmt::Assign(s) => s.targets.iter().collect(),
            Stmt::AugAssign(s) => vec![&*s.target],
            Stmt::AnnAssign(s) => vec![&*s.target],
            Stmt::Delete(s) => s.targets.iter().collect(),
            // A nested function or class may change a parameter it closes over.
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => {
                self.writes = true;
                return;
            }
            _ => Vec::new(),
        };
        if targets
            .iter()
            .any(|t| matches!(t, Expr::Subscript(_) | Expr::Attribute(_)) && self.is_parameter(t))
        {
            self.writes = true;
        }
        ruff_python_ast::visitor::walk_stmt(self, stmt);
    }

    // A parameter may be read through (`df["a"]`, `df.shape`, `df.method()`), compared or handed to
    // a reading builtin; used any other way it escapes, and may be written through the new name.
    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Lambda(_) => self.writes = true,
            Expr::Name(name)
                if name.ctx.is_load() && self.parameters.contains(name.id.as_str()) =>
            {
                self.writes = true;
            }
            Expr::Attribute(attr) if self.is_bare_parameter(&attr.value) => {}
            Expr::Subscript(sub) if self.is_bare_parameter(&sub.value) => {
                self.visit_expr(&sub.slice)
            }
            Expr::Compare(compare) => {
                for operand in compare.operands.iter() {
                    if !self.is_bare_parameter(operand) {
                        self.visit_expr(operand);
                    }
                }
            }
            Expr::Call(call) => {
                match &*call.func {
                    Expr::Attribute(attr) if self.is_bare_parameter(&attr.value) => {
                        if keyword(call, "inplace").is_some()
                            || MUTATING_METHODS.contains(&attr.attr.as_str())
                        {
                            self.writes = true;
                        }
                    }
                    other => self.visit_expr(other),
                }
                let reading = matches!(&*call.func, Expr::Name(f) if READING_BUILTINS.contains(&f.id.as_str()));
                for arg in call
                    .arguments
                    .args
                    .iter()
                    .chain(call.arguments.keywords.iter().map(|k| &k.value))
                {
                    if !(reading && self.is_bare_parameter(arg)) {
                        self.visit_expr(arg);
                    }
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}
