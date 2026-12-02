use super::*;

impl Linter {
    // The names `stmt` binds in the current scope, noted at the clock before the statement runs.
    pub(super) fn note_stmt_bindings(&mut self, stmt: &Stmt) {
        let mut names: Vec<&str> = Vec::new();
        match stmt {
            Stmt::Assign(assign) => {
                for target in &assign.targets {
                    target_names(target, &mut names);
                }
            }
            Stmt::AnnAssign(ann) if ann.value.is_some() => target_names(&ann.target, &mut names),
            Stmt::AugAssign(aug) => target_names(&aug.target, &mut names),
            Stmt::For(for_stmt) => target_names(&for_stmt.target, &mut names),
            Stmt::With(with_stmt) => {
                for item in &with_stmt.items {
                    if let Some(vars) = &item.optional_vars {
                        target_names(vars, &mut names);
                    }
                }
            }
            Stmt::Import(import) => names.extend(import.names.iter().map(|alias| {
                alias.asname.as_ref().map_or_else(
                    || alias.name.as_str().split('.').next().unwrap_or_default(),
                    |asname| asname.as_str(),
                )
            })),
            Stmt::ImportFrom(import) => names.extend(
                import
                    .names
                    .iter()
                    .map(|alias| alias.asname.as_ref().unwrap_or(&alias.name).as_str()),
            ),
            Stmt::FunctionDef(def) => names.push(def.name.as_str()),
            Stmt::ClassDef(class) => names.push(class.name.as_str()),
            Stmt::Global(global) => names.extend(global.names.iter().map(|n| n.as_str())),
            Stmt::Nonlocal(nonlocal) => names.extend(nonlocal.names.iter().map(|n| n.as_str())),
            _ => {}
        }
        if self.has_walrus {
            let mut walrus = WalrusTargets(Vec::new());
            walrus.visit_stmt(stmt);
            names.extend(walrus.0);
        }
        for name in names {
            self.note_bound(name);
        }
    }

    // `if (d := df.drop("b")) ...`: each assignment expression of the statement binds its name
    // before the statement's body runs, as `d = df.drop("b")` would. Its reads are checked
    // where the statement visits it.
    pub(super) fn bind_walrus_targets(&mut self, stmt: &Stmt) {
        if !self.has_walrus {
            return;
        }
        let mut found = NamedExprs(Vec::new());
        for expr in own_expressions(stmt) {
            found.visit_expr(expr);
        }
        for named in found.0 {
            let assign = Stmt::Assign(ast::StmtAssign {
                node_index: ast::AtomicNodeIndex::default(),
                range: named.range,
                targets: vec![(*named.target).clone()],
                value: named.value.clone(),
            });
            let mut checked_elsewhere = Vec::new();
            self.visit_stmt(&assign, &mut checked_elsewhere);
        }
    }

    pub(super) fn note_bound(&mut self, name: &str) {
        if !self.first_bound.contains_key(name) {
            self.first_bound
                .insert(name.to_string(), self.binding_clock);
        }
    }

    // Whether `name` had been bound in this scope by the time of `clock`.
    pub(super) fn bound_by(&self, name: &str, clock: usize) -> bool {
        self.first_bound.get(name).is_some_and(|at| *at <= clock)
    }

    // A function body is its own scope: only its parameters (and names it declares `global` or
    // `nonlocal`) are bound on entry, and a `return` there ends no path outside it.
    pub(super) fn enter_function_paths(&mut self, parameters: &ast::Parameters) -> FunctionPaths {
        let saved = FunctionPaths {
            first_bound: std::mem::take(&mut self.first_bound),
            unreachable: std::mem::replace(&mut self.unreachable, false),
            loop_exits: std::mem::take(&mut self.loop_exits),
            unrolled_loops: std::mem::take(&mut self.unrolled_loops),
            finally_bodies: std::mem::take(&mut self.finally_bodies),
            row_frames: std::mem::take(&mut self.row_frames),
            frame_lists: std::mem::take(&mut self.frame_lists),
        };
        for parameter in parameters.iter() {
            self.note_bound(parameter.name().as_str());
        }
        saved
    }

    pub(super) fn leave_function_paths(&mut self, saved: FunctionPaths) {
        self.first_bound = saved.first_bound;
        self.unreachable = saved.unreachable;
        self.loop_exits = saved.loop_exits;
        self.unrolled_loops = saved.unrolled_loops;
        self.finally_bodies = saved.finally_bodies;
        self.row_frames = saved.row_frames;
        self.frame_lists = saved.frame_lists;
    }
}

pub(super) struct FunctionPaths {
    first_bound: HashMap<String, usize>,
    unreachable: bool,
    loop_exits: Vec<super::branches::LoopExits>,
    unrolled_loops: usize,
    finally_bodies: Vec<super::branches::FinallyFrame>,
    row_frames: HashMap<String, super::row_loops::RowFrame>,
    frame_lists: HashMap<String, super::frame_loops::FrameList>,
}

fn target_names<'a>(target: &'a Expr, names: &mut Vec<&'a str>) {
    match target {
        Expr::Name(name) => names.push(name.id.as_str()),
        Expr::Tuple(tuple) => tuple.elts.iter().for_each(|e| target_names(e, names)),
        Expr::List(list) => list.elts.iter().for_each(|e| target_names(e, names)),
        Expr::Starred(starred) => target_names(&starred.value, names),
        _ => {}
    }
}

struct NamedExprs<'a>(Vec<&'a ast::ExprNamed>);

impl<'a> Visitor<'a> for NamedExprs<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Named(named) = expr {
            self.0.push(named);
        }
        ast_visitor::walk_expr(self, expr);
    }
}

struct WalrusTargets<'a>(Vec<&'a str>);

impl<'a> Visitor<'a> for WalrusTargets<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Named(named) = expr {
            target_names(&named.target, &mut self.0);
        }
        ast_visitor::walk_expr(self, expr);
    }
}
