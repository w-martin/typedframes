use super::*;

// A loop or comprehension over a literal of strings whose every iteration reaches the reads at
// the top of its body: `for c in ["a", "b"]: df[c]`, `[df[c] for c in ["a", "b"]]`.
pub(super) struct LiteralLoop {
    target: String,
    values: Vec<String>,
}

impl Linter {
    // A simple statement inside an unrolled loop pass, with each loop variable read as its value
    // (`df.drop(col)` as `df.drop("c")`), so every check sees the pass's own column names.
    pub(super) fn loop_substituted(&self, stmt: &Stmt) -> Option<Stmt> {
        if self.unrolled_loops == 0
            || !matches!(
                stmt,
                Stmt::Assign(_)
                    | Stmt::AugAssign(_)
                    | Stmt::AnnAssign(_)
                    | Stmt::Expr(_)
                    | Stmt::Return(_)
                    | Stmt::Delete(_)
            )
        {
            return None;
        }
        let environment = self.unrolled_environment();
        let mut renamed: HashMap<String, String> = HashMap::new();
        for frames in &self.unrolled_frames {
            renamed.extend(frames.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        if environment.is_empty() && renamed.is_empty() {
            return None;
        }
        static_eval::substitute_names(stmt, &environment, &renamed)
    }

    // The value each unrolled loop's variable has in the current pass; a name an inner loop
    // binds to several values is left out.
    pub(super) fn unrolled_environment(&self) -> HashMap<String, static_eval::Value> {
        let mut environment = HashMap::new();
        let mut several = std::collections::HashSet::new();
        for binding in self.loop_bindings.iter().rev() {
            let single = match binding.rows.as_slice() {
                [row] => Some(row),
                _ => None,
            };
            for (index, name) in binding.names.iter().enumerate() {
                if environment.contains_key(name) || several.contains(name) {
                    continue;
                }
                if let Some(value) = single.and_then(|row| row.get(index)) {
                    environment.insert(name.clone(), value.clone());
                    continue;
                }
                several.insert(name.clone());
            }
        }
        environment
    }

    // Only when no `break`/`continue`/`return`/`raise` can skip a read and the body never
    // rebinds the loop variable.
    pub(super) fn literal_loop(
        &self,
        target: &Expr,
        iter: &Expr,
        body: &[Stmt],
    ) -> Option<LiteralLoop> {
        let Expr::Name(target) = target else {
            return None;
        };
        let mut scan = BodyScan {
            target: target.id.as_str(),
            skips: false,
            rebinds: false,
        };
        for stmt in body {
            scan.visit_stmt(stmt);
        }
        if scan.skips {
            return None;
        }
        self.literal_values(target.id.as_str(), iter)
    }

    pub(super) fn literal_comprehension(
        &self,
        generators: &[ast::Comprehension],
    ) -> Option<LiteralLoop> {
        let [generator] = generators else {
            return None;
        };
        let Expr::Name(target) = &generator.target else {
            return None;
        };
        if !generator.ifs.is_empty() {
            return None;
        }
        self.literal_values(target.id.as_str(), &generator.iter)
    }

    fn literal_values(&self, target: &str, iter: &Expr) -> Option<LiteralLoop> {
        let resolver = static_eval::LoopNames {
            bound: &HashMap::new(),
        };
        let items = static_eval::Evaluator::new(&resolver)
            .eval_iterable(iter)
            .and_then(|v| static_eval::Evaluator::iterate(&v))?;
        let values: Option<Vec<String>> = items
            .into_iter()
            .map(|item| match item {
                static_eval::Value::Str(name) => Some(name),
                _ => None,
            })
            .collect();
        let values = values.filter(|v| !v.is_empty())?;
        Some(LiteralLoop {
            target: target.to_string(),
            values,
        })
    }

    // `frame[c]` in an expression every iteration evaluates, for each value `c` takes.
    pub(super) fn check_loop_reads(
        &self,
        exprs: &[&Expr],
        lp: &LiteralLoop,
        errors: &mut Vec<LintError>,
    ) {
        let mut reads = UnguardedReads {
            target: lp.target.as_str(),
            found: Vec::new(),
        };
        for expr in exprs {
            reads.visit_expr(expr);
        }
        for subscript in reads.found {
            self.check_names_against(
                &subscript.value,
                &lp.values,
                subscript.range().start(),
                errors,
            );
        }
    }

    pub(super) fn check_loop_statement_reads(
        &self,
        stmt: &Stmt,
        lp: &LiteralLoop,
        errors: &mut Vec<LintError>,
    ) {
        let exprs: Vec<&Expr> = match stmt {
            Stmt::If(s) => vec![&*s.test],
            Stmt::AugAssign(s) => vec![&*s.target, &*s.value],
            other => own_expressions(other),
        };
        self.check_loop_reads(&exprs, lp, errors);
    }
}

// Whether a loop body rebinds any of `names`.
pub(super) fn rebinds_any(body: &[Stmt], names: &[String]) -> bool {
    names.iter().any(|name| {
        let mut scan = BodyScan {
            target: name.as_str(),
            skips: false,
            rebinds: false,
        };
        body.iter().for_each(|stmt| scan.visit_stmt(stmt));
        scan.rebinds
    })
}

// Whether a loop body can end an iteration early or rebinds the loop variable.
struct BodyScan<'a> {
    target: &'a str,
    skips: bool,
    rebinds: bool,
}

impl BodyScan<'_> {
    fn note_rebinding(&mut self, name: &str) {
        if name == self.target {
            self.skips = true;
            self.rebinds = true;
        }
    }
}

impl<'a> Visitor<'a> for BodyScan<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_) | Stmt::Raise(_) => {
                self.skips = true;
            }
            // A `def`, `class` or import of the name rebinds it as well.
            Stmt::FunctionDef(def) => {
                self.note_rebinding(def.name.as_str());
                return;
            }
            Stmt::ClassDef(class) => {
                self.note_rebinding(class.name.as_str());
                return;
            }
            Stmt::Import(import) => import.names.iter().for_each(|a| {
                let local = a.asname.as_ref().unwrap_or(&a.name);
                self.note_rebinding(local.as_str().split('.').next().unwrap_or_default());
            }),
            Stmt::ImportFrom(import) => import.names.iter().for_each(|a| {
                self.note_rebinding(a.asname.as_ref().unwrap_or(&a.name).as_str());
            }),
            _ => {}
        }
        ast_visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Name(name) if name.id.as_str() == self.target && name.ctx.is_store() => {
                self.skips = true;
                self.rebinds = true;
            }
            // A lambda parameter of the same name hides it inside the lambda.
            Expr::Lambda(lambda) => {
                let shadows = lambda
                    .parameters
                    .as_ref()
                    .is_some_and(|p| p.iter().any(|p| p.name().as_str() == self.target));
                if shadows {
                    self.note_rebinding(self.target);
                }
                return;
            }
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }
}

// `frame[target]` outside a conditional expression, the right of `and`/`or`, a lambda or a
// comprehension: those may not run.
struct UnguardedReads<'a> {
    target: &'a str,
    found: Vec<&'a ast::ExprSubscript>,
}

impl<'a> Visitor<'a> for UnguardedReads<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Subscript(sub)
                if matches!(&*sub.value, Expr::Name(_))
                    && matches!(&*sub.slice, Expr::Name(n) if n.id.as_str() == self.target) =>
            {
                self.found.push(sub);
            }
            Expr::If(ternary) => {
                self.visit_expr(&ternary.test);
                return;
            }
            Expr::BoolOp(boolop) => {
                if let Some(first) = boolop.values.first() {
                    self.visit_expr(first);
                }
                return;
            }
            Expr::Lambda(_)
            | Expr::ListComp(_)
            | Expr::SetComp(_)
            | Expr::DictComp(_)
            | Expr::Generator(_) => return,
            _ => {}
        }
        ast_visitor::walk_expr(self, expr);
    }
}
