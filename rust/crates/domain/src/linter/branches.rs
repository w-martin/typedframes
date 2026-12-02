use super::bindings::Binding;
use super::branch_merge::Stops;
use super::*;

// The state a branch starts from: its point in the bindings journal, the small per-name maps
// that are copied whole, and the binding clock (see `Linter::first_bound`).
pub(super) struct Fork {
    pub(super) mark: usize,
    pub(super) untracked_dtypes: HashMap<String, ast_extract::DtypeTable>,
    pub(super) alias_groups: HashMap<String, usize>,
    pub(super) clock: usize,
    unreachable: bool,
}

// Where one path through a branch left the frames: the names it changed, and what they hold.
#[derive(Clone)]
pub(super) struct PathEnd {
    pub(super) changed: HashMap<String, Option<Binding>>,
    pub(super) untracked_dtypes: HashMap<String, ast_extract::DtypeTable>,
    pub(super) alias_groups: HashMap<String, usize>,
    pub(super) clock: usize,
}

// The paths that leave a loop by `break`, or end an iteration by `continue`.
pub(super) struct LoopExits {
    mark: usize,
    pub(super) breaks: Vec<PathEnd>,
    pub(super) continues: Vec<PathEnd>,
}

impl LoopExits {
    pub(super) fn new(fork: &Fork) -> Self {
        Self {
            mark: fork.mark,
            breaks: Vec::new(),
            continues: Vec::new(),
        }
    }
}

impl Fork {
    pub(super) fn mark(&self) -> usize {
        self.mark
    }
}

impl Linter {
    pub(super) fn fork(&mut self) -> Fork {
        Fork {
            mark: self.variables.mark(),
            untracked_dtypes: self.untracked_dtypes.clone(),
            alias_groups: self.alias_groups.clone(),
            clock: self.tick(),
            unreachable: self.unreachable,
        }
    }

    fn tick(&mut self) -> usize {
        self.binding_clock += 1;
        self.binding_clock - 1
    }

    // The current path's end, or `None` when it cannot reach here (it returned or raised).
    pub(super) fn capture(&mut self, fork: &Fork) -> Option<PathEnd> {
        (!self.unreachable).then(|| self.capture_since(fork.mark))
    }

    fn capture_since(&mut self, mark: usize) -> PathEnd {
        PathEnd {
            changed: self.variables.changes_since(mark),
            untracked_dtypes: self.untracked_dtypes.clone(),
            alias_groups: self.alias_groups.clone(),
            clock: self.tick(),
        }
    }

    pub(super) fn passthrough(fork: &Fork) -> PathEnd {
        PathEnd {
            changed: HashMap::new(),
            untracked_dtypes: fork.untracked_dtypes.clone(),
            alias_groups: fork.alias_groups.clone(),
            clock: fork.clock,
        }
    }

    pub(super) fn rewind(&mut self, fork: &Fork) {
        self.variables.undo_to(fork.mark);
        self.untracked_dtypes = fork.untracked_dtypes.clone();
        self.alias_groups = fork.alias_groups.clone();
        self.unreachable = fork.unreachable;
    }

    pub(super) fn finish(&mut self, fork: Fork, ends: Vec<PathEnd>, line: usize) {
        self.merge_into(&fork, ends, line);
        self.variables.release();
    }

    // `break`/`continue`/`return`/`raise`/an exit call ends the path: nothing after it in its
    // block runs, and a `break` or `continue` takes its state to the loop.
    pub(super) fn end_path(&mut self, stmt: &Stmt) {
        let exits = self.loop_exits.last().map(|exits| exits.mark);
        let leaves = matches!(
            stmt,
            Stmt::Return(_) | Stmt::Raise(_) | Stmt::Break(_) | Stmt::Continue(_)
        ) || matches!(stmt, Stmt::Expr(expr) if is_exit_call(&expr.value));
        if leaves && !self.unreachable {
            if let Some(mark) = self.finally_bodies.last().map(|frame| frame.mark) {
                let end = self.capture_since(mark);
                if let Some(frame) = self.finally_bodies.last_mut() {
                    frame.exits.push(end);
                }
            }
        }
        if matches!(stmt, Stmt::Break(_) | Stmt::Continue(_)) {
            self.run_pending_finally();
        }
        match (stmt, exits) {
            (Stmt::Break(_), Some(mark)) => {
                let end = self.capture_since(mark);
                if let Some(exits) = self.loop_exits.last_mut() {
                    exits.breaks.push(end);
                }
            }
            (Stmt::Continue(_), Some(mark)) => {
                let end = self.capture_since(mark);
                if let Some(exits) = self.loop_exits.last_mut() {
                    exits.continues.push(end);
                }
            }
            (Stmt::Return(_) | Stmt::Raise(_) | Stmt::Break(_) | Stmt::Continue(_), _) => {}
            (Stmt::Expr(expr), _) if is_exit_call(&expr.value) => {}
            _ => return,
        }
        self.unreachable = true;
    }

    // A `break` or `continue` leaves through every `finally` of the loop's `try` statements it
    // is inside: their effect is part of where it goes. Their reads are checked where they are.
    fn run_pending_finally(&mut self) {
        let depth = self.loop_exits.len();
        let pending = std::mem::take(&mut self.finally_bodies);
        for frame in pending.iter().rev().filter(|frame| frame.depth == depth) {
            let mark = self.report_mark(true);
            let mut checked_where_written = Vec::new();
            self.visit_body(&frame.body, &mut checked_where_written);
            self.restore_report(mark);
        }
        self.finally_bodies = pending;
    }

    // Every clause of an `if` runs from the state before it, not after the clause above it.
    // Inside an unrolled loop, a test the loop's values decide takes its branch alone.
    pub(super) fn visit_if(&mut self, errors: &mut Vec<LintError>, if_stmt: &ast::StmtIf) {
        let mut clauses: Vec<(Option<&Expr>, &[Stmt])> =
            vec![(Some(&*if_stmt.test), &if_stmt.body)];
        clauses.extend(
            if_stmt
                .elif_else_clauses
                .iter()
                .map(|c| (c.test.as_ref(), c.body.as_slice())),
        );
        let mut start = 0;
        while let Some((test, body)) = clauses.get(start).copied() {
            let known = match test {
                None => Some(true),
                Some(test) => {
                    let known = self.known_test(test);
                    if known.is_some() {
                        self.visit_expr(test, errors);
                    }
                    known
                }
            };
            match known {
                Some(true) => return self.visit_body(body, errors),
                Some(false) => start += 1,
                None => break,
            }
        }
        let Some(((Some(first_test), first_body), rest)) =
            clauses[start..].split_first().map(|(f, r)| (*f, r))
        else {
            return;
        };
        self.visit_expr(first_test, errors);
        let fork = self.fork();
        let mut ends = Vec::new();
        self.visit_body(first_body, errors);
        ends.extend(self.capture(&fork));
        let mut has_else = false;
        for (test, body) in rest {
            self.rewind(&fork);
            match test {
                Some(test) => self.visit_expr(test, errors),
                None => has_else = true,
            }
            self.visit_body(body, errors);
            ends.extend(self.capture(&fork));
        }
        if !has_else {
            ends.push(Self::passthrough(&fork));
        }
        let (line, _) = self.source_location(if_stmt.range().start());
        self.finish(fork, ends, line);
    }

    // Each `case` runs from the state before the `match`, which also goes on past it unless a
    // case always matches. A name a pattern captures holds the subject, an unknown value.
    pub(super) fn visit_match(&mut self, errors: &mut Vec<LintError>, match_stmt: &ast::StmtMatch) {
        self.visit_expr(&match_stmt.subject, errors);
        let fork = self.fork();
        let mut ends = Vec::new();
        let mut exhaustive = false;
        for case in &match_stmt.cases {
            self.rewind(&fork);
            let mut captures = PatternCaptures(Vec::new());
            captures.visit_pattern(&case.pattern);
            for name in captures.0 {
                self.note_bound(name);
                self.variables.remove(name);
                self.untracked_dtypes.remove(name);
            }
            if let Some(guard) = &case.guard {
                self.visit_expr(guard, errors);
            }
            self.visit_body(&case.body, errors);
            ends.extend(self.capture(&fork));
            exhaustive |= case.guard.is_none() && case.pattern.is_irrefutable();
        }
        if !exhaustive {
            ends.push(Self::passthrough(&fork));
        }
        let (line, _) = self.source_location(match_stmt.range().start());
        self.finish(fork, ends, line);
    }

    // A `for` body may run no times, unless the loop is over a literal that is not empty.
    pub(super) fn visit_for(&mut self, errors: &mut Vec<LintError>, for_stmt: &ast::StmtFor) {
        self.visit_expr(&for_stmt.iter, errors);
        let must_run = self.iterates_at_least_once(&for_stmt.iter);
        let entered = self.enter_loop(for_stmt);
        let (line, _) = self.source_location(for_stmt.range().start());
        let shape = LoopShape {
            must_run,
            endless: false,
            line,
            reads: self.literal_loop(&for_stmt.target, &for_stmt.iter, &for_stmt.body),
        };
        if entered && self.unrollable(for_stmt) {
            let passes = self.value_passes();
            self.visit_unrolled_loop(&for_stmt.body, &for_stmt.orelse, &shape, passes, errors);
            return;
        }
        if let Some(passes) = self.frame_passes(for_stmt) {
            if entered {
                self.loop_bindings.pop();
            }
            let shape = LoopShape {
                must_run: true,
                ..shape
            };
            self.visit_unrolled_loop(&for_stmt.body, &for_stmt.orelse, &shape, passes, errors);
            return;
        }
        let row = self.row_loop(for_stmt);
        let outer_row = row.map(|(name, frame)| {
            let outer = self.row_frames.insert(name.clone(), frame);
            (name, outer)
        });
        self.visit_loop(&for_stmt.body, &for_stmt.orelse, &shape, errors, entered);
        self.open_loop_frames(for_stmt, shape.line);
        if let Some((name, outer)) = outer_row {
            match outer {
                Some(frame) => self.row_frames.insert(name, frame),
                None => self.row_frames.remove(&name),
            };
        }
    }

    pub(super) fn visit_while(&mut self, errors: &mut Vec<LintError>, while_stmt: &ast::StmtWhile) {
        self.visit_expr(&while_stmt.test, errors);
        let endless = matches!(&*while_stmt.test, Expr::BooleanLiteral(b) if b.value)
            || matches!(&*while_stmt.test, Expr::NumberLiteral(n) if matches!(&n.value, ast::Number::Int(i) if i.as_u64() != Some(0)));
        let (line, _) = self.source_location(while_stmt.range().start());
        let shape = LoopShape {
            must_run: endless,
            endless,
            line,
            reads: None,
        };
        self.visit_loop(&while_stmt.body, &while_stmt.orelse, &shape, errors, false);
        self.refine_after_while(while_stmt);
    }

    // An exception may stop the `try` body after any of its statements: each handler starts
    // from what any of those points left. After the statement, a frame holds what the
    // completed body (and `else`) or any handler left; `finally` runs from there.
    pub(super) fn visit_try(&mut self, errors: &mut Vec<LintError>, try_stmt: &ast::StmtTry) {
        let (line, _) = self.source_location(try_stmt.range().start());
        let fork = self.fork();
        let catches = !try_stmt.handlers.is_empty();
        let finally = !try_stmt.finalbody.is_empty();
        if finally {
            self.finally_bodies.push(FinallyFrame {
                depth: self.loop_exits.len(),
                body: try_stmt.finalbody.to_vec(),
                mark: fork.mark,
                exits: Vec::new(),
            });
        }
        let mut stops = Stops {
            held: HashMap::new(),
            untracked_dtypes: fork.untracked_dtypes.clone(),
            alias_groups: fork.alias_groups.clone(),
            position: self.variables.position(),
        };
        self.block_depth += 1;
        for stmt in &try_stmt.body {
            self.visit_stmt(stmt, errors);
            if catches {
                self.note_stop(&mut stops);
            }
        }
        self.merge_shadowed_frames();
        self.block_depth -= 1;
        self.visit_body(&try_stmt.orelse, errors);
        let mut ends: Vec<PathEnd> = self.capture(&fork).into_iter().collect();
        if catches {
            self.merge_stops(&fork, stops, line);
            let raised = self.fork();
            for handler in &try_stmt.handlers {
                let ast::ExceptHandler::ExceptHandler(h) = handler;
                self.rewind(&raised);
                if let Some(name) = &h.name {
                    self.note_bound(name.as_str());
                }
                self.visit_body(&h.body, errors);
                ends.extend(self.capture(&fork));
            }
            self.rewind(&raised);
            self.variables.release();
        }
        let exits = match self.finally_bodies.pop() {
            Some(frame) if finally => frame.exits,
            _ => Vec::new(),
        };
        self.finish_try(fork, ends, exits, &try_stmt.finalbody, line, errors);
    }

    // `finally` runs on every way out: its reads are checked from where any of them left the
    // frames, and the code after the `try` goes on from where the ways that reach it left them.
    fn finish_try(
        &mut self,
        fork: Fork,
        ends: Vec<PathEnd>,
        exits: Vec<PathEnd>,
        finalbody: &[Stmt],
        line: usize,
        errors: &mut Vec<LintError>,
    ) {
        if exits.is_empty() {
            self.finish(fork, ends, line);
            let left = std::mem::replace(&mut self.unreachable, false);
            self.visit_body(finalbody, errors);
            self.unreachable |= left;
            return;
        }
        let mut every_way = ends.clone();
        every_way.extend(exits);
        self.merge_into(&fork, every_way, line);
        self.visit_body(finalbody, errors);
        if ends.is_empty() {
            self.variables.release();
            self.unreachable = true;
            return;
        }
        self.merge_into(&fork, ends, line);
        let mark = self.report_mark(true);
        let mut checked_above = Vec::new();
        self.visit_body(finalbody, &mut checked_above);
        self.restore_report(mark);
        self.variables.release();
    }

    // `for c in ["a", "b"]`: an iterable the evaluator knows, with at least one item.
    fn iterates_at_least_once(&self, iter: &Expr) -> bool {
        let resolver = static_eval::LoopNames {
            bound: &HashMap::new(),
        };
        static_eval::Evaluator::new(&resolver)
            .eval_iterable(iter)
            .and_then(|v| static_eval::Evaluator::iterate(&v))
            .is_some_and(|items| !items.is_empty())
    }
}

// A `try` statement's `finally`, while its body and handlers are visited: the loop depth it is
// at, the journal mark of its start, and where each `return`/`raise`/`break` inside left.
pub(super) struct FinallyFrame {
    depth: usize,
    body: Vec<Stmt>,
    mark: usize,
    exits: Vec<PathEnd>,
}

pub(super) struct LoopShape {
    pub(super) must_run: bool,
    pub(super) endless: bool,
    pub(super) line: usize,
    pub(super) reads: Option<super::loop_reads::LiteralLoop>,
}

// `sys.exit(..)`, `exit()`, `quit()`, `os._exit(..)`.
fn is_exit_call(expr: &Expr) -> bool {
    let Expr::Call(call) = expr else {
        return false;
    };
    match &*call.func {
        Expr::Name(name) => matches!(name.id.as_str(), "exit" | "quit"),
        Expr::Attribute(attr) => {
            matches!(
                (&*attr.value, attr.attr.as_str()),
                (Expr::Name(m), "exit") if m.id.as_str() == "sys"
            ) || matches!(
                (&*attr.value, attr.attr.as_str()),
                (Expr::Name(m), "_exit") if m.id.as_str() == "os"
            )
        }
        _ => false,
    }
}

struct PatternCaptures<'a>(Vec<&'a str>);

impl<'a> Visitor<'a> for PatternCaptures<'a> {
    fn visit_pattern(&mut self, pattern: &'a ast::Pattern) {
        match pattern {
            ast::Pattern::MatchAs(p) => self.0.extend(p.name.as_ref().map(|n| n.as_str())),
            ast::Pattern::MatchStar(p) => self.0.extend(p.name.as_ref().map(|n| n.as_str())),
            ast::Pattern::MatchMapping(p) => self.0.extend(p.rest.as_ref().map(|n| n.as_str())),
            _ => {}
        }
        ast_visitor::walk_pattern(self, pattern);
    }
}
