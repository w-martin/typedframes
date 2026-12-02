use super::branches::{Fork, LoopExits, LoopShape, PathEnd};
use super::loop_reads::LiteralLoop;
use super::*;
use std::collections::HashSet;

// Loops nested deeper than this are visited once: each level doubles the visits of its body.
const MAX_REPEATED_LOOPS: usize = 3;
// Literal loops unrolled: at most this many values, at most this many deep.
pub(super) const MAX_UNROLLED_VALUES: usize = 8;
pub(super) const MAX_UNROLLED_DEPTH: usize = 2;

// One visit of a loop body: what it reported, and how its paths ended.
// One pass of an unrolled loop: the value its variables take, and the frame each stands for.
pub(super) struct UnrolledPass {
    pub(super) binding: Option<LoopBinding>,
    pub(super) frames: HashMap<String, String>,
}

struct LoopPass {
    errors: Vec<LintError>,
    end: Option<PathEnd>,
    breaks: Vec<PathEnd>,
    continues: Vec<PathEnd>,
}

// The counts and once-only records a visit adds to, so a repeated visit can be taken back.
pub(super) struct ReportMark {
    totals: (usize, usize, usize),
    untyped_sites: usize,
    typed_sites: usize,
    leg_events: usize,
    unknown_frame_reads: usize,
    reported_unverifiable: Option<HashSet<String>>,
    contract_calls_checked: Option<HashSet<(String, u32)>>,
    open_reads: HashMap<(String, String), FirstRead>,
}

impl Linter {
    // A body that rebinds a frame is visited again from what the first iteration or the state
    // before the loop left, as a later iteration starts: a column is reported missing only
    // where both visits find it so. The loop ends normally (into its `else`) after any
    // iteration, or before the first when it may run no times; an endless one only by `break`,
    // which skips the `else`.
    pub(super) fn visit_loop(
        &mut self,
        body: &[Stmt],
        orelse: &[Stmt],
        shape: &LoopShape,
        errors: &mut Vec<LintError>,
        entered: bool,
    ) {
        let fork = self.fork();
        let first = self.loop_pass(&fork, body, shape.reads.as_ref());
        let repeat =
            self.variables.position() > fork.mark() && self.loop_exits.len() < MAX_REPEATED_LOOPS;
        let mut passes = vec![first];
        if repeat {
            let mut starts = vec![Self::passthrough(&fork)];
            starts.extend(passes[0].end.clone());
            starts.extend(passes[0].continues.iter().cloned());
            self.merge_into(&fork, starts, shape.line);
            let mark = self.report_mark(true);
            let mut second = self.loop_pass(&fork, body, shape.reads.as_ref());
            self.restore_report(mark);
            let seen = std::mem::take(&mut second.errors);
            let both = |e: &LintError| {
                seen.iter()
                    .any(|s| s.line == e.line && s.col == e.col && s.code == e.code)
            };
            let first = &mut passes[0];
            first.errors.retain(both);
            passes.push(second);
        }
        if entered {
            self.loop_bindings.pop();
        }
        let mut normal = Vec::new();
        let mut breaks = Vec::new();
        for pass in passes {
            errors.extend(pass.errors);
            if !shape.endless {
                normal.extend(pass.end);
                normal.extend(pass.continues);
            }
            breaks.extend(pass.breaks);
        }
        if !shape.must_run {
            normal.push(Self::passthrough(&fork));
        }
        self.merge_into(&fork, normal, shape.line);
        self.visit_body(orelse, errors);
        breaks.extend(self.capture(&fork));
        self.finish(fork, breaks, shape.line);
    }

    fn loop_pass(&mut self, fork: &Fork, body: &[Stmt], reads: Option<&LiteralLoop>) -> LoopPass {
        self.loop_exits.push(LoopExits::new(fork));
        let mut errors = Vec::new();
        self.block_depth += 1;
        for stmt in body {
            if self.unreachable {
                break;
            }
            if let Some(reads) = reads {
                self.check_loop_statement_reads(stmt, reads, &mut errors);
            }
            self.visit_stmt(stmt, &mut errors);
        }
        self.merge_shadowed_frames();
        self.block_depth -= 1;
        let exits = self
            .loop_exits
            .pop()
            .unwrap_or_else(|| LoopExits::new(fork));
        LoopPass {
            errors,
            end: self.capture(fork),
            breaks: exits.breaks,
            continues: exits.continues,
        }
    }

    // `for c in ["a", "b"]` over a few values, with a body that never rebinds `c`: the body is
    // visited once per value, in order, each pass from where the last one left the frames, and
    // an `if` the value decides takes its branch alone. Each pass's errors are reported once.
    pub(super) fn unrollable(&self, for_stmt: &ast::StmtFor) -> bool {
        let Some(binding) = self.loop_bindings.last() else {
            return false;
        };
        binding.rows.len() <= MAX_UNROLLED_VALUES
            && self.unrolled_loops < MAX_UNROLLED_DEPTH
            && !super::loop_reads::rebinds_any(&for_stmt.body, &binding.names)
    }

    // The passes of a literal loop over values: one per value, each with that value alone.
    pub(super) fn value_passes(&mut self) -> Vec<UnrolledPass> {
        let Some(binding) = self.loop_bindings.pop() else {
            return Vec::new();
        };
        binding
            .rows
            .iter()
            .map(|row| UnrolledPass {
                binding: Some(LoopBinding {
                    names: binding.names.clone(),
                    rows: vec![row.clone()],
                }),
                frames: HashMap::new(),
            })
            .collect()
    }

    pub(super) fn visit_unrolled_loop(
        &mut self,
        body: &[Stmt],
        orelse: &[Stmt],
        shape: &LoopShape,
        passes: Vec<UnrolledPass>,
        errors: &mut Vec<LintError>,
    ) {
        let fork = self.fork();
        let mut breaks = Vec::new();
        for (index, unrolled) in passes.into_iter().enumerate() {
            if self.unreachable {
                break;
            }
            let bound = unrolled.binding.is_some();
            self.loop_bindings.extend(unrolled.binding);
            self.unrolled_frames.push(unrolled.frames);
            self.unrolled_loops += 1;
            let mark = (index > 0).then(|| self.report_mark(false));
            // Each pass reads its loop variable as its value: the reads are checked as written.
            let pass = self.loop_pass(&fork, body, None);
            if let Some(mark) = mark {
                self.restore_report(mark);
            }
            self.unrolled_loops -= 1;
            self.unrolled_frames.pop();
            if bound {
                self.loop_bindings.pop();
            }
            for error in pass.errors {
                let seen = errors
                    .iter()
                    .any(|e| e.line == error.line && e.col == error.col && e.code == error.code);
                if !seen {
                    errors.push(error);
                }
            }
            breaks.extend(pass.breaks);
            let mut next: Vec<PathEnd> = pass.end.into_iter().collect();
            next.extend(pass.continues);
            self.merge_into(&fork, next, shape.line);
        }
        self.visit_body(orelse, errors);
        breaks.extend(self.capture(&fork));
        self.finish(fork, breaks, shape.line);
    }

    // `fresh`: the pass runs without the once-only records, and what it adds to them is dropped.
    // Otherwise it sees and keeps them.
    pub(super) fn report_mark(&mut self, fresh: bool) -> ReportMark {
        ReportMark {
            totals: (
                self.dataframes_total,
                self.dataframes_typed,
                self.dataframes_unresolved,
            ),
            untyped_sites: self.untyped_sites.len(),
            typed_sites: self.typed_sites.len(),
            leg_events: self.leg_events.len(),
            unknown_frame_reads: self.unknown_frame_reads.borrow().len(),
            // Moved out, not copied. Errors a fresh pass gives anew are ones held back before,
            // which its caller keeps only where the first pass reported them too.
            reported_unverifiable: fresh.then(|| self.reported_unverifiable.take()),
            contract_calls_checked: fresh.then(|| self.contract_calls_checked.take()),
            open_reads: self.open_reads.borrow().clone(),
        }
    }

    pub(super) fn restore_report(&mut self, mark: ReportMark) {
        (
            self.dataframes_total,
            self.dataframes_typed,
            self.dataframes_unresolved,
        ) = mark.totals;
        self.untyped_sites.truncate(mark.untyped_sites);
        self.typed_sites.truncate(mark.typed_sites);
        self.leg_events.truncate(mark.leg_events);
        self.unknown_frame_reads
            .borrow_mut()
            .truncate(mark.unknown_frame_reads);
        if let Some(reported) = mark.reported_unverifiable {
            self.reported_unverifiable.replace(reported);
        }
        if let Some(checked) = mark.contract_calls_checked {
            self.contract_calls_checked.replace(checked);
        }
        self.open_reads.replace(mark.open_reads);
    }
}
