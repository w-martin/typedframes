use super::bindings::Binding;
use super::dtype_checks::MUTATING_METHODS;
use super::loop_passes::{UnrolledPass, MAX_UNROLLED_DEPTH, MAX_UNROLLED_VALUES};
use super::*;
use static_eval::Value;

// `combine = [train, test]` / `dfs = {"tr": train, "te": test}`: the frames a name was bound
// to, with their bindings then, and a dict's string keys.
#[derive(Clone)]
pub(super) struct FrameList {
    frames: Vec<(String, Binding)>,
    keys: Option<Vec<String>>,
}

// The frames a loop goes over, with the values of the variable bound alongside each (and
// whether the frame comes first in the target).
type LoopFrames = (Vec<String>, Option<(bool, Vec<Value>)>);

// A loop over a few frames: the frames, the variable that stands for each, and another variable
// the loop binds alongside with its value per frame (`enumerate`'s index, a dict key, `zip`'s
// other side).
struct FrameLoop {
    frames: Vec<String>,
    frame_var: String,
    other: Option<(String, Vec<Value>)>,
}

impl Linter {
    // `for d in [train, test]`, `for name, d in dfs.items()`, `for i, d in enumerate(frames)`,
    // `for d, n in zip(frames, names)`: a loop over a few tracked frames whose body rebinds
    // neither its variables nor those frames. Each pass reads its variable as the frame it stands
    // for, so `d["x"] = ..` adds `x` to that frame.
    pub(super) fn frame_passes(&self, for_stmt: &ast::StmtFor) -> Option<Vec<UnrolledPass>> {
        if self.unrolled_loops >= MAX_UNROLLED_DEPTH {
            return None;
        }
        let frame_loop = self.frame_loop(for_stmt)?;
        let mut rebound = frame_loop.frames.clone();
        rebound.push(frame_loop.frame_var.clone());
        rebound.extend(frame_loop.other.iter().map(|(name, _)| name.clone()));
        if super::loop_reads::rebinds_any(&for_stmt.body, &rebound) {
            return None;
        }
        let passes = frame_loop
            .frames
            .iter()
            .enumerate()
            .map(|(index, frame)| UnrolledPass {
                binding: frame_loop.other.as_ref().map(|(name, values)| LoopBinding {
                    names: vec![name.clone()],
                    rows: vec![vec![values[index].clone()]],
                }),
                frames: HashMap::from([(frame_loop.frame_var.clone(), frame.clone())]),
            })
            .collect();
        Some(passes)
    }

    // A loop over frames that is not unrolled but writes through its variable
    // (`d["x"] = ..`, `d.drop(.., inplace=True)`): any of the frames may have changed.
    pub(super) fn open_loop_frames(&mut self, for_stmt: &ast::StmtFor, line: usize) {
        let Some(frame_loop) = self.frame_loop(for_stmt) else {
            return;
        };
        if !writes_through(&for_stmt.body, &frame_loop.frame_var) {
            return;
        }
        for frame in frame_loop.frames {
            self.record_dynamic_column_write(&frame, line, 0);
        }
    }

    fn frame_loop(&self, for_stmt: &ast::StmtFor) -> Option<FrameLoop> {
        let (frames, other_values) = self.loop_frames(&for_stmt.iter)?;
        if frames.is_empty()
            || frames.len() > MAX_UNROLLED_VALUES
            || !frames
                .iter()
                .all(|f| self.variables.contains_key(f.as_str()))
            || other_values
                .as_ref()
                .is_some_and(|(_, v)| v.len() != frames.len())
        {
            return None;
        }
        let name = |e: &Expr| match e {
            Expr::Name(n) => Some(n.id.to_string()),
            _ => None,
        };
        let (frame_var, other) = match (&*for_stmt.target, other_values) {
            (Expr::Name(target), None) => (target.id.to_string(), None),
            (Expr::Tuple(pair), Some((frames_first, values))) => match pair.elts.as_slice() {
                [a, b] if frames_first => (name(a)?, Some((name(b)?, values))),
                [a, b] => (name(b)?, Some((name(a)?, values))),
                _ => return None,
            },
            _ => return None,
        };
        Some(FrameLoop {
            frames,
            frame_var,
            other,
        })
    }

    // The frames a loop's iterable goes over, with the values of the variable bound alongside
    // (and whether the frame comes first in the target).
    fn loop_frames(&self, iter: &Expr) -> Option<LoopFrames> {
        if let Some(frames) = self.frame_sequence(iter) {
            return Some((frames, None));
        }
        let Expr::Call(call) = iter else {
            return None;
        };
        match &*call.func {
            Expr::Attribute(attr) if call.arguments.is_empty() => {
                let (frames, keys) = self.frame_mapping(&attr.value)?;
                match attr.attr.as_str() {
                    "items" => {
                        let keys = keys.into_iter().map(Value::Str).collect();
                        Some((frames, Some((false, keys))))
                    }
                    "values" => Some((frames, None)),
                    _ => None,
                }
            }
            Expr::Name(function) if function.id.as_str() == "enumerate" => {
                let [sequence] = call.arguments.args.as_slice() else {
                    return None;
                };
                let start = match keyword(call, "start").map(|k| &k.value) {
                    None => 0,
                    Some(Expr::NumberLiteral(n)) => match &n.value {
                        ast::Number::Int(i) => i.as_i64()?,
                        _ => return None,
                    },
                    Some(_) => return None,
                };
                let frames = self.frame_sequence(sequence)?;
                let indices = (0..frames.len())
                    .map(|i| Value::Int(start + i as i64))
                    .collect();
                Some((frames, Some((false, indices))))
            }
            Expr::Name(function) if function.id.as_str() == "zip" => {
                let ([left, right], true) = (
                    call.arguments.args.as_slice(),
                    call.arguments.keywords.is_empty(),
                ) else {
                    return None;
                };
                let literal = |e: &Expr| {
                    let resolver = static_eval::LoopNames {
                        bound: &HashMap::new(),
                    };
                    static_eval::Evaluator::new(&resolver)
                        .eval_iterable(e)
                        .and_then(|v| static_eval::Evaluator::iterate(&v))
                };
                if let Some(frames) = self.frame_sequence(left) {
                    return Some((frames, Some((true, literal(right)?))));
                }
                let frames = self.frame_sequence(right)?;
                Some((frames, Some((false, literal(left)?))))
            }
            _ => None,
        }
    }

    // `[train, test]`, `(train, test)`, or a name bound to such a list.
    fn frame_sequence(&self, expr: &Expr) -> Option<Vec<String>> {
        match expr {
            Expr::List(list) => names(list.elts.iter()),
            Expr::Tuple(tuple) => names(tuple.elts.iter()),
            Expr::Name(name) => {
                let listed = self.frame_lists.get(name.id.as_str())?;
                listed.keys.is_none().then_some(())?;
                self.current_frames(listed)
            }
            _ => None,
        }
    }

    // `{"tr": train, "te": test}`, or a name bound to such a dict: the frames and their keys.
    fn frame_mapping(&self, expr: &Expr) -> Option<(Vec<String>, Vec<String>)> {
        match expr {
            Expr::Dict(dict) => dict_frames(dict),
            Expr::Name(name) => {
                let listed = self.frame_lists.get(name.id.as_str())?;
                Some((self.current_frames(listed)?, listed.keys.clone()?))
            }
            _ => None,
        }
    }

    // The frames a recorded list holds, while each name still holds the frame it did.
    fn current_frames(&self, listed: &FrameList) -> Option<Vec<String>> {
        listed
            .frames
            .iter()
            .map(|(frame, binding)| {
                (self.variables.get(frame) == Some(binding)).then(|| frame.clone())
            })
            .collect()
    }

    pub(super) fn note_frame_list(&mut self, stmt: &Stmt, line: usize) {
        if self.extend_frame_list(stmt) {
            return;
        }
        if !self.frame_lists.is_empty() {
            self.open_indexed_writes(stmt, line);
            self.forget_used_lists(stmt);
        }
        let Stmt::Assign(assign) = stmt else {
            return;
        };
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return;
        };
        let (frames, keys) = match &*assign.value {
            Expr::List(list) => (names(list.elts.iter()), None),
            Expr::Tuple(tuple) => (names(tuple.elts.iter()), None),
            Expr::Dict(dict) => match dict_frames(dict) {
                Some((frames, keys)) => (Some(frames), Some(keys)),
                None => return,
            },
            _ => return,
        };
        let Some(frames) = frames else {
            return;
        };
        let held: Option<Vec<(String, Binding)>> = frames
            .iter()
            .map(|f| {
                self.variables
                    .get(f.as_str())
                    .map(|b| (f.clone(), b.clone()))
            })
            .collect();
        if let Some(frames) = held {
            self.frame_lists
                .insert(target.id.to_string(), FrameList { frames, keys });
        }
    }

    // `data[i]["z"] = ..`: a write into one of a recorded list's frames, which the checker
    // can't tell apart, so each of them may have changed.
    fn open_indexed_writes(&mut self, stmt: &Stmt, line: usize) {
        let targets: Vec<&Expr> = match stmt {
            Stmt::Assign(s) => s.targets.iter().collect(),
            Stmt::AugAssign(s) => vec![&*s.target],
            _ => return,
        };
        for target in targets {
            let Expr::Subscript(column) = target else {
                continue;
            };
            let Expr::Subscript(element) = &*column.value else {
                continue;
            };
            let Expr::Name(list) = &*element.value else {
                continue;
            };
            let Some(listed) = self.frame_lists.get(list.id.as_str()).cloned() else {
                continue;
            };
            for (frame, _) in listed.frames {
                self.record_dynamic_column_write(&frame, line, 0);
            }
        }
    }

    // Any use of a recorded name other than iterating it may change the list or dict: a store
    // into it, `insert`, handing it on, rebinding it.
    fn forget_used_lists(&mut self, stmt: &Stmt) {
        let mut used = UsedNames(Vec::new());
        match stmt {
            Stmt::For(for_stmt) => {
                used.visit_expr(&for_stmt.target);
                if self.loop_frames(&for_stmt.iter).is_none() {
                    used.visit_expr(&for_stmt.iter);
                }
            }
            Stmt::If(if_stmt) => used.visit_expr(&if_stmt.test),
            Stmt::While(while_stmt) => used.visit_expr(&while_stmt.test),
            Stmt::With(with_stmt) => with_stmt
                .items
                .iter()
                .for_each(|item| used.visit_with_item(item)),
            Stmt::Try(_) | Stmt::Match(_) => {}
            other => used.visit_stmt(other),
        }
        let used: Vec<String> = used.0.iter().map(|n| n.to_string()).collect();
        for name in used {
            self.frame_lists.remove(&name);
        }
    }

    // `combine.append(extra)`, `combine.extend([a, b])`, `combine += [a, b]`: the list gains
    // those frames. `false` for any other statement.
    fn extend_frame_list(&mut self, stmt: &Stmt) -> bool {
        let (list, added): (&str, Vec<&Expr>) = match stmt {
            Stmt::Expr(expr) => {
                let Expr::Call(call) = &*expr.value else {
                    return false;
                };
                let Expr::Attribute(attr) = &*call.func else {
                    return false;
                };
                let Expr::Name(list) = &*attr.value else {
                    return false;
                };
                match (attr.attr.as_str(), call.arguments.args.as_slice()) {
                    ("append", [frame]) if call.arguments.keywords.is_empty() => {
                        (list.id.as_str(), vec![frame])
                    }
                    ("extend", [Expr::List(l)]) => (list.id.as_str(), l.elts.iter().collect()),
                    _ => return false,
                }
            }
            Stmt::AugAssign(aug) if aug.op == ast::Operator::Add => {
                match (&*aug.target, &*aug.value) {
                    (Expr::Name(list), Expr::List(l)) => {
                        (list.id.as_str(), l.elts.iter().collect())
                    }
                    _ => return false,
                }
            }
            _ => return false,
        };
        if !self
            .frame_lists
            .get(list)
            .is_some_and(|listed| listed.keys.is_none())
        {
            return false;
        }
        let held: Option<Vec<(String, Binding)>> = added
            .iter()
            .map(|e| match e {
                Expr::Name(n) => self
                    .variables
                    .get(n.id.as_str())
                    .map(|b| (n.id.to_string(), b.clone())),
                _ => None,
            })
            .collect();
        match held {
            Some(held) => {
                if let Some(listed) = self.frame_lists.get_mut(list) {
                    listed.frames.extend(held);
                }
            }
            None => {
                self.frame_lists.remove(list);
            }
        }
        true
    }
}

// Whether a loop body writes through `name`: a store into it, or a call of its own method that
// changes it in place.
fn writes_through(body: &[Stmt], name: &str) -> bool {
    let mut writes = Writes { name, found: false };
    body.iter().for_each(|stmt| writes.visit_stmt(stmt));
    writes.found
}

struct Writes<'a> {
    name: &'a str,
    found: bool,
}

impl Writes<'_> {
    fn is_name(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Name(n) if n.id.as_str() == self.name)
    }

    fn writes(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Subscript(sub) => !sub.ctx.is_load() && self.is_name(&sub.value),
            Expr::Attribute(attr) => !attr.ctx.is_load() && self.is_name(&attr.value),
            Expr::Call(call) => call.func.as_attribute_expr().is_some_and(|attr| {
                self.is_name(&attr.value)
                    && (keyword(call, "inplace").is_some()
                        || MUTATING_METHODS.contains(&attr.attr.as_str()))
            }),
            _ => false,
        }
    }
}

impl<'b> Visitor<'b> for Writes<'_> {
    fn visit_expr(&mut self, expr: &'b Expr) {
        self.found |= self.writes(expr);
        ast_visitor::walk_expr(self, expr);
    }
}

struct UsedNames<'a>(Vec<&'a str>);

impl<'a> Visitor<'a> for UsedNames<'a> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Expr::Name(name) = expr {
            self.0.push(name.id.as_str());
        }
        ast_visitor::walk_expr(self, expr);
    }
}

// The frame names a literal dict holds, with its string keys.
fn dict_frames(dict: &ast::ExprDict) -> Option<(Vec<String>, Vec<String>)> {
    let frames = names(dict.items.iter().map(|item| &item.value))?;
    let keys = dict
        .items
        .iter()
        .map(|item| {
            item.key
                .as_ref()
                .and_then(|k| ast_extract::extract_string_literal(k))
                .map(str::to_string)
        })
        .collect::<Option<Vec<String>>>()?;
    Some((frames, keys))
}

fn names<'a>(elts: impl Iterator<Item = &'a Expr>) -> Option<Vec<String>> {
    elts.map(|e| match e {
        Expr::Name(n) => Some(n.id.to_string()),
        _ => None,
    })
    .collect()
}
