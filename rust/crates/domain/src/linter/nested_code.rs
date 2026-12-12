//! Code a function defines inside itself (`def inner(): df[..] = ..`, a class body, a
//! lambda): it may change the frames it mentions whenever it runs.

use super::escape_reach::Mentions;
use super::*;
use ruff_python_ast::visitor::Visitor;

impl Linter {
    // A nested function runs when called; a class body at once, its methods whenever code
    // reaches an instance; a decorator may call the function at once.
    pub(super) fn note_nested_code(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDef(f) if f.decorator_list.is_empty() => {
                let name = f.name.to_string();
                self.escapes.local.insert(name.clone());
                for frame in self.mentioned_frames(stmt) {
                    self.escapes.stores.push((name.clone(), false, frame));
                }
            }
            Stmt::ClassDef(c) => {
                for item in &c.body {
                    let frames = self.mentioned_frames(item);
                    let method =
                        matches!(item, Stmt::FunctionDef(f) if f.decorator_list.is_empty());
                    if !method {
                        self.forget_now(&frames);
                        continue;
                    }
                    let class = c.name.to_string();
                    self.escapes.stores.extend(
                        frames
                            .into_iter()
                            .map(|frame| (class.clone(), false, frame)),
                    );
                }
            }
            _ => {
                let frames = self.mentioned_frames(stmt);
                self.forget_now(&frames);
            }
        }
    }

    pub(super) fn forget_now(&mut self, frames: &[String]) {
        for frame in frames {
            self.variables.remove(frame);
            self.open_frames.remove(frame);
        }
    }

    // The frames a nested function or lambda mentions, directly or through a name it calls
    // that reaches them.
    fn mentioned_frames(&self, stmt: &Stmt) -> Vec<String> {
        let mut mentions = Mentions::default();
        mentions.visit_stmt(stmt);
        self.reached_frames(mentions.0)
    }

    pub(super) fn mentioned_frames_in(&self, expr: &Expr) -> Vec<String> {
        let mut mentions = Mentions::default();
        mentions.visit_expr(expr);
        self.reached_frames(mentions.0)
    }

    fn reached_frames(&self, names: Vec<String>) -> Vec<String> {
        let mut frames: Vec<String> = names.iter().filter(|n| self.tracked(n)).cloned().collect();
        frames.extend(
            self.escapes
                .stores
                .iter()
                .filter(|(root, _, _)| names.contains(root))
                .map(|(_, _, frame)| frame.clone()),
        );
        frames
    }
}
