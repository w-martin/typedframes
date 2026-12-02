use std::collections::HashMap;
use std::ops::Deref;

pub(crate) type Binding = (String, usize);

// One change: the name, what it held before, and the journal index of its change before.
type Entry = (String, Option<Binding>, Option<usize>);

// The frames each name holds (name -> (schema, defined-at line)). While a branch or function
// is open it journals every change, so it can be undone and its end read by the names it
// changed alone, without copying the whole map.
#[derive(Clone, Default, Debug)]
pub(crate) struct Bindings {
    map: HashMap<String, Binding>,
    journal: Vec<Entry>,
    // Each journalled name's latest change, as an index into `journal`.
    last_change: HashMap<String, usize>,
    open: usize,
    // How many names start with `self.`: frames stored on an instance.
    self_names: usize,
}

impl Deref for Bindings {
    type Target = HashMap<String, Binding>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl Bindings {
    pub(crate) fn insert(&mut self, name: String, binding: Binding) -> Option<Binding> {
        let previous = self.map.insert(name.clone(), binding);
        self.count_self_name(&name, previous.is_none(), false);
        self.record(name, previous.clone());
        previous
    }

    pub(crate) fn remove(&mut self, name: &str) -> Option<Binding> {
        let previous = self.map.remove(name);
        self.count_self_name(name, false, previous.is_some());
        if previous.is_some() {
            self.record(name.to_string(), previous.clone());
        }
        previous
    }

    fn count_self_name(&mut self, name: &str, added: bool, removed: bool) {
        if name.starts_with(crate::self_frames::SELF_PREFIX) {
            if added {
                self.self_names += 1;
            }
            if removed {
                self.self_names -= 1;
            }
        }
    }

    // Whether any name is a frame stored on `self`.
    pub(crate) fn has_self_names(&self) -> bool {
        self.self_names > 0
    }

    fn record(&mut self, name: String, previous: Option<Binding>) {
        if self.open == 0 {
            return;
        }
        let before = self.last_change.insert(name.clone(), self.journal.len());
        self.journal.push((name, previous, before));
    }

    pub(super) fn mark(&mut self) -> usize {
        self.open += 1;
        self.journal.len()
    }

    pub(super) fn release(&mut self) {
        self.open = self.open.saturating_sub(1);
        if self.open == 0 {
            self.journal.clear();
            self.last_change.clear();
        }
    }

    // Whether `name` was rebound or unbound since `mark`.
    pub(super) fn changed_since(&self, mark: usize, name: &str) -> bool {
        self.last_change.get(name).is_some_and(|at| *at >= mark)
    }

    // What each name changed since `mark` holds now (`None`: no frame).
    pub(super) fn changes_since(&self, mark: usize) -> HashMap<String, Option<Binding>> {
        self.names_since(mark)
            .map(|name| (name.clone(), self.map.get(name).cloned()))
            .collect()
    }

    pub(super) fn position(&self) -> usize {
        self.journal.len()
    }

    pub(super) fn names_since(&self, position: usize) -> impl Iterator<Item = &String> {
        self.journal
            .get(position..)
            .unwrap_or_default()
            .iter()
            .map(|(name, _, _)| name)
    }

    pub(super) fn undo_to(&mut self, mark: usize) {
        while self.journal.len() > mark {
            let Some((name, previous, before)) = self.journal.pop() else {
                break;
            };
            match before {
                Some(at) => self.last_change.insert(name.clone(), at),
                None => self.last_change.remove(&name),
            };
            match previous {
                Some(binding) => {
                    let replaced = self.map.insert(name.clone(), binding);
                    self.count_self_name(&name, replaced.is_none(), false);
                }
                None => {
                    let removed = self.map.remove(&name);
                    self.count_self_name(&name, false, removed.is_some());
                }
            }
        }
    }
}
