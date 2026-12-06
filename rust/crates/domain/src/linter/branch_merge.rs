use super::bindings::Binding;
use super::branches::{Fork, PathEnd};
use super::*;

impl Linter {
    // Back to the fork, then onto what the paths that reach here agree on: a name is a frame
    // only if every path that bound it left it one, holding what any path left.
    pub(super) fn merge_into(&mut self, fork: &Fork, ends: Vec<PathEnd>, line: usize) {
        self.rewind(fork);
        if ends.is_empty() {
            self.unreachable = true;
            return;
        }
        let mut names: Vec<&String> = ends.iter().flat_map(|end| end.changed.keys()).collect();
        names.sort();
        names.dedup();
        let mut held: Vec<(String, Held)> = Vec::new();
        for name in names {
            let mut here = Held::default();
            for end in &ends {
                let value = match end.changed.get(name) {
                    Some(value) => value.clone(),
                    None => self.variables.get(name).cloned(),
                };
                here.add(value, self.bound_by(name, end.clock));
            }
            held.push((name.clone(), here));
        }
        self.apply_merge(held, line);
        self.untracked_dtypes = agreed(ends.iter().map(|end| &end.untracked_dtypes));
        self.alias_groups = agreed(ends.iter().map(|end| &end.alias_groups));
    }

    // What the names a `try` statement changed hold after it, added up statement by statement.
    pub(super) fn note_stop(&mut self, stops: &mut Stops) {
        if self.unreachable {
            return;
        }
        let names: Vec<String> = self
            .variables
            .names_since(stops.position)
            .cloned()
            .collect();
        stops.position = self.variables.position();
        for name in names {
            let value = self.variables.get(&name).cloned();
            stops.held.entry(name).or_default().add(value, true);
        }
        stops
            .untracked_dtypes
            .retain(|name, table| self.untracked_dtypes.get(name) == Some(table));
        stops
            .alias_groups
            .retain(|name, group| self.alias_groups.get(name) == Some(group));
    }

    // The state a handler starts from: what any stop of the `try` body, or the state before it,
    // left.
    pub(super) fn merge_stops(&mut self, fork: &Fork, stops: Stops, line: usize) {
        self.rewind(fork);
        let mut held: Vec<(String, Held)> = stops.held.into_iter().collect();
        held.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, here) in &mut held {
            let before = self.variables.get(name.as_str()).cloned();
            here.bindings.reverse();
            here.add(before, self.bound_by(name, fork.clock));
            here.bindings.reverse();
        }
        self.apply_merge(held, line);
        self.untracked_dtypes = stops.untracked_dtypes;
        self.alias_groups = stops.alias_groups;
    }

    fn apply_merge(&mut self, held: Vec<(String, Held)>, line: usize) {
        for (name, here) in held {
            let result = match here.bindings.as_slice() {
                _ if here.untracked => None,
                [] => None,
                [only] => Some(only.clone()),
                bindings => {
                    let refs: Vec<&Binding> = bindings.iter().collect();
                    // A merged frame is shown as defined where a path last bound it.
                    let latest = bindings.iter().map(|(_, l)| *l).max().unwrap_or(line);
                    let schema = self.merged_schema(&name, &refs, latest);
                    // A reused schema keeps the line its frame was defined at.
                    Some(match bindings.iter().find(|(s, _)| *s == schema) {
                        Some(binding) => binding.clone(),
                        None => (schema, latest),
                    })
                }
            };
            match result {
                Some(binding) if self.variables.get(&name) != Some(&binding) => {
                    self.variables.insert(name, binding);
                }
                Some(_) => {}
                None => {
                    self.variables.remove(&name);
                }
            }
        }
    }

    // A frame the paths left under different schemas. Paths that agree on its columns and dtypes
    // keep the first one's. Otherwise it has the columns of every path, and none is certainly
    // missing unless every path lacks it; if a path left it open, it is open, still certainly
    // holding the columns every path has.
    fn merged_schema(&mut self, name: &str, bindings: &[&Binding], line: usize) -> String {
        let first = &bindings[0].0;
        let same = |schema: &String| {
            !self.schema_is_unresolved(schema)
                && self.schemas.get(schema) == self.schemas.get(first)
                && self.schema_frame_dtypes(schema) == self.schema_frame_dtypes(first)
        };
        if !self.schema_is_unresolved(first) && bindings.iter().all(|(schema, _)| same(schema)) {
            return first.clone();
        }
        let mut columns: Vec<String> = Vec::new();
        let mut certain: Option<Vec<String>> = None;
        let mut unresolved = false;
        for (schema, _) in bindings {
            let here = if self.schema_is_unresolved(schema) {
                unresolved = true;
                self.known_open_columns(schema).cloned().unwrap_or_default()
            } else {
                let cols = self.schemas.get(schema).cloned().unwrap_or_default();
                let new: Vec<String> = cols
                    .iter()
                    .filter(|c| !columns.contains(c))
                    .cloned()
                    .collect();
                columns.extend(new);
                cols
            };
            certain = Some(match certain {
                None => here,
                Some(so_far) => so_far.into_iter().filter(|c| here.contains(c)).collect(),
            });
        }
        if unresolved {
            let merged = self.make_inferred_schema(Vec::new(), name, line);
            self.unresolved_schemas.insert(merged.clone());
            let sources: Vec<String> = bindings.iter().map(|(s, _)| s.clone()).collect();
            self.inherit_openness(&merged, &sources);
            self.partial_columns
                .insert(merged.clone(), certain.unwrap_or_default());
            return merged;
        }
        self.make_inferred_schema(columns, name, line)
    }
}

// Per name, the distinct frames the paths that bound it left, and whether one left no frame.
#[derive(Default)]
pub(super) struct Held {
    bindings: Vec<Binding>,
    untracked: bool,
}

impl Held {
    fn add(&mut self, value: Option<Binding>, bound: bool) {
        match value {
            Some(binding) if !self.bindings.contains(&binding) => self.bindings.push(binding),
            Some(_) => {}
            // A path where the name was never bound would have stopped at its use.
            None if bound => self.untracked = true,
            None => {}
        }
    }
}

// What the stops of a `try` body left, gathered as the body is visited.
pub(super) struct Stops {
    pub(super) held: HashMap<String, Held>,
    pub(super) untracked_dtypes: HashMap<String, ast_extract::DtypeTable>,
    pub(super) alias_groups: HashMap<String, usize>,
    pub(super) position: usize,
}

// The entries every path agrees on.
fn agreed<'a, V: Clone + PartialEq + 'a>(
    mut maps: impl Iterator<Item = &'a HashMap<String, V>>,
) -> HashMap<String, V> {
    let Some(first) = maps.next() else {
        return HashMap::new();
    };
    let mut kept = first.clone();
    for map in maps {
        kept.retain(|name, value| map.get(name) == Some(value));
    }
    kept
}
