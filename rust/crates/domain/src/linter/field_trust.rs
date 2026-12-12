//! Whether a frame field's stores can be trusted to say what it holds: no use of the field may
//! change the frame, and no code of the class may change what is stored.

use super::field_stores::{Find, Owner};
use super::*;
use crate::sql_sources::ANY_FIELD;

impl Linter {
    // The first use, by file, of an attribute named `field` that may change what it holds: on
    // any object, or through `self` in a method of `home`, a class deriving from it or one it
    // derives from (or one the checker cannot place).
    pub(super) fn unsafe_use(&self, field: &str, home: &(String, String)) -> Option<(&str, usize)> {
        let own = std::iter::once((self.sql_module.as_str(), self.own_unsafe_uses()));
        let others = self
            .project_index
            .iter()
            .flat_map(|index| &index.files)
            .filter(|(file, _)| **file != self.sql_module)
            .map(|(file, entry)| (file.as_str(), &entry.unsafe_uses));
        let mut found: Vec<(&str, usize)> = own
            .chain(others)
            .filter_map(|(file, uses)| {
                let line = uses.iter().filter_map(|(key, line)| {
                    let (class, attr) = key.rsplit_once('.').unzip();
                    let attr = attr.unwrap_or(key);
                    if attr != field && attr != ANY_FIELD {
                        return None;
                    }
                    let related = class.is_none_or(|class| {
                        !matches!(self.owner(file, class, home), Some(Owner::Other))
                    });
                    related.then_some(*line)
                });
                Some((file, line.min()?))
            })
            .collect();
        found.sort_unstable();
        found.into_iter().next()
    }

    // Whether `home`, a class it derives from or one deriving from it has code that may change
    // what its fields hold, or derives from a class the checker cannot read.
    pub(super) fn hooked(&self, home: &(String, String)) -> bool {
        let Some(class) = self.constructor_of(home) else {
            return true;
        };
        let unread_base = |file: &str, bases: &[String]| {
            bases
                .iter()
                .any(|base| self.find_class(file, base, 0, Find::Known).is_none())
        };
        // `dataclasses.dataclass = ..`: what `@dataclass` makes is not known.
        let patched = self.is_rebound("dataclass");
        // A `Protocol`: any class with the same fields is one.
        let structural = self.bases_of(home).is_some_and(|bases| {
            bases
                .iter()
                .any(|b| b.rsplit('.').next() == Some("Protocol"))
        });
        if class.hooks || patched || structural || unread_base(&home.0, &class.bases) {
            return true;
        }
        let ancestors = self.ancestors(home);
        let hooked_ancestor = ancestors.iter().any(|(file, name)| {
            self.constructors_in(file)
                .and_then(|c| c.get(name))
                .is_none_or(|c| c.hooks || unread_base(file, &c.bases))
        });
        hooked_ancestor || self.hooked_subclass(home)
    }

    fn hooked_subclass(&self, home: &(String, String)) -> bool {
        let own = std::iter::once((self.sql_module.as_str(), &self.frame_constructors));
        let others = self
            .project_index
            .iter()
            .flat_map(|index| &index.files)
            .filter(|(file, _)| **file != self.sql_module)
            .map(|(file, entry)| (file.as_str(), &entry.frame_constructors));
        own.chain(others).any(|(file, classes)| {
            classes.iter().any(|(name, class)| {
                class.hooks
                    && !class.bases.is_empty()
                    && self
                        .subclass_of(file, name, home, &mut std::collections::HashSet::new())
                        .is_some()
            })
        })
    }
}
