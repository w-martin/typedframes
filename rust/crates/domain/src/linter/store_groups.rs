//! Every store of the project, grouped once by the class it names, so that working out one
//! field visits only the stores that may be into it.

use super::*;
use crate::sql_sources::FieldStore;
use field_owners::Find;
use std::collections::HashSet;

/// The class each store names, as found (`None` when not found), to `(file, position)` of the
/// stores naming it.
pub(crate) type StoreGroups = HashMap<Option<(String, String)>, Vec<(String, usize)>>;

impl Linter {
    /// The stores that may be into a field of `home`, in file order.
    pub(super) fn stores_for(&self, home: &(String, String)) -> Vec<(&str, &FieldStore)> {
        let Some(index) = self.project_index.as_ref() else {
            return Vec::new();
        };
        let groups = index.store_groups.get_or_init(|| self.group_stores(index));
        let ancestors = self.ancestors(home);
        let mut stores: Vec<(&str, usize, &FieldStore)> = Vec::new();
        for (located, members) in groups {
            if !self.may_be(located.as_ref(), home, &ancestors) {
                continue;
            }
            for (file, at) in members {
                if *file == self.sql_module && !self.stores_indexed {
                    continue;
                }
                let entry = index.files.get(file);
                if let Some(store) = entry.and_then(|e| e.field_stores.get(*at)) {
                    stores.push((file.as_str(), *at, store));
                }
            }
        }
        if !self.stores_indexed {
            let own = self.field_stores.iter().enumerate();
            stores.extend(own.map(|(at, s)| (self.sql_module.as_str(), at, s)));
        }
        stores.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        stores
            .into_iter()
            .map(|(file, _, store)| (file, store))
            .collect()
    }

    fn group_stores(&self, index: &ProjectIndex) -> StoreGroups {
        let mut groups = StoreGroups::new();
        for (file, entry) in &index.files {
            for (at, store) in entry.field_stores.iter().enumerate() {
                let located = if store.class.is_empty() {
                    None
                } else {
                    self.find_class(file, &store.class, 0, Find::Any)
                };
                groups.entry(located).or_default().push((file.clone(), at));
            }
        }
        groups
    }

    // Whether a store naming `located` may be into `home`'s field: `home` itself, a class it
    // derives from or one deriving from it, or a name that is not surely another class.
    fn may_be(
        &self,
        located: Option<&(String, String)>,
        home: &(String, String),
        ancestors: &HashSet<(String, String)>,
    ) -> bool {
        let Some(located) = located else {
            return true;
        };
        // Named as the field's class: `owner` may not place it, and then counts it.
        if located == home || located.1 == home.1 || ancestors.contains(located) {
            return true;
        }
        match self.bases_of(located) {
            None => true,
            Some(bases)
                if bases
                    .iter()
                    .any(|b| b.rsplit('.').next() == Some("Protocol")) =>
            {
                true
            }
            Some(_) => self.ancestors(located).contains(home),
        }
    }
}
