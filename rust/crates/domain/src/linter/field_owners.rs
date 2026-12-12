//! Where a class a store names stands to the field's class: the class itself, one deriving
//! from it or one it derives from, another class, or none the project defines.

use super::frame_params::Constructor;
use super::traced_sql::MAX_HOPS;
use super::*;
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Owner {
    // The class whose field it is.
    Home,
    // A class deriving from it, and whether its constructor is its own.
    Sub { init: bool },
    // A class it derives from: its methods' stores into `self` are into the field.
    Base,
    Other,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Find {
    // A class with frame attributes.
    Frame,
    // One with frame attributes or bases.
    Known,
    // Any name, taken to be a class defined where it is not imported from.
    Any,
}

impl Linter {
    pub(super) fn owner(&self, file: &str, class: &str, home: &(String, String)) -> Option<Owner> {
        if class.is_empty() {
            return None;
        }
        if self.class_home(file, class, 0).as_ref() == Some(home) {
            return Some(Owner::Home);
        }
        if let Some(init) = self.subclass_of(file, class, home, &mut HashSet::new()) {
            return Some(Owner::Sub { init });
        }
        // A class from outside the project (`Any`, an installed package's) may hold anything.
        let located = self.find_class(file, class, 0, Find::Any)?;
        // `from app.model import MemberFrame as Members`, re-exported.
        if located == *home {
            return Some(Owner::Home);
        }
        if self.ancestors(home).contains(&located) {
            return Some(Owner::Base);
        }
        // Named as the field's class but not found where the name says: maybe it.
        let same_name = class.rsplit('.').next() == Some(home.1.as_str());
        if same_name && self.find_class(file, class, 0, Find::Known).is_none() {
            return None;
        }
        // `object`, a `TypeVar`, a `Protocol`: may stand for the field's class.
        let bases = self.bases_of(&located)?;
        if bases
            .iter()
            .any(|b| b.rsplit('.').next() == Some("Protocol"))
        {
            return None;
        }
        Some(Owner::Other)
    }

    pub(super) fn project_alias(&self, file: &str, class: &str) -> bool {
        self.find_class(file, class, 0, Find::Any)
            .is_some_and(|located| self.bases_of(&located).is_none())
    }

    // The bases of a class the project defines; `None` for any other name.
    pub(super) fn bases_of(&self, (file, class): &(String, String)) -> Option<&Vec<String>> {
        if *file == self.sql_module {
            return self.class_bases.get(class);
        }
        self.project_index
            .as_ref()?
            .files
            .get(file)?
            .class_bases
            .get(class)
    }

    // The classes `home` derives from, as far as the project can say.
    pub(super) fn ancestors(&self, home: &(String, String)) -> HashSet<(String, String)> {
        let mut found = HashSet::new();
        let mut queue = vec![home.clone()];
        while let Some((file, name)) = queue.pop() {
            let Some(class) = self.constructors_in(&file).and_then(|c| c.get(&name)) else {
                continue;
            };
            let bases = class.bases.iter();
            for located in bases.filter_map(|base| self.find_class(&file, base, 0, Find::Any)) {
                if found.len() < MAX_HOPS && found.insert(located.clone()) {
                    queue.push(located);
                }
            }
        }
        found
    }

    // Whether the class `file` names `local` derives from `home`, and if so whether it, or a
    // class between, has its own `__init__`.
    pub(super) fn subclass_of(
        &self,
        file: &str,
        local: &str,
        home: &(String, String),
        seen: &mut HashSet<(String, String)>,
    ) -> Option<bool> {
        let (defined, name) = self.find_class(file, local, 0, Find::Known)?;
        // A base that resolves to a class already on the way (`class X(X)` shadowing an import)
        // adds nothing.
        if !seen.insert((defined.clone(), name.clone())) || seen.len() > MAX_HOPS {
            return None;
        }
        let class = self.constructors_in(&defined)?.get(&name)?;
        class.bases.iter().find_map(|base| {
            if self.class_home(&defined, base, 0).as_ref() == Some(home) {
                return Some(class.init);
            }
            let between = self.subclass_of(&defined, base, home, seen)?;
            Some(class.init || between)
        })
    }

    // The file defining the class `file` names `local` (`Class` or `module.Class`), and its
    // name there; only classes with frame attributes are found.
    pub(super) fn class_home(
        &self,
        file: &str,
        local: &str,
        hops: usize,
    ) -> Option<(String, String)> {
        self.find_class(file, local, hops, Find::Frame)
    }

    // As `class_home`, finding the classes `find` says.
    pub(super) fn find_class(
        &self,
        file: &str,
        local: &str,
        hops: usize,
        find: Find,
    ) -> Option<(String, String)> {
        // Asked for every store of every field: the same answer for every file checked.
        let Some(index) = self.project_index.as_ref().filter(|_| hops == 0) else {
            return self.locate_class(file, local, hops, find);
        };
        let key = (file.to_string(), local.to_string(), find as u8);
        if let Some(known) = index
            .found_classes
            .read()
            .ok()
            .and_then(|f| f.get(&key).cloned())
        {
            return known;
        }
        let found = self.locate_class(file, local, hops, find);
        if let Ok(mut classes) = index.found_classes.write() {
            classes.insert(key, found.clone());
        }
        found
    }

    fn locate_class(
        &self,
        file: &str,
        local: &str,
        hops: usize,
        find: Find,
    ) -> Option<(String, String)> {
        if hops > MAX_HOPS {
            return None;
        }
        let exports = self.sql_exports_of(file)?;
        // `module.Class`, `package.module.Class`: the module's class.
        if let Some((module, class)) = local.rsplit_once('.') {
            let (root, rest) = module
                .split_once('.')
                .map_or((module, None), |(r, s)| (r, Some(s)));
            let (level, imported, original) = exports.imports.get(root)?;
            let mut target = if original.is_empty() {
                imported.clone()
            } else {
                crate::index::join_module(imported, original)
            };
            if let Some(rest) = rest {
                target = format!("{target}.{rest}");
            }
            let target = self.resolve_sql_module(file, *level, &target)?;
            return self.find_class(&target, class, hops + 1, find);
        }
        let defined = self.constructors_in(file).and_then(|c| c.get(local));
        if defined.is_some_and(|c| !(find == Find::Frame && c.subclass_only)) {
            return Some((file.to_string(), local.to_string()));
        }
        match exports.imports.get(local) {
            Some((level, module, original)) if !original.is_empty() => {
                let target = self.resolve_sql_module(file, *level, module)?;
                self.find_class(&target, original, hops + 1, find)
            }
            Some(_) => None,
            None => (find == Find::Any).then(|| (file.to_string(), local.to_string())),
        }
    }

    pub(super) fn constructors_in(&self, file: &str) -> Option<&frame_params::FrameConstructors> {
        if file == self.sql_module {
            return Some(&self.frame_constructors);
        }
        Some(
            &self
                .project_index
                .as_ref()?
                .files
                .get(file)?
                .frame_constructors,
        )
    }

    pub(super) fn constructor_of(&self, home: &(String, String)) -> Option<Constructor> {
        self.constructors_in(&home.0)?.get(&home.1).cloned()
    }
}
