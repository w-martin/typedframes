//! Stores into object fields the index keeps: those of every module, and of notebooks, which
//! are not imported but may store into a field any module reads.

use super::*;
use crate::sql_sources;

// Excluded folders that hold no code of the project's own: environments, caches, tool state.
const NOT_PROJECT_CODE: &[&str] = &[
    "__pycache__",
    "node_modules",
    "site-packages",
    "venv",
    "env",
];

// Python the index does not read: `.pyw` scripts, Cython, IPython.
const UNREAD_CODE: &[&str] = &["ipy", "pxd", "pyw", "pyx"];

/// Indexes each notebook under `root` for its stores alone. Whether every store is seen: every
/// notebook could be read, no file holds Python the index does not read, and no excluded
/// folder that may hold the project's code (`build`, `target`, a configured exclude, or any
/// inside a package) holds Python.
pub(super) fn index_notebooks(
    fs: &dyn crate::ports::FileSystem,
    root: &Path,
    excluded: &std::collections::HashSet<String>,
    files: &mut HashMap<String, IndexEntry>,
) -> bool {
    let (notebooks, excluded_code) = walk(fs, root, excluded);
    let mut all_read = !excluded_code;
    for path in notebooks {
        let Some(path_str) = path.to_str() else {
            all_read = false;
            continue;
        };
        match notebook_entry(fs, &path) {
            Some(entry) => {
                files.insert(path_str.to_string(), entry);
            }
            None => all_read = false,
        }
    }
    all_read
}

// The notebooks under `root`, and whether an excluded folder that may be the project's holds
// Python.
fn walk(
    fs: &dyn crate::ports::FileSystem,
    root: &Path,
    excluded: &std::collections::HashSet<String>,
) -> (Vec<PathBuf>, bool) {
    let mut notebooks = Vec::new();
    let mut excluded_code = false;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs.read_dir(&dir).unwrap_or_default() {
            let name = entry.path.file_name().unwrap_or_default().to_string_lossy();
            let extension = entry.path.extension().and_then(|e| e.to_str());
            if !excluded.contains(name.as_ref()) {
                if entry.is_dir {
                    stack.push(entry.path);
                } else if extension == Some("ipynb") {
                    notebooks.push(entry.path);
                } else if extension.is_some_and(|e| UNREAD_CODE.contains(&e))
                    || !excluded_code && hidden_python(fs, &entry.path, extension)
                {
                    excluded_code = true;
                }
                continue;
            }
            // `app/venv/`: a folder of a package, named like an environment.
            let in_package = name != "__pycache__"
                && (fs.exists(&dir.join("__init__.py"))
                    || fs.exists(&entry.path.join("__init__.py")));
            let own =
                in_package || !name.starts_with('.') && !NOT_PROJECT_CODE.contains(&name.as_ref());
            if own && !excluded_code && entry.is_dir {
                let none = std::collections::HashSet::new();
                excluded_code = !discover::collect_files(fs, &entry.path, &none, "py").is_empty();
            } else if own && entry.path.extension().is_some_and(|e| e == "py") {
                excluded_code = true;
            }
        }
    }
    (notebooks, excluded_code)
}

// `bin/tagger` starting `#!/usr/bin/env python`, or a Quarto or R Markdown document with a
// Python chunk.
fn hidden_python(fs: &dyn crate::ports::FileSystem, path: &Path, extension: Option<&str>) -> bool {
    let chunked = matches!(extension, Some("qmd" | "Rmd" | "rmd"));
    if extension.is_some() && !chunked {
        return false;
    }
    let small = fs
        .metadata(path)
        .is_ok_and(|m| m.is_file && m.len <= 1 << 20);
    let Some(text) = small.then(|| fs.read(path).ok()).flatten() else {
        return false;
    };
    let text = String::from_utf8_lossy(&text);
    if chunked {
        return text.contains("```{python");
    }
    text.lines()
        .next()
        .is_some_and(|line| line.starts_with("#!") && line.contains("python"))
}

fn notebook_entry(fs: &dyn crate::ports::FileSystem, path: &Path) -> Option<IndexEntry> {
    let notebook = crate::notebook::parse(&fs.read(path).ok()?).ok()?;
    let source = notebook.source_code();
    let parsed = ruff_python_parser::parse_module(source).ok()?;
    let module = parsed.syntax();
    let mut sql_exports = sql_sources::references_only(module, source);
    let imports = sql_exports.imports.clone();
    let imported = |name: &str| imports.contains_key(name);
    let stores = sql_sources::field_stores(module, source, &|_| true, &imported);
    sql_exports.rebound.extend(stores.rebound);
    Some(IndexEntry {
        sql_exports,
        field_stores: stores.fields,
        param_effects: stores.effects,
        unsafe_uses: stores.unsafe_uses,
        source_hash: super::source_hash(source),
        frame_constructors: crate::linter::frame_sites(module).constructors,
        ..IndexEntry::default()
    })
}

/// Whether `dir` is its project's root: the folder holding its `pyproject.toml`, or any folder
/// when there is none.
pub(super) fn is_project_root(fs: &dyn crate::ports::FileSystem, dir: &Path) -> bool {
    let Some(root) = crate::config::find_project_root_opt(fs, dir) else {
        return true;
    };
    let canonical = |p: &Path| fs.canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canonical(&root) == canonical(dir)
}

// Drops the field stores that cannot reach a frame field: constructions of classes with no frame
// attribute, and stores into attributes no class holds a frame in.
pub(super) fn retain_frame_stores(files: &mut HashMap<String, IndexEntry>) {
    let classes = frame_classes(files);
    for entry in files.values_mut() {
        entry
            .frame_constructors
            .retain(|name, c| !c.subclass_only || classes.contains(name));
    }
    let fields: std::collections::HashSet<String> = files
        .values()
        .flat_map(|e| e.frame_fields.values().flat_map(|f| f.keys().cloned()))
        .collect();
    for entry in files.values_mut() {
        let any = crate::sql_sources::ANY_FIELD;
        entry.unsafe_uses.retain(|key, _| {
            let name = key.rsplit_once('.').map_or(key.as_str(), |(_, name)| name);
            name == any || fields.contains(name)
        });
        let imports = &entry.sql_exports.imports;
        entry.field_stores.retain(|store| {
            use crate::sql_sources::{Slot, ANY_FIELD};
            // Into an object's attribute: kept by field, whatever the object's class.
            if let Slot::Attribute(f) | Slot::Adds(f, _) | Slot::Changes(f) | Slot::Passed(f, _) =
                &store.slot
            {
                return f == ANY_FIELD || fields.contains(f);
            }
            if store.class.is_empty() {
                return false;
            }
            // An imported name may be a frame class under another name (`import X as Members`,
            // `Members = X` in the module it comes from): kept, to be followed later.
            let name = store.class.rsplit('.').next().unwrap_or_default();
            classes.contains(name) || imports.contains_key(&store.class)
        });
    }
}

// The names of classes holding a frame, and of those deriving from one, by name alone.
fn frame_classes(files: &HashMap<String, IndexEntry>) -> std::collections::HashSet<String> {
    let mut classes: std::collections::HashSet<String> = files
        .values()
        .flat_map(|e| e.frame_constructors.iter())
        .filter(|(_, c)| !c.subclass_only)
        .map(|(name, _)| name.clone())
        .collect();
    loop {
        let before = classes.len();
        for entry in files.values() {
            let imports = &entry.sql_exports.imports;
            for (name, c) in &entry.frame_constructors {
                let derives = c.bases.iter().any(|base| {
                    let named = imports
                        .get(base)
                        .map(|(_, _, original)| original.as_str())
                        .filter(|o| !o.is_empty())
                        .unwrap_or_else(|| base.rsplit('.').next().unwrap_or_default());
                    classes.contains(named)
                });
                if c.subclass_only && derives && !classes.contains(name) {
                    classes.insert(name.clone());
                }
            }
        }
        if classes.len() == before {
            return classes;
        }
    }
}
