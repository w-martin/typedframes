//! What a frame field holds, from every place the project stores into it: when each store is
//! the result of a query, the field has those queries' columns.

pub(super) use super::field_owners::{Find, Owner};
use super::frame_params::Constructor;
use super::traced_sql::{Obj, Scope};
use super::*;
use crate::sql_sources::{callee_text, FieldStore, Slot, SqlName, ANY_FIELD};

const MAX_ARGUMENT_DEPTH: usize = 2;

#[derive(Clone, Debug)]
pub(crate) enum Stored {
    /// Every store traces to SQL: the columns, and the `.sql` files they come from.
    Columns(Vec<String>, Vec<String>),
    /// Why the columns are not known: a store that could not be followed, as `file:line`.
    Broken(String),
}

enum Effect {
    Irrelevant,
    Gives(PathBuf),
    // `MemberFrame(frame=pd.DataFrame({"member_id": [1]}))`: a frame of the columns named.
    Built(Vec<String>),
    Adds(String),
    Broken,
}

impl Linter {
    /// What `class.field` holds, `class` as this file names it.
    pub(super) fn stored_field(&self, class: &str, field: &str) -> Stored {
        let key = (class.to_string(), field.to_string());
        if let Some(found) = self.stored_fields.borrow().get(&key) {
            return found.clone();
        }
        let found = self.work_out_stored(class, field);
        self.stored_fields.borrow_mut().insert(key, found.clone());
        found
    }

    fn work_out_stored(&self, class: &str, field: &str) -> Stored {
        // A file not indexed may store anything.
        if !self
            .project_index
            .as_ref()
            .is_some_and(|index| index.covers_project)
        {
            return Stored::Broken(String::new());
        }
        let Some(home) = self.class_home(&self.sql_module, class, 0) else {
            return Stored::Broken(String::new());
        };
        // The same for every file checked: worked out once, as each file would otherwise follow
        // every store of the project again.
        let key = (home.0.clone(), home.1.clone(), field.to_string());
        let cell = self.project_index.as_ref().and_then(|index| {
            let mut shared = index.stored_fields.lock().ok()?;
            Some(std::sync::Arc::clone(shared.entry(key).or_default()))
        });
        match cell {
            Some(cell) => cell.get_or_init(|| self.stored_at(&home, field)).clone(),
            None => self.stored_at(&home, field),
        }
    }

    fn stored_at(&self, home: &(String, String), field: &str) -> Stored {
        let home = home.clone();
        let constructor = self.constructor_of(&home);
        let mut columns: Vec<String> = Vec::new();
        let mut sources: Vec<String> = Vec::new();
        let mut gives = false;
        if self.hooked(&home) {
            return Stored::Broken(String::new());
        }
        // Left out by a caller, the field keeps its default.
        let defaulted = constructor.as_ref().is_some_and(|c| {
            c.defaults
                .iter()
                .any(|d| d == field || self.param_sets(&home, Some(c), d, field))
        });
        if defaulted {
            return Stored::Broken(String::new());
        }
        let mut broken: Option<(&str, usize)> = self.unsafe_use(field, &home);
        for (file, store) in self.stores_for(&home) {
            let effect = self.store_effect(file, store, &home, field, constructor.as_ref());
            let path = match effect {
                Effect::Irrelevant => continue,
                Effect::Adds(column) => {
                    push_new(&mut columns, column);
                    continue;
                }
                Effect::Broken => {
                    earliest(&mut broken, (file, store.line));
                    continue;
                }
                Effect::Built(built) => {
                    gives = true;
                    built.into_iter().for_each(|c| push_new(&mut columns, c));
                    push_new(&mut sources, self.site(file, store.line));
                    continue;
                }
                Effect::Gives(path) => path,
            };
            let selected = self.read_sql_once(&path).map(|text| {
                sql::columns_from_select(&sql::neutralise_template(&text), self.sql_dialect)
            });
            let Some(sql::SqlOutcome::Columns(selected)) = selected else {
                earliest(&mut broken, (file, store.line));
                continue;
            };
            gives = true;
            selected.into_iter().for_each(|c| push_new(&mut columns, c));
            push_new(&mut sources, self.relative(&path.to_string_lossy()));
        }
        // A break is only worth naming where SQL is followed at all.
        match broken {
            Some((file, line)) if gives || self.traces_sql() => {
                return Stored::Broken(self.site(file, line))
            }
            Some(_) => return Stored::Broken(String::new()),
            None if !gives => return Stored::Broken(String::new()),
            None => {}
        }
        Stored::Columns(columns, sources)
    }

    fn store_effect(
        &self,
        file: &str,
        store: &FieldStore,
        home: &(String, String),
        field: &str,
        constructor: Option<&Constructor>,
    ) -> Effect {
        if matches!(&store.slot, Slot::Attribute(f) | Slot::Changes(f) | Slot::Adds(f, _) | Slot::Passed(f, _) if f != field && f != ANY_FIELD)
        {
            return Effect::Irrelevant;
        }
        let owner = self.owner(file, &store.class, home);
        // A dataclass's positions count its bases' fields first, which are not followed.
        let shifted = constructor.is_none_or(|c| !c.init)
            && (matches!(owner, Some(Owner::Sub { .. }))
                || constructor.is_some_and(|c| !c.bases.is_empty() || c.irregular));
        match &store.slot {
            _ if owner == Some(Owner::Other) => Effect::Irrelevant,
            // A class the checker cannot locate (imported inside a function, say) named as the
            // field's class may be it.
            Slot::Keyword(_) | Slot::Position(_) | Slot::Unpacked
                if owner.is_none() && store.class.rsplit('.').next() == Some(home.1.as_str()) =>
            {
                Effect::Broken
            }
            // `Members = MemberFrame` in another module: a name of the project that is no class.
            // Handed around rather than called, a name in capitals (`MEMBERS_SQL`) is a constant.
            Slot::Keyword(_) | Slot::Position(_) | Slot::Unpacked
                if owner.is_none()
                    && !matches!(&store.slot, Slot::Keyword(k) if k != field)
                    && !(store.slot == Slot::Unpacked
                        && !store.class.contains(char::is_lowercase))
                    && self.project_alias(file, &store.class) =>
            {
                Effect::Broken
            }
            Slot::Keyword(_) | Slot::Position(_) | Slot::Unpacked
                if owner.is_none() || owner == Some(Owner::Base) =>
            {
                Effect::Irrelevant
            }
            Slot::Unpacked => Effect::Broken,
            Slot::Keyword(_) | Slot::Position(_) if owner == Some(Owner::Sub { init: true }) => {
                Effect::Broken
            }
            Slot::Position(_) if shifted => Effect::Broken,
            Slot::Keyword(param) => {
                if self.param_sets(home, constructor, param, field) {
                    self.origin_effect(file, store)
                } else {
                    Effect::Irrelevant
                }
            }
            Slot::Position(i) => match constructor.and_then(|c| c.params.get(*i)) {
                Some(param) if self.param_sets(home, constructor, param, field) => {
                    self.origin_effect(file, store)
                }
                Some(_) => Effect::Irrelevant,
                None => Effect::Broken,
            },
            // `self.frame = frame` in `__init__`: the constructor's callers say what it is.
            Slot::Attribute(_)
                if store.param.is_some()
                    && matches!(owner, Some(Owner::Home | Owner::Sub { .. })) =>
            {
                Effect::Irrelevant
            }
            Slot::Attribute(_) => self.origin_effect(file, store),
            Slot::Adds(_, column) => Effect::Adds(column.clone()),
            Slot::Changes(_) => Effect::Broken,
            Slot::Passed(_, forward) if self.callee_mutates(file, forward) => Effect::Broken,
            Slot::Passed(..) => Effect::Irrelevant,
        }
    }

    // Whether the constructor's `param` is what `field` is set to.
    fn param_sets(
        &self,
        home: &(String, String),
        constructor: Option<&Constructor>,
        param: &str,
        field: &str,
    ) -> bool {
        if !constructor.is_some_and(|c| c.init) {
            return param == field;
        }
        let stores = if home.0 == self.sql_module {
            self.own_field_stores()
        } else {
            match self
                .project_index
                .as_ref()
                .and_then(|i| i.files.get(&home.0))
            {
                Some(entry) => &entry.field_stores,
                None => return false,
            }
        };
        stores.iter().any(|s| {
            s.class == home.1
                && s.slot == Slot::Attribute(field.to_string())
                && s.param.as_deref() == Some(param)
        })
    }

    fn origin_effect(&self, file: &str, store: &FieldStore) -> Effect {
        let Some(text) = &store.origin else {
            return Effect::Broken;
        };
        if store.passes.iter().any(|f| self.callee_mutates(file, f)) {
            return Effect::Broken;
        }
        let Ok(parsed) = ruff_python_parser::parse_expression(text) else {
            return Effect::Broken;
        };
        let Expr::Call(call) = parsed.expr() else {
            return Effect::Broken;
        };
        // A project function given the SQL may return anything; a load or a repository outside
        // the project gives the query's result.
        let callee = callee_text(&call.func, None);
        let method = callee.rsplit('.').next().unwrap_or_default();
        let replaced = self.is_rebound(method) || self.is_rebound_exact(&format!(".{method}"));
        if callee == "?"
            || replaced
            || !self.project_callables(file, &callee, 0).is_empty()
            || !self.outside_project(file, &call.func)
        {
            return Effect::Broken;
        }
        if is_dataframe_constructor_callee(&call.func) {
            return literal_frame_columns(call).map_or(Effect::Broken, Effect::Built);
        }
        let scope = Scope {
            file: file.to_string(),
            args: HashMap::new(),
            locals: false,
            this: None,
        };
        match self.call_sql_file(&scope, call, 0) {
            Some(path) => Effect::Gives(path),
            None => Effect::Broken,
        }
    }

    // `pd.read_sql`, `read_sql` imported from pandas, `repo.get` on an object the code is given:
    // not a name the project binds (`read_sql = lambda ..`) nor a project module's.
    fn outside_project(&self, file: &str, func: &Expr) -> bool {
        let mut root = func;
        while let Expr::Attribute(a) = root {
            root = &a.value;
        }
        let Expr::Name(name) = root else {
            return false;
        };
        let imported = self
            .sql_exports_of(file)
            .and_then(|exports| exports.imports.get(name.id.as_str()));
        match imported {
            Some((level, module, _)) => {
                *level == 0 && self.resolve_sql_module(file, 0, module).is_none()
            }
            None => !std::ptr::eq(root, func),
        }
    }

    // The `.sql` file a call is given, directly or wrapped in a query object
    // (`QueryDto(sql=..)`, `text(..)`). Given the result of another call that is given SQL
    // (`pd.merge(pd.read_sql(q, conn), ..)`), it is that result, changed: not followed.
    fn call_sql_file(&self, scope: &Scope, call: &ast::ExprCall, depth: usize) -> Option<PathBuf> {
        let keywords = call.arguments.keywords.iter().map(|k| &k.value);
        let mut found = None;
        for argument in call.arguments.args.iter().chain(keywords) {
            if let Some(path) = self.argument_sql_file(scope, argument) {
                found.get_or_insert(path);
                continue;
            }
            let Expr::Call(inner) = argument else {
                continue;
            };
            if depth >= MAX_ARGUMENT_DEPTH {
                continue;
            }
            if let Some(path) = self.call_sql_file(scope, inner, depth + 1) {
                if !wraps_query(inner) {
                    return None;
                }
                found.get_or_insert(path);
            }
        }
        found
    }

    fn argument_sql_file(&self, scope: &Scope, argument: &Expr) -> Option<PathBuf> {
        if self.traces_sql() {
            if let Some(Obj::Text(path) | Obj::Name(_, SqlName::Text(path))) =
                self.sql_object(scope, argument, 0)
            {
                return Some(path);
            }
        }
        self.accessor_sql_file(&scope.file, argument)
    }

    // `queries.members.sql` or `queries.members`, with `queries` imported: `members.sql` beside
    // the module `queries` comes from, as `sql_accessor_text` reads it in the file being checked.
    fn accessor_sql_file(&self, file: &str, expr: &Expr) -> Option<PathBuf> {
        let Expr::Attribute(attr) = expr else {
            return None;
        };
        if let (query @ Expr::Attribute(_), "sql") = (&*attr.value, attr.attr.as_str()) {
            return self.accessor_sql_file(file, query);
        }
        let Expr::Name(base) = &*attr.value else {
            return None;
        };
        let (level, module, original) = self.sql_exports_of(file)?.imports.get(base.id.as_str())?;
        let module_file = self.resolve_sql_module(file, *level, module)?;
        let dir = Path::new(&module_file).parent()?;
        let name = format!("{}.sql", attr.attr);
        [dir.join(&name), dir.join(original).join(&name)]
            .into_iter()
            .find(|path| self.read_sql_once(path).is_some())
    }

    fn site(&self, file: &str, line: usize) -> String {
        format!("{}:{line}", self.relative(file))
    }

    pub(super) fn relative(&self, path: &str) -> String {
        let path = Path::new(path);
        self.project_root
            .as_ref()
            .and_then(|root| path.strip_prefix(root).ok())
            .unwrap_or(path)
            .display()
            .to_string()
    }
}

// `QueryDto(sql=..)`, `sqlalchemy.text(..)`: an object holding a query, not a frame.
fn wraps_query(call: &ast::ExprCall) -> bool {
    let name = match &*call.func {
        Expr::Name(n) => n.id.as_str(),
        Expr::Attribute(a) => a.attr.as_str(),
        _ => return false,
    };
    name == "text" || name.starts_with(|c: char| c.is_ascii_uppercase())
}

fn earliest<'a>(broken: &mut Option<(&'a str, usize)>, at: (&'a str, usize)) {
    if broken.is_none_or(|first| at < first) {
        *broken = Some(at);
    }
}

fn push_new(into: &mut Vec<String>, item: String) {
    if !into.contains(&item) {
        into.push(item);
    }
}

// `pd.DataFrame({"member_id": [1], "spend": [2]})`, read on its own: the store may be in a
// module other than the one being checked.
fn literal_frame_columns(call: &ast::ExprCall) -> Option<Vec<String>> {
    let [Expr::Dict(data)] = &call.arguments.args[..] else {
        return None;
    };
    let plain = call.arguments.keywords.iter().all(|k| {
        k.arg
            .as_ref()
            .is_some_and(|a| matches!(a.as_str(), "dtype" | "index" | "copy"))
    });
    let columns: Option<Vec<String>> = data
        .items
        .iter()
        .map(|item| Some(ast_extract::extract_string_literal(item.key.as_ref()?)?.to_string()))
        .collect();
    columns.filter(|c| plain && !c.is_empty())
}
