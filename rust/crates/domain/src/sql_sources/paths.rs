//! What an expression stands for as far as SQL files go: text, a path, a folder's files, a
//! table of their texts, a template.

use super::*;

/// One file, or the files of a folder named after a key: `dir/{prefix}{key}{suffix}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) enum Files {
    One(PathBuf),
    Named {
        dir: PathBuf,
        prefix: String,
        suffix: String,
    },
}

impl Files {
    pub(crate) fn named(&self, key: &str) -> Option<PathBuf> {
        match self {
            Files::One(_) => None,
            Files::Named {
                dir,
                prefix,
                suffix,
            } => Some(dir.join(format!("{prefix}{key}{suffix}"))),
        }
    }

    pub(crate) fn one(&self) -> Option<&Path> {
        match self {
            Files::One(path) => Some(path),
            Files::Named { .. } => None,
        }
    }
}

/// `hole` names what fills a key: a parameter, a constructor field, an enum member's value or
/// name, or `*` for the files a loop over a folder visits.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Sym {
    Str(String),
    Key {
        prefix: String,
        suffix: String,
        hole: String,
    },
    Path(PathBuf),
    Paths {
        files: Files,
        hole: String,
    },
    Text {
        files: Files,
        hole: Option<String>,
    },
    Table(Keyed),
    Templates(PathBuf),
    Template {
        files: Files,
        hole: Option<String>,
    },
    // An open file, before `.read()`.
    Handle {
        files: Files,
        hole: Option<String>,
    },
    Unknown,
}

impl Sym {
    pub(super) fn key(hole: &str) -> Sym {
        Sym::Key {
            prefix: String::new(),
            suffix: String::new(),
            hole: hole.to_string(),
        }
    }
}

pub(super) const GLOB_HOLE: &str = "*";

pub(super) struct Env<'a> {
    pub(super) module_path: &'a Path,
    pub(super) names: &'a HashMap<String, Sym>,
}

// `Environment(loader=..)` alone: other options (`line_statement_prefix`, custom delimiters,
// extensions) change how a template reads.
fn plain_environment(call: &ast::ExprCall) -> Option<&Expr> {
    let only_loader = call.arguments.args.is_empty()
        && call.arguments.keywords.len() == 1
        && call.arguments.keywords[0]
            .arg
            .as_ref()
            .is_some_and(|a| a.as_str() == "loader");
    only_loader.then(|| &call.arguments.keywords[0].value)
}

const KEEP_TEXT: &[&str] = &["strip", "lstrip", "rstrip", "format", "decode"];

impl Env<'_> {
    pub(super) fn eval(&self, expr: &Expr) -> Sym {
        match expr {
            Expr::StringLiteral(s) => Sym::Str(s.value.to_str().to_string()),
            Expr::Name(name) if name.id.as_str() == "__file__" => {
                Sym::Path(self.module_path.to_path_buf())
            }
            Expr::Name(name) => self.lookup(name.id.as_str()),
            Expr::Attribute(attr) => self.attribute(attr),
            Expr::BinOp(op) if matches!(op.op, ast::Operator::Div) => {
                join(self.eval(&op.left), self.eval(&op.right))
            }
            Expr::BinOp(op) if matches!(op.op, ast::Operator::Add) => {
                concat(self.eval(&op.left), self.eval(&op.right))
            }
            Expr::FString(fstring) => self.fstring(fstring),
            Expr::Subscript(sub) => subscript(self.eval(&sub.value), self.eval(&sub.slice)),
            Expr::DictComp(comp) => self.dict_comprehension(comp),
            Expr::Call(call) => self.call(call),
            _ => Sym::Unknown,
        }
    }

    fn lookup(&self, name: &str) -> Sym {
        self.names.get(name).cloned().unwrap_or(Sym::Unknown)
    }

    fn attribute(&self, attr: &ast::ExprAttribute) -> Sym {
        if let Some(sym) = dotted(attr).and_then(|d| self.names.get(&d)) {
            return sym.clone();
        }
        match (self.eval(&attr.value), attr.attr.as_str()) {
            (Sym::Path(path), "parent") => parent(path),
            (Sym::Paths { files, hole }, "stem") => {
                let Files::Named { prefix, suffix, .. } = files else {
                    return Sym::Unknown;
                };
                match suffix.rsplit_once('.') {
                    Some((stem_suffix, _)) => Sym::Key {
                        prefix,
                        suffix: stem_suffix.to_string(),
                        hole,
                    },
                    None => Sym::Unknown,
                }
            }
            (Sym::Paths { files, hole }, "name") => match files {
                Files::Named { prefix, suffix, .. } => Sym::Key {
                    prefix,
                    suffix,
                    hole,
                },
                Files::One(_) => Sym::Unknown,
            },
            _ => Sym::Unknown,
        }
    }

    // `{p.stem: p.read_text() for p in folder.glob("*.sql")}`.
    fn dict_comprehension(&self, comp: &ast::ExprDictComp) -> Sym {
        let [generator] = &comp.generators[..] else {
            return Sym::Unknown;
        };
        let (Expr::Name(target), paths @ Sym::Paths { .. }) =
            (&generator.target, self.eval(&generator.iter))
        else {
            return Sym::Unknown;
        };
        let mut names = self.names.clone();
        names.insert(target.id.to_string(), paths);
        let inner = Env {
            module_path: self.module_path,
            names: &names,
        };
        let Some(key) = &comp.key else {
            return Sym::Unknown;
        };
        match (inner.eval(key), inner.eval(&comp.value)) {
            (
                Sym::Key {
                    prefix,
                    suffix,
                    hole,
                },
                Sym::Text {
                    files,
                    hole: Some(filled),
                },
            ) if hole == filled => Sym::Table(Keyed {
                files,
                key_prefix: prefix,
                key_suffix: suffix,
            }),
            _ => Sym::Unknown,
        }
    }

    fn fstring(&self, fstring: &ast::ExprFString) -> Sym {
        let mut parts = Vec::new();
        for part in fstring.value.iter() {
            match part {
                ast::FStringPartRef::Literal(lit) => parts.push(Sym::Str(lit.value.to_string())),
                ast::FStringPartRef::FString(f) => {
                    parts.extend(f.elements.iter().map(|e| self.fstring_element(e)));
                }
            }
        }
        parts
            .into_iter()
            .reduce(concat)
            .unwrap_or(Sym::Str(String::new()))
    }

    fn fstring_element(&self, element: &ast::InterpolatedStringElement) -> Sym {
        match element {
            ast::InterpolatedStringElement::Literal(lit) => Sym::Str(lit.value.to_string()),
            ast::InterpolatedStringElement::Interpolation(i)
                if i.conversion == ast::ConversionFlag::None
                    && i.format_spec.is_none()
                    && i.debug_text.is_none() =>
            {
                self.eval(&i.expression)
            }
            ast::InterpolatedStringElement::Interpolation(_) => Sym::Unknown,
        }
    }

    fn call(&self, call: &ast::ExprCall) -> Sym {
        let args = &call.arguments.args;
        let first = || args.first().map_or(Sym::Unknown, |a| self.eval(a));
        match &*call.func {
            Expr::Name(name) => match name.id.as_str() {
                "Path" | "PurePath" | "PosixPath" => as_path(first()),
                "str" | "fspath" => first(),
                "open" => as_handle(first()),
                "files" => self.package_dir(args.first()),
                "FileSystemLoader" => first(),
                "Environment" => match plain_environment(call).map(|v| self.eval(v)) {
                    Some(Sym::Path(dir)) => Sym::Templates(dir),
                    _ => Sym::Unknown,
                },
                _ => Sym::Unknown,
            },
            Expr::Attribute(method) => self.method(method, call),
            _ => Sym::Unknown,
        }
    }

    fn module_call(&self, module: &str, name: &str, call: &ast::ExprCall) -> Option<Sym> {
        let args = &call.arguments.args;
        let first = || args.first().map_or(Sym::Unknown, |a| self.eval(a));
        Some(match (module, name) {
            ("pathlib", "Path" | "PurePath") => as_path(first()),
            ("os", "fspath") => first(),
            ("os.path", "dirname") => match first() {
                Sym::Path(path) => parent(path),
                _ => Sym::Unknown,
            },
            ("os.path", "abspath" | "realpath" | "normpath") => first(),
            ("os.path", "join") => args
                .iter()
                .map(|a| self.eval(a))
                .reduce(join)
                .unwrap_or(Sym::Unknown),
            ("importlib.resources" | "resources", "files") => self.package_dir(args.first()),
            ("jinja2", "FileSystemLoader") => first(),
            ("jinja2", "Environment") => match plain_environment(call).map(|v| self.eval(v)) {
                Some(Sym::Path(dir)) => Sym::Templates(dir),
                _ => Sym::Unknown,
            },
            _ => return None,
        })
    }

    fn method(&self, method: &ast::ExprAttribute, call: &ast::ExprCall) -> Sym {
        let name = method.attr.as_str();
        if let Some(sym) = dotted_of(&method.value).and_then(|m| self.module_call(&m, name, call)) {
            return sym;
        }
        let args = &call.arguments.args;
        let first = || args.first().map_or(Sym::Unknown, |a| self.eval(a));
        match (self.eval(&method.value), name) {
            (Sym::Path(path), "resolve" | "absolute") => Sym::Path(path),
            (path @ (Sym::Path(_) | Sym::Paths { .. }), "joinpath") => {
                args.iter().map(|a| self.eval(a)).fold(path, join)
            }
            (Sym::Path(dir), "glob" | "rglob") => match first() {
                Sym::Str(pattern) => glob(dir, &pattern),
                _ => Sym::Unknown,
            },
            (path @ (Sym::Path(_) | Sym::Paths { .. }), "open") => as_handle(path),
            (path @ (Sym::Path(_) | Sym::Paths { .. }), "read_text") => as_text(path),
            (Sym::Handle { files, hole }, "read") => Sym::Text { files, hole },
            (text @ Sym::Text { .. }, m) if KEEP_TEXT.contains(&m) => text,
            (Sym::Table(keyed), "get") => subscript(Sym::Table(keyed), first()),
            (Sym::Templates(dir), "get_template") => match join(Sym::Path(dir), first()) {
                Sym::Path(path) => Sym::Template {
                    files: Files::One(path),
                    hole: None,
                },
                Sym::Paths { files, hole } => Sym::Template {
                    files,
                    hole: Some(hole),
                },
                _ => Sym::Unknown,
            },
            (Sym::Template { files, hole }, "render") => Sym::Text { files, hole },
            _ => Sym::Unknown,
        }
    }

    // `files("app.sql")`, `files(__package__)`: a package's folder, found from this module's.
    fn package_dir(&self, package: Option<&Expr>) -> Sym {
        let own = self.module_path.parent();
        let dotted = match package {
            Some(Expr::Name(n)) if matches!(n.id.as_str(), "__package__" | "__name__") => {
                return own.map_or(Sym::Unknown, |dir| Sym::Path(dir.into()));
            }
            Some(expr) => match self.eval(expr) {
                Sym::Str(s) => s,
                _ => return Sym::Unknown,
            },
            None => return Sym::Unknown,
        };
        let parts: Vec<&str> = dotted.split('.').collect();
        let mut dir = own;
        while let Some(candidate) = dir {
            if candidate.file_name().and_then(|n| n.to_str()) == Some(parts[0]) {
                let path = parts[1..]
                    .iter()
                    .fold(candidate.to_path_buf(), |d, p| d.join(p));
                return Sym::Path(path);
            }
            dir = candidate.parent();
        }
        Sym::Unknown
    }
}

fn parent(path: PathBuf) -> Sym {
    path.parent().map_or(Sym::Unknown, |p| Sym::Path(p.into()))
}

fn as_path(sym: Sym) -> Sym {
    match sym {
        Sym::Str(s) => Sym::Path(PathBuf::from(s)),
        path @ (Sym::Path(_) | Sym::Paths { .. }) => path,
        _ => Sym::Unknown,
    }
}

fn subscript(container: Sym, key: Sym) -> Sym {
    let Sym::Table(keyed) = container else {
        return Sym::Unknown;
    };
    match key {
        Sym::Str(key) => keyed.file(&key).map_or(Sym::Unknown, |path| Sym::Text {
            files: Files::One(path),
            hole: None,
        }),
        Sym::Key {
            prefix,
            suffix,
            hole,
        } if prefix == keyed.key_prefix && suffix == keyed.key_suffix => Sym::Text {
            files: keyed.files,
            hole: Some(hole),
        },
        _ => Sym::Unknown,
    }
}

fn join(left: Sym, right: Sym) -> Sym {
    match (left, right) {
        (Sym::Path(dir), Sym::Str(part)) => Sym::Path(dir.join(part)),
        (Sym::Path(dir), Sym::Path(part)) if part.is_relative() => Sym::Path(dir.join(part)),
        (
            Sym::Path(dir),
            Sym::Key {
                prefix,
                suffix,
                hole,
            },
        ) if !suffix.contains('/') => {
            // `dir / f"sub/{name}.sql"`: the key fills the last part only.
            let (dir, prefix) = match prefix.rsplit_once('/') {
                Some((sub, rest)) => (dir.join(sub), rest.to_string()),
                None => (dir, prefix),
            };
            Sym::Paths {
                files: Files::Named {
                    dir,
                    prefix,
                    suffix,
                },
                hole,
            }
        }
        _ => Sym::Unknown,
    }
}

fn concat(left: Sym, right: Sym) -> Sym {
    match (left, right) {
        (Sym::Str(a), Sym::Str(b)) => Sym::Str(a + &b),
        (
            Sym::Key {
                prefix,
                suffix,
                hole,
            },
            Sym::Str(more),
        ) => Sym::Key {
            prefix,
            suffix: suffix + &more,
            hole,
        },
        (
            Sym::Str(more),
            Sym::Key {
                prefix,
                suffix,
                hole,
            },
        ) => Sym::Key {
            prefix: more + &prefix,
            suffix,
            hole,
        },
        _ => Sym::Unknown,
    }
}

// `dir.glob("q_*.sql")`: the files a loop over it visits, keyed by what the `*` matches.
fn glob(dir: PathBuf, pattern: &str) -> Sym {
    match pattern.split_once('*') {
        Some((prefix, suffix)) if !suffix.contains(['*', '/']) && !prefix.contains('/') => {
            Sym::Paths {
                files: Files::Named {
                    dir,
                    prefix: prefix.to_string(),
                    suffix: suffix.to_string(),
                },
                hole: GLOB_HOLE.to_string(),
            }
        }
        _ => Sym::Unknown,
    }
}

fn as_text(path: Sym) -> Sym {
    match path {
        Sym::Path(path) => Sym::Text {
            files: Files::One(path),
            hole: None,
        },
        Sym::Paths { files, hole } => Sym::Text {
            files,
            hole: Some(hole),
        },
        _ => Sym::Unknown,
    }
}

fn as_handle(path: Sym) -> Sym {
    match as_text(path) {
        Sym::Text { files, hole } => Sym::Handle { files, hole },
        _ => Sym::Unknown,
    }
}

fn dotted_of(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Name(n) => Some(n.id.to_string()),
        Expr::Attribute(a) => Some(format!("{}.{}", dotted_of(&a.value)?, a.attr)),
        _ => None,
    }
}

pub(super) fn dotted(attr: &ast::ExprAttribute) -> Option<String> {
    Some(format!("{}.{}", dotted_of(&attr.value)?, attr.attr))
}
