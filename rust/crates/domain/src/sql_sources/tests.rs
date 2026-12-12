use super::*;
use ruff_python_parser::parse_module;

const MODULE: &str = "/p/app/queries.py";

fn exports(source: &str) -> SqlExports {
    let module = parse_module(source).unwrap().into_syntax();
    export_sql(&module, source, Path::new(MODULE))
}

fn sql(name: &str) -> PathBuf {
    PathBuf::from(format!("/p/app/sql/{name}.sql"))
}

fn keyed_file(name: &SqlName, key: &str) -> Option<PathBuf> {
    match name {
        SqlName::Keyed(keyed) => keyed.file(key),
        _ => None,
    }
}

#[test]
fn constant_read_beside_the_module() {
    let out = exports(
        "from pathlib import Path\n\
         MEMBERS = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n",
    );
    assert_eq!(out.names["MEMBERS"], SqlName::Text(sql("members")));
}

#[test]
fn constant_read_through_a_folder_constant_and_open() {
    let out = exports(
        "import os\n\
         DIR = os.path.join(os.path.dirname(__file__), \"sql\")\n\
         with open(os.path.join(DIR, \"members.sql\")) as f:\n    MEMBERS = f.read()\n",
    );
    assert_eq!(out.names["MEMBERS"], SqlName::Text(sql("members")));
}

#[test]
fn package_resources() {
    let out = exports(
        "from importlib.resources import files\n\
         MEMBERS = files(\"app\").joinpath(\"sql/members.sql\").read_text()\n",
    );
    assert_eq!(out.names["MEMBERS"], SqlName::Text(sql("members")));
}

#[test]
fn dict_comprehension_over_a_folder() {
    let out = exports(
        "from pathlib import Path\n\
         Q = {p.stem: p.read_text() for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\")}\n",
    );
    assert_eq!(keyed_file(&out.names["Q"], "members"), Some(sql("members")));
}

#[test]
fn dict_filled_by_a_loop_keeps_the_file_name_keys() {
    let out = exports(
        "from pathlib import Path\n\
         Q = {}\n\
         for p in (Path(__file__).parent / \"sql\").glob(\"q_*.sql\"):\n    Q[p.name] = p.read_text()\n",
    );
    assert_eq!(
        keyed_file(&out.names["Q"], "q_members.sql"),
        Some(PathBuf::from("/p/app/sql/q_members.sql"))
    );
    assert_eq!(keyed_file(&out.names["Q"], "members"), None);
}

#[test]
fn globals_filled_by_a_loop() {
    let out = exports(
        "from pathlib import Path\n\
         for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\"):\n    globals()[p.stem] = p.read_text()\n",
    );
    assert_eq!(
        out.by_attribute.unwrap().file("members"),
        Some(sql("members"))
    );
}

#[test]
fn loader_function_and_module_getattr() {
    let out = exports(
        "from pathlib import Path\n\
         DIR = Path(__file__).parent / \"sql\"\n\
         def load_sql(name: str) -> str:\n    return (DIR / f\"{name}.sql\").read_text()\n\
         def __getattr__(name):\n    return (DIR / (name + \".sql\")).read_text()\n",
    );
    let SqlName::Loader { files, param } = &out.names["load_sql"] else {
        panic!("{:?}", out.names);
    };
    assert_eq!(files.named("members"), Some(sql("members")));
    assert_eq!(param, &Some((0, "name".to_string())));
    assert_eq!(
        out.by_attribute.unwrap().file("members"),
        Some(sql("members"))
    );
}

#[test]
fn loader_whose_branches_disagree_is_not_one() {
    let out = exports(
        "from pathlib import Path\n\
         def load(name, old):\n    p = Path(\"sql\") / f\"{name}.sql\"\n    if old:\n        p = Path(\"old.sql\")\n    return p.read_text()\n",
    );
    assert!(!out.names.contains_key("load"));
}

#[test]
fn folder_scanning_object() {
    let out = exports(
        "from pathlib import Path\n\
         class Queries:\n    def __init__(self):\n        for f in (Path(__file__).parent / \"sql\").glob(\"*.sql\"):\n            setattr(self, f.stem, f.read_text())\n\
         queries = Queries()\n",
    );
    let keyed = out.classes["Queries"].by_attribute.clone().unwrap();
    assert_eq!(keyed.file("members"), Some(sql("members")));
    assert!(matches!(&out.names["queries"], SqlName::Ref(r) if r.text == "Queries()"));
}

#[test]
fn class_getattr_through_a_table_field() {
    let out = exports(
        "from pathlib import Path\n\
         class Queries:\n    def __init__(self, folder=Path(__file__).parent / \"sql\"):\n        self._q = {p.stem: p.read_text() for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\")}\n    def __getattr__(self, name):\n        return self._q[name]\n",
    );
    let keyed = out.classes["Queries"].by_attribute.clone().unwrap();
    assert_eq!(keyed.file("members"), Some(sql("members")));
}

#[test]
fn query_object_reading_its_named_file() {
    let out = exports(
        "from dataclasses import dataclass\nfrom pathlib import Path\n\
         SQL_DIR = Path(__file__).parent / \"sql\"\n\
         @dataclass(frozen=True)\nclass Query:\n    name: str\n    @property\n    def sql(self) -> str:\n        return (SQL_DIR / f\"{self.name}.sql\").read_text()\n\
         members = Query(\"members\")\n",
    );
    let class = &out.classes["Query"];
    assert_eq!(class.params, vec!["name"]);
    let member = &class.members["sql"];
    assert!(!member.called);
    assert_eq!(member.hole.as_deref(), Some("name"));
    assert_eq!(member.files.named("members"), Some(sql("members")));
}

#[test]
fn enum_of_file_names() {
    let out = exports(
        "from enum import Enum\nfrom pathlib import Path\n\
         class Query(Enum):\n    MEMBERS = \"members.sql\"\n    def text(self) -> str:\n        return (Path(__file__).parent / \"sql\" / self.value).read_text()\n",
    );
    let class = &out.classes["Query"];
    assert_eq!(
        class.enum_members.as_ref().unwrap()["MEMBERS"],
        "members.sql"
    );
    let member = &class.members["text"];
    assert!(member.called);
    assert_eq!(member.hole.as_deref(), Some(ENUM_VALUE));
}

#[test]
fn jinja_environment() {
    let out = exports(
        "from pathlib import Path\nfrom jinja2 import Environment, FileSystemLoader\n\
         env = Environment(loader=FileSystemLoader(Path(__file__).parent / \"sql\"))\n",
    );
    assert_eq!(
        out.names["env"],
        SqlName::Templates(PathBuf::from("/p/app/sql"))
    );
}

#[test]
fn records_imports_for_following_them() {
    let out = exports("from .base import Query as Q\nfrom pathlib import Path\nX = \"a.sql\"\n");
    assert_eq!(
        out.imports["Q"],
        (1, "base".to_string(), "Query".to_string())
    );
}

#[test]
fn only_modules_reading_files_are_summarised_in_full() {
    assert!(may_read_files("x = p.read_text()"));
    assert!(!may_read_files("import pandas"));
}

#[test]
fn records_references_through_other_modules() {
    let out = exports(
        "from app.queries import queries, load_sql\n\
         MEMBERS = queries.members.sql\n\
         def members_sql(day):\n    return load_sql(\"members\")\n\
         def passthrough(x):\n    return x.values\n\
         class Job:\n    def __init__(self, conn):\n        self.conn = conn\n        self.sql = queries.members.sql\n    @property\n    def text(self):\n        return self.sql\n",
    );
    assert!(
        matches!(&out.names["MEMBERS"], SqlName::Ref(r) if r.text == "queries.members.sql" && !r.function)
    );
    assert!(
        matches!(&out.names["members_sql"], SqlName::Ref(r) if r.function && r.params == ["day"])
    );
    assert!(!out.names.contains_key("passthrough"));
    let job = &out.classes["Job"];
    assert_eq!(job.fields.keys().collect::<Vec<_>>(), ["sql"]);
    assert_eq!(job.returns["text"].0.text, "self.sql");
    assert!(!job.returns["text"].1);
}

#[test]
fn does_not_record_a_name_bound_twice() {
    let out = exports("import a\nX = a.b\nif a.c:\n    X = a.d\n");
    assert!(!out.names.contains_key("X"));
}
