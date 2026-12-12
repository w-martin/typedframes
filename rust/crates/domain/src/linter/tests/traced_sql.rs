use super::*;

const MEMBERS_SQL: &str = "SELECT member_id, spend FROM members";
const ORDERS_SQL: &str = "SELECT order_id, total FROM orders";
const LOADER: &str = "from pathlib import Path\n\n\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";

// A project of `files` (path, source) with `app/sql/members.sql` and `app/sql/orders.sql`; the
// errors of checking `app/main.py`, holding `main`.
pub(super) fn check_project(files: &[(&str, &str)], main: &str) -> Vec<LintError> {
    check_project_from(files, main, "")
}

// As `check_project`, the project indexed from its folder `indexed` alone.
pub(super) fn check_project_from(
    files: &[(&str, &str)],
    main: &str,
    indexed: &str,
) -> Vec<LintError> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("pyproject.toml"), "").unwrap();
    fs::create_dir_all(root.join("app/sql")).unwrap();
    fs::write(root.join("app/__init__.py"), "").unwrap();
    fs::write(root.join("app/sql/members.sql"), MEMBERS_SQL).unwrap();
    fs::write(root.join("app/sql/orders.sql"), ORDERS_SQL).unwrap();
    for (path, source) in files {
        let path = root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, source).unwrap();
    }
    let main_path = root.join("app/main.py");
    fs::write(&main_path, main).unwrap();

    let index = Arc::new(build_index_internal(&root.join(indexed)));
    let mut linter = Linter::new();
    linter.fs = Arc::new(OsFiles).into();
    linter.with_context(root.to_path_buf(), &LinterConfig::EMPTY);
    linter.load_cross_file_symbols(&index, main, &main_path, root);
    linter.project_index = Some(index);
    linter.check_file_internal(main, &main_path).unwrap()
}

// `app/main.py` reads `query` with `pd.read_sql` and uses a misspelt column.
fn check_reading(files: &[(&str, &str)], imports: &str, query: &str) -> Vec<LintError> {
    let main = format!(
        "import pandas as pd\n{imports}\n\n\ndef load(conn):\n    df = pd.read_sql({query}, conn)\n    return df[\"member_id\"], df[\"spnd\"]\n"
    );
    check_project(files, &main)
}

fn unknown_columns(errors: &[LintError]) -> Vec<String> {
    errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .map(|e| e.message.split('\'').nth(1).unwrap_or_default().to_string())
        .collect()
}

fn assert_spnd_unknown(errors: &[LintError]) {
    let unknown: Vec<&LintError> = errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .collect();
    assert_eq!(unknown.len(), 1, "errors: {errors:?}");
    assert!(
        unknown[0].message.contains("'spnd'"),
        "{}",
        unknown[0].message
    );
}

#[test]
fn test_should_read_the_sql_of_a_constant_another_module_reads_from_a_file() {
    let queries = "from pathlib import Path\n\nMEMBERS_SQL = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_of_a_package_resource() {
    let queries = "from importlib.resources import files\n\nMEMBERS_SQL = files(\"app\").joinpath(\"sql/members.sql\").read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_an_object_scanning_a_folder_names_by_attribute() {
    let queries = "from pathlib import Path\n\n\nclass Queries:\n    def __init__(self):\n        for f in (Path(__file__).parent / \"sql\").glob(\"*.sql\"):\n            setattr(self, f.stem, f.read_text())\n\n\nqueries = Queries()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import queries",
        "queries.members",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_a_dict_built_from_a_folder_names_by_key() {
    let queries = "from pathlib import Path\n\nQUERIES = {p.stem: p.read_text() for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\")}\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import QUERIES",
        "QUERIES[\"members\"]",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_a_class_getattr_names() {
    let queries = "from pathlib import Path\n\nSQL_DIR = Path(__file__).parent / \"sql\"\n\n\nclass Queries:\n    def __getattr__(self, name):\n        return (SQL_DIR / f\"{name}.sql\").read_text()\n\n\nqueries = Queries()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import queries",
        "queries.members",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_a_module_getattr_names() {
    let queries = "from pathlib import Path\n\n\ndef __getattr__(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app import queries",
        "queries.members",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_of_a_generated_query_object() {
    let base = "from dataclasses import dataclass\nfrom pathlib import Path\n\nSQL_DIR = Path(__file__).parent / \"sql\"\n\n\n@dataclass(frozen=True)\nclass Query:\n    name: str\n\n    @property\n    def sql(self) -> str:\n        return (SQL_DIR / f\"{self.name}.sql\").read_text()\n";
    let generated = "from app.base import Query\n\nmembers = Query(\"members\")\n";

    let errors = check_reading(
        &[("app/base.py", base), ("app/queries.py", generated)],
        "from app import queries",
        "queries.members.sql",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_a_loader_function_is_given_the_name_of() {
    let queries = "from functools import cache\nfrom pathlib import Path\n\n\n@cache\ndef load_sql(name: str) -> str:\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_an_enum_member_names() {
    let queries = "from enum import Enum\nfrom pathlib import Path\n\n\nclass Query(Enum):\n    MEMBERS = \"members.sql\"\n\n    def text(self) -> str:\n        return (Path(__file__).parent / \"sql\" / self.value).read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import Query",
        "Query.MEMBERS.text()",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_read_the_sql_of_a_jinja_template() {
    let queries = "from pathlib import Path\n\nfrom jinja2 import Environment, FileSystemLoader\n\nenv = Environment(loader=FileSystemLoader(Path(__file__).parent / \"sql\"))\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import env",
        "env.get_template(\"members.sql\").render(day=1)",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_follow_a_package_reexport_to_the_sql() {
    let queries = "from pathlib import Path\n\nMEMBERS_SQL = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n";

    let errors = check_reading(
        &[
            (
                "app/db/queries.py",
                queries.replace("parent /", "parent.parent /").as_str(),
            ),
            ("app/db/__init__.py", "from .queries import MEMBERS_SQL\n"),
        ],
        "from app.db import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_not_read_a_file_a_loader_names_differently_on_each_branch() {
    let queries = "from pathlib import Path\n\n\ndef load_sql(name, old=False):\n    path = Path(__file__).parent / \"sql\" / f\"{name}.sql\"\n    if old:\n        path = Path(__file__).parent / \"old.sql\"\n    return path.read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_module_imported_whole_to_the_sql() {
    let queries = "from pathlib import Path\n\nMEMBERS_SQL = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n";

    let aliased = check_reading(
        &[("app/queries.py", queries)],
        "import app.queries as q",
        "q.MEMBERS_SQL",
    );
    let dotted = check_reading(
        &[("app/queries.py", queries)],
        "import app.queries",
        "app.queries.MEMBERS_SQL",
    );

    assert_spnd_unknown(&aliased);
    assert_spnd_unknown(&dotted);
}

#[test]
fn test_should_read_the_sql_a_local_name_is_bound_to() {
    let queries = "from pathlib import Path\n\n\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";

    let errors = check_reading(
        &[("app/queries.py", queries)],
        "from app.queries import load_sql\n\nMEMBERS = load_sql(\"members\")",
        "MEMBERS",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_follow_a_constant_another_module_binds_to_a_query() {
    let shared = "from app.queries import load_sql\n\nMEMBERS = load_sql(\"members\")\n";

    let errors = check_reading(
        &[("app/queries.py", LOADER), ("app/shared.py", shared)],
        "from app.shared import MEMBERS",
        "MEMBERS",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_follow_a_function_forwarding_its_argument_to_a_loader() {
    let shared =
        "from app.queries import load_sql\n\n\ndef sql_for(name):\n    return load_sql(name)\n";

    let errors = check_reading(
        &[("app/queries.py", LOADER), ("app/shared.py", shared)],
        "from app.shared import sql_for",
        "sql_for(\"members\")",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_follow_each_function_s_own_local_of_a_reused_name() {
    let main = "import pandas as pd\nfrom app.queries import load_sql\n\n\ndef members(conn):\n    sql = load_sql(\"members\")\n    df = pd.read_sql(sql, conn)\n    return df[\"spnd\"]\n\n\ndef orders(conn):\n    sql = load_sql(\"orders\")\n    df = pd.read_sql(sql, conn)\n    return df[\"totl\"]\n";

    let errors = check_project(&[("app/queries.py", LOADER)], main);

    assert_eq!(
        unknown_columns(&errors),
        ["spnd", "totl"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_field_set_from_a_query() {
    let main = "import pandas as pd\nfrom app.queries import load_sql\n\n\nclass Job:\n    def __init__(self, conn):\n        self.conn = conn\n        self.sql = load_sql(\"members\")\n\n    def run(self):\n        df = pd.read_sql(self.sql, self.conn)\n        return df[\"spnd\"]\n";

    let errors = check_project(&[("app/queries.py", LOADER)], main);

    assert_eq!(unknown_columns(&errors), ["spnd"], "errors: {errors:?}");
}

#[test]
fn test_should_follow_a_field_of_an_object_another_module_builds() {
    let jobs = "from app.queries import load_sql\n\n\nclass Job:\n    def __init__(self):\n        self.sql = load_sql(\"members\")\n";

    let errors = check_reading(
        &[("app/queries.py", LOADER), ("app/jobs.py", jobs)],
        "from app.jobs import Job",
        "Job().sql",
    );

    assert_spnd_unknown(&errors);
}

#[test]
fn test_should_not_read_a_local_bound_to_different_queries_or_by_a_loop() {
    let main = "import pandas as pd\nfrom app.queries import load_sql\n\n\ndef either(conn, late):\n    sql = load_sql(\"members\")\n    if late:\n        sql = load_sql(\"orders\")\n    df = pd.read_sql(sql, conn)\n    return df[\"spnd\"]\n\n\ndef looped(conn):\n    for sql in [load_sql(\"members\")]:\n        df = pd.read_sql(sql, conn)\n        print(df[\"spnd\"])\n";

    let errors = check_project(&[("app/queries.py", LOADER)], main);

    assert!(unknown_columns(&errors).is_empty(), "errors: {errors:?}");
}

#[test]
fn test_should_not_read_a_module_query_a_parameter_shadows() {
    let shared = "from app.queries import load_sql\n\nMEMBERS = load_sql(\"members\")\n";
    let main = "import pandas as pd\nfrom app.shared import MEMBERS\n\n\ndef load(conn, MEMBERS):\n    df = pd.read_sql(MEMBERS, conn)\n    return df[\"spnd\"]\n";

    let errors = check_project(
        &[("app/queries.py", LOADER), ("app/shared.py", shared)],
        main,
    );

    assert!(unknown_columns(&errors).is_empty(), "errors: {errors:?}");
}

pub(super) const QUERIES: &str = "from dataclasses import dataclass\nfrom pathlib import Path\n\n\n@dataclass(frozen=True)\nclass Query:\n    name: str\n\n    @property\n    def sql(self) -> str:\n        return (Path(__file__).parent / \"sql\" / f\"{self.name}.sql\").read_text()\n\n\nmembers = Query(\"members\")\n";

const MEMBER_FRAME: &str = "from dataclasses import dataclass\n\nimport pandas as pd\n\n\n@dataclass\nclass MemberFrame:\n    frame: pd.DataFrame\n";

// `app/main.py` loads through a repository from a package outside the project, then `rest`.
fn check_unseen_repository(rest: &str) -> Vec<LintError> {
    let main = format!(
        "import pandas as pd\nfrom company_db import QueryDto, SnowflakeRepository\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\n{rest}"
    );
    check_project(
        &[("app/queries.py", QUERIES), ("app/model.py", MEMBER_FRAME)],
        &main,
    )
}

pub(super) fn errors_of(errors: &[LintError], code: &str) -> Vec<String> {
    errors
        .iter()
        .filter(|e| e.code == code)
        .map(|e| e.message.split('\'').nth(1).unwrap_or_default().to_string())
        .collect()
}

#[test]
fn test_should_take_a_query_result_stored_in_a_frame_field_as_a_frame() {
    let errors = check_unseen_repository(
        "def load(repo: SnowflakeRepository) -> MemberFrame:\n    df = repo.get(QueryDto(sql=queries.members.sql, params={\"day\": 1}))\n    print(df[\"spnd\"])\n    return MemberFrame(frame=df)\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_take_a_query_result_passed_to_a_frame_parameter_as_a_frame() {
    let errors = check_unseen_repository(
        "def score(frame: pd.DataFrame) -> None:\n    print(len(frame))\n\n\ndef load(repo):\n    df = repo.get(QueryDto(sql=queries.members.sql))\n    print(df[\"spnd\"])\n    score(df)\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_take_a_query_result_kept_in_a_frame_attribute_as_a_frame() {
    let errors = check_unseen_repository(
        "class Loader:\n    frame: pd.DataFrame\n\n    def __init__(self, repo):\n        self.repo = repo\n\n    def load(self):\n        df = self.repo.get(QueryDto(sql=queries.members.sql))\n        print(df[\"spnd\"])\n        self.frame = df\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_only_warn_of_a_query_result_nothing_shows_is_a_frame() {
    let errors = check_unseen_repository(
        "def load(repo):\n    df = repo.get(QueryDto(sql=queries.members.sql))\n    return df[\"spnd\"]\n",
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}
