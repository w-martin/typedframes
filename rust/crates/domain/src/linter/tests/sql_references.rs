use super::*;

const QUERIES_MODULE: &str = "from pathlib import Path\n\n\nclass Queries:\n    def __init__(self):\n        for f in Path(__file__).parent.glob(\"*.sql\"):\n            setattr(self, f.stem, f.read_text())\n\n\nquery = Queries()\n";

const PORT_MODULE: &str = "from typing import Protocol\n\nimport pandas as pd\n\n\nclass Repository(Protocol):\n    def get(self, sql) -> pd.DataFrame: ...\n";

// A project with a query accessor package beside its `.sql` files, a repository port, and
// `main.py` holding `main_source`; the errors of checking `main.py` with the index.
fn check_with_queries(sql: &str, main_source: &str) -> Vec<LintError> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("pyproject.toml"), "").unwrap();
    fs::create_dir_all(root.join("app/queries")).unwrap();
    fs::write(root.join("app/__init__.py"), "").unwrap();
    fs::write(root.join("app/queries/__init__.py"), QUERIES_MODULE).unwrap();
    fs::write(root.join("app/queries/members.sql"), sql).unwrap();
    fs::write(root.join("app/ports.py"), PORT_MODULE).unwrap();
    fs::write(root.join("main.py"), main_source).unwrap();

    let index = build_index_internal(root);
    let mut linter = Linter::new();
    linter.fs = Arc::new(OsFiles).into();
    linter.with_context(root.to_path_buf(), &LinterConfig::EMPTY);
    let main_path = root.join("main.py");
    linter.load_cross_file_symbols(&index, main_source, &main_path, root);
    linter.check_file_internal(main_source, &main_path).unwrap()
}

#[test]
fn test_should_take_the_columns_of_the_sql_file_an_injected_repository_is_handed() {
    // arrange
    let main = "from app.ports import Repository\nfrom app.queries import query\n\n\nclass Job:\n    def __init__(self, repo: Repository):\n        self.repo = repo\n\n    def run(self):\n        df = self.repo.get(query.members)\n        return df[\"member_id\"], df[\"spnd\"]\n";

    // act
    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    // assert
    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].code, CODE_UNKNOWN_COLUMN);
    assert!(
        errors[0].message.contains("'spnd'"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_follow_a_sql_reference_through_a_parameter_and_a_wrapping_dto() {
    let main = "from app.ports import Repository\nfrom app.queries import query\n\n\ndef run(repo: Repository):\n    df = repo.get(QueryDTO(sql=query.members))\n    return df[\"membr_id\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert!(
        errors[0].message.contains("'membr_id'"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_read_a_query_accessor_passed_straight_to_read_sql() {
    let main = "import pandas as pd\nfrom app.queries import query\n\n\ndef run(conn):\n    df = pd.read_sql(query.members, conn)\n    return df[\"spnd\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert!(
        errors[0].message.contains("'spnd'"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_parse_a_template_around_a_literal_select_list() {
    let main = "import pandas as pd\nfrom app.queries import query\n\n\ndef run(conn):\n    df = pd.read_sql(query.members, conn)\n    return df[\"spnd\"]\n";
    let sql = "SELECT m.member_id, m.spend\nFROM {{ schema }}.members m\nWHERE m.month >= '{{ start }}' {% if limit %}LIMIT {limit}{% endif %}\n";

    let errors = check_with_queries(sql, main);

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert!(
        errors[0].message.contains("'spnd'"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_not_guess_columns_a_template_fills_in() {
    let main = "import pandas as pd\nfrom app.queries import query\n\n\ndef run(conn):\n    df = pd.read_sql(query.members, conn)\n    return df[\"anything\"]\n";

    let errors = check_with_queries("SELECT {{ columns }} FROM members", main);

    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_leave_a_call_not_known_to_return_a_frame_alone() {
    let main = "from app.queries import query\n\n\ndef run(cursor):\n    rows = cursor.execute(query.members)\n    return rows[\"anything\"]\n";

    let errors = check_with_queries("SELECT member_id FROM members", main);

    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_read_a_sql_path_literal_handed_to_a_repository() {
    let main = "from app.ports import Repository\n\n\ndef run(repo: Repository):\n    df = repo.get(\"app/queries/members.sql\")\n    return df[\"spnd\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert!(
        errors[0].message.contains("'spnd'"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_read_the_sql_attribute_of_a_query_accessor() {
    let main = "from app.ports import Repository\nfrom app.queries import query\n\n\ndef run(repo: Repository):\n    df = repo.get(Request(sql=query.members.sql, params={}))\n    return df[\"spnd\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert_eq!(codes_of(&errors), [("unknown-column", 7)], "{errors:#?}");
}

#[test]
fn test_should_take_the_sql_columns_of_a_repository_it_cannot_see() {
    for load in [
        "def run(repo: Warehouse):\n    df = repo.get(Dto(sql=query.members.sql))\n",
        "def run(repo):\n    df = repo.get(query.members)\n",
        "def run():\n    df = Warehouse().get(query.members)\n",
    ] {
        let main = format!(
            "from unseen import Dto, Warehouse\nfrom app.queries import query\n\n\n{load}    print(df[[\"member_id\", \"SPEND\"]])\n    return df[\"spnd\"]\n"
        );

        let errors = check_with_queries("SELECT member_id, spend FROM members", &main);

        assert_eq!(
            codes_of(&errors),
            [("unknown-column", 8)],
            "{load}: {errors:#?}"
        );
    }
}

#[test]
fn test_should_not_take_a_rendered_template_or_a_cursor_for_a_frame() {
    let main = "from jinja2 import Environment\nfrom app.queries import query\n\n\ndef run(env: Environment, cursor: Cursor):\n    template = env.from_string(query.members)\n    rows = cursor.execute(query.members)\n    return template.render(), rows[\"anything\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert!(errors.is_empty(), "{errors:#?}");
}

#[test]
fn test_should_not_take_an_unseen_result_for_a_frame_without_evidence() {
    for body in [
        "def run(client: Client):\n    resp = client.submit(query.members)\n    return resp[\"member_id\"], resp[\"rows\"]\n",
        "def run(repo: Client):\n    df = repo.join(query.members, query.members)\n    return df[[\"member_id\", \"other\"]]\n",
        "def run(client):\n    resp = client.start_query(QueryString=query.members)\n    return resp[\"QueryId\"]\n",
        "def run(client: Client):\n    resp = client.start_query(QueryString=query.members)\n    return resp[\"QueryId\"]\n",
        "class Store:\n    def get(self, sql) -> dict: ...\n\n\ndef run():\n    store = Store()\n    row = store.get(query.members)\n    return row[\"member_id\"], row[\"status\"]\n",
    ] {
        let main = format!("from unseen import Client\nfrom app.queries import query\n\n\n{body}");

        let errors = check_with_queries("SELECT member_id, spend FROM members", &main);

        assert!(errors.is_empty(), "{body}: {errors:#?}");
    }
}

#[test]
fn test_should_forget_the_columns_of_an_unseen_load_after_a_merge() {
    let main = "from unseen import Warehouse\nfrom app.queries import query\n\n\ndef run(repo: Warehouse, regions):\n    df = repo.get(query.members)\n    df = df.merge(regions, on=\"member_id\")\n    return df[\"region\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert!(errors.is_empty(), "{errors:#?}");
}

#[test]
fn test_should_only_warn_of_a_near_miss_when_a_result_is_just_read_by_key() {
    let main = "from unseen import Warehouse\nfrom app.queries import query\n\n\ndef run(repo: Warehouse):\n    df = repo.get(query.members)\n    return df[\"member_id\"], df[\"spnd\"]\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert_eq!(
        codes_of(&errors),
        [("likely-column-typo", 7)],
        "{errors:#?}"
    );
}

#[test]
fn test_should_not_judge_a_result_by_what_its_name_holds_later() {
    let main = "import pandas as pd\nfrom app.queries import query\n\n\ndef run(client) -> pd.DataFrame:\n    result = client.fetch(query.members)\n    if result[\"state\"] == \"FAILED\":\n        raise RuntimeError(result[\"error\"])\n    result = pd.DataFrame(result[\"rows\"])\n    return result\n";

    let errors = check_with_queries("SELECT member_id, spend FROM members", main);

    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "{errors:#?}"
    );
}
