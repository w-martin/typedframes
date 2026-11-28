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
