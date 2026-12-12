use super::traced_sql::{check_project, QUERIES};
use super::*;

fn untracked(errors: &[LintError]) -> Vec<&LintError> {
    errors
        .iter()
        .filter(|e| e.code == CODE_UNTRACKED_DATAFRAME)
        .collect()
}

#[test]
fn test_should_name_the_parameter_a_read_sql_query_comes_from() {
    let main = "import pandas as pd\n\n\ndef load(conn, query):\n    df = pd.read_sql(query, conn)\n    return df[\"spend\"]\n";

    let errors = check_project(&[], main);

    let found = untracked(&errors);
    assert_eq!(found.len(), 1, "errors: {errors:?}");
    assert!(
        found[0].message.contains("`query` is a parameter")
            && found[0].message.contains("app/main.py:5"),
        "{}",
        found[0].message
    );
}

#[test]
fn test_should_keep_the_select_star_hint_when_the_sql_text_is_known() {
    let main = "import pandas as pd\n\n\ndef load(conn):\n    df = pd.read_sql(\"SELECT * FROM members\", conn)\n    return df[\"spend\"]\n";

    let errors = check_project(&[], main);

    let found = untracked(&errors);
    assert_eq!(found.len(), 1, "errors: {errors:?}");
    assert!(
        found[0].message.contains("SELECT *"),
        "{}",
        found[0].message
    );
}

#[test]
fn test_should_count_an_unseen_repository_load_of_untraced_sql_used_as_a_frame() {
    let main = "from company_db import QueryDto\n\n\ndef load(repo, query):\n    df = repo.get(QueryDto(sql=query))\n    return df.merge(df)\n";

    let errors = check_project(&[], main);

    let found = untracked(&errors);
    assert_eq!(found.len(), 1, "errors: {errors:?}");
    assert!(
        found[0].message.contains("`query` is a parameter"),
        "{}",
        found[0].message
    );
}

#[test]
fn test_should_leave_an_unseen_repository_load_nothing_shows_is_a_frame() {
    let main = "from company_db import QueryDto\n\n\ndef load(repo, query):\n    rows = repo.get(QueryDto(sql=query))\n    return rows[\"spend\"]\n";

    let errors = check_project(&[], main);

    assert!(untracked(&errors).is_empty(), "errors: {errors:?}");
}

#[test]
fn test_should_name_the_attribute_a_query_accessor_does_not_have() {
    let main = "from company_db import QueryDto\n\nfrom app import queries\n\n\ndef load(repo):\n    df = repo.get(QueryDto(sql=queries.missing.sql))\n    return df.merge(df)\n";

    let errors = check_project(&[("app/queries.py", QUERIES)], main);

    let found = untracked(&errors);
    assert_eq!(found.len(), 1, "errors: {errors:?}");
    assert!(
        found[0].message.contains("`.missing`"),
        "{}",
        found[0].message
    );
}

#[test]
fn test_should_name_the_break_when_a_column_of_an_annotated_repository_load_is_unverifiable() {
    let main = "import pandas as pd\nfrom company_db import QueryDto\n\n\nclass Repo:\n    def get(self, dto) -> pd.DataFrame: ...\n\n\ndef load(repo: Repo, query):\n    df = repo.get(QueryDto(sql=query))\n    return df[\"spend\"]\n";

    let errors = check_project(&[], main);

    let found: Vec<&LintError> = errors
        .iter()
        .filter(|e| e.code == CODE_UNVERIFIABLE_COLUMN)
        .collect();
    assert_eq!(found.len(), 1, "errors: {errors:?}");
    assert!(
        found[0].message.contains("`query` is a parameter"),
        "{}",
        found[0].message
    );
}
