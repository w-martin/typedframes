use super::traced_sql::{check_project, errors_of};
use super::*;

const LOADER: &str = "from pathlib import Path\n\n\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";

// `app/main.py` loads `members.sql` (member_id, spend), validates it with `model` and then runs
// `reads`, the frame being `out`.
fn check_validated(model: &str, reads: &str) -> Vec<LintError> {
    let schema = format!(
        "import pandera.pandas as pa\nfrom pandera.typing import Series\n\n\nclass Members(pa.DataFrameModel):\n{model}"
    );
    let main = format!(
        "import pandas as pd\n\nfrom app.loader import load_sql\nfrom app.schema import Members\n\n\ndef load(conn):\n    df = pd.read_sql(load_sql(\"members\"), conn)\n    out = Members.validate(df)\n{reads}"
    );
    check_project(
        &[("app/loader.py", LOADER), ("app/schema.py", &schema)],
        &main,
    )
}

#[test]
fn test_should_keep_every_traced_column_through_a_non_strict_validation() {
    let errors = check_validated(
        "    member_id: Series[int]\n",
        "    return out[\"spend\"], out[\"spnd\"]\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
    assert!(
        errors_of(&errors, CODE_EXTRA_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_keep_only_declared_columns_through_a_filtering_validation() {
    let errors = check_validated(
        "    member_id: Series[int]\n\n    class Config:\n        strict = \"filter\"\n",
        "    return out[\"member_id\"], out[\"spend\"]\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spend"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_report_traced_columns_a_strict_schema_rejects() {
    let errors = check_validated(
        "    member_id: Series[int]\n\n    class Config:\n        strict = True\n",
        "    return out[\"member_id\"]\n",
    );

    let extra: Vec<&LintError> = errors
        .iter()
        .filter(|e| e.code == CODE_EXTRA_COLUMN)
        .collect();
    assert_eq!(extra.len(), 1, "errors: {errors:?}");
    assert!(extra[0].message.contains("{spend}"), "{}", extra[0].message);
}

#[test]
fn test_should_accept_traced_columns_a_strict_schema_matches_by_regex() {
    let errors = check_validated(
        "    member_id: Series[int]\n    amounts: Series[float] = pa.Field(alias=r\"sp.*\", regex=True)\n\n    class Config:\n        strict = True\n",
        "    return out[\"spend\"]\n",
    );

    assert!(
        errors_of(&errors, CODE_EXTRA_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_inherit_filtering_from_a_base_model() {
    let schema = "import pandera.pandas as pa\nfrom pandera.typing import Series\n\n\nclass Base(pa.DataFrameModel):\n    class Config:\n        strict = \"filter\"\n\n\nclass Members(Base):\n    member_id: Series[int]\n";
    let main = "import pandas as pd\n\nfrom app.loader import load_sql\nfrom app.schema import Members\n\n\ndef load(conn):\n    df = pd.read_sql(load_sql(\"members\"), conn)\n    out = Members.validate(df)\n    return out[\"spend\"]\n";

    let errors = check_project(
        &[("app/loader.py", LOADER), ("app/schema.py", schema)],
        main,
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spend"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_accept_a_traced_column_a_strict_schema_names_by_alias() {
    let errors = check_validated(
        "    member_id: Series[int]\n    amount: Series[float] = pa.Field(alias=\"spend\")\n\n    class Config:\n        strict = True\n",
        "    return out[\"spend\"]\n",
    );

    assert!(
        errors_of(&errors, CODE_EXTRA_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_keep_declared_columns_a_validation_may_add() {
    let errors = check_validated(
        "    member_id: Series[int]\n    score: Series[float] = pa.Field(default=0.0)\n\n    class Config:\n        add_missing_columns = True\n",
        "    return out[\"score\"], out[\"spnd\"]\n",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}
