use super::traced_sql::{check_project, errors_of, QUERIES};
use super::*;

pub(super) const DATACLASS: &str = "from dataclasses import dataclass\n\nimport pandas as pd\n\n\n@dataclass\nclass MemberFrame:\n    name: str\n    frame: pd.DataFrame\n";

const INIT_CLASS: &str = "import pandas as pd\n\n\nclass MemberFrame:\n    def __init__(self, name: str, frame: pd.DataFrame):\n        self.name = name\n        self.frame = frame\n";

const DECLARED: &str = "from dataclasses import dataclass\nfrom typing import Annotated\n\nimport pandas as pd\nfrom typedframes import BaseSchema, Column\n\n\nclass MemberSchema(BaseSchema):\n    member_id = Column(type=int)\n\n\n@dataclass\nclass MemberFrame:\n    frame: Annotated[pd.DataFrame, MemberSchema]\n";

const READER: &str = "from app.model import MemberFrame\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"member_id\"], members.frame[\"spend\"], members.frame[\"spnd\"]\n";

// `app/load.py` stores into `MemberFrame` (from `model`) as `body` says; `app/main.py` reads
// `member_id`, `spend` and `spnd` off a `MemberFrame`'s frame.
pub(super) fn check_stored(model: &str, body: &str) -> Vec<LintError> {
    let load = format!(
        "import pandas as pd\nfrom company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\n{body}"
    );
    check_project(
        &[
            ("app/queries.py", QUERIES),
            ("app/model.py", model),
            ("app/load.py", &load),
        ],
        READER,
    )
}

pub(super) const QUERY: &str = "repo.get(QueryDto(sql=queries.members.sql))";

#[test]
fn test_should_give_a_dataclass_field_the_columns_of_the_query_stored_in_it() {
    let errors = check_stored(
        DATACLASS,
        &format!(
            "def load(repo):\n    df = {QUERY}\n    return MemberFrame(name=\"m\", frame=df)\n"
        ),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_query_passed_by_position() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_query_through_the_init_parameter_that_sets_the_field() {
    let errors = check_stored(
        INIT_CLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", frame={QUERY})\n"),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_column_added_through_the_field() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    members.frame[\"spnd\"] = 0\n    return members\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_check_a_field_once_a_store_into_it_is_not_a_query() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other():\n    return MemberFrame(\"o\", pd.read_parquet(\"x.parquet\"))\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_check_a_field_changed_in_place() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    members.frame.drop(columns=[\"spend\"], inplace=True)\n    return members\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_ignore_stores_into_another_class_with_a_field_of_the_same_name() {
    let model = format!("{DATACLASS}\n\n@dataclass\nclass Other:\n    frame: pd.DataFrame\n");
    let errors = check_stored(
        &model,
        &format!("from app.model import Other\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY}), Other(pd.read_parquet(\"x.parquet\"))\n"),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_check_a_declared_field_against_the_query_stored_in_it() {
    let errors = check_stored(
        DECLARED,
        &format!("def load(repo):\n    return MemberFrame(frame={QUERY})\n"),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_name_the_store_that_stops_a_declared_field_being_checked() {
    let errors = check_stored(
        DECLARED,
        "def load():\n    return MemberFrame(frame=pd.read_parquet(\"x.parquet\"))\n",
    );

    let unverifiable: Vec<&LintError> = errors
        .iter()
        .filter(|e| e.code == CODE_UNVERIFIABLE_COLUMN)
        .collect();
    assert_eq!(unverifiable.len(), 1, "errors: {errors:?}");
    assert!(
        unverifiable[0].message.contains("app/load.py:9"),
        "{}",
        unverifiable[0].message
    );
    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_store_through_a_query_accessor_beside_the_imported_module() {
    let accessors = "from pathlib import Path\n\n\nclass Queries:\n    def __init__(self) -> None:\n        for path in Path(__file__).parent.glob(\"*.sql\"):\n            setattr(self, path.stem, path)\n\n\nqueries = Queries()\n";
    let load = "from company_db import QueryDto\n\nfrom app.model import MemberFrame\nfrom app.sql import queries\n\n\ndef load(repo):\n    return MemberFrame(\"m\", repo.get(QueryDto(sql=queries.members.sql)))\n";

    let errors = check_project(
        &[
            ("app/sql/__init__.py", accessors),
            ("app/model.py", DATACLASS),
            ("app/load.py", load),
        ],
        READER,
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}
