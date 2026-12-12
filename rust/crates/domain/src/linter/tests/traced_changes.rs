//! Stores into a frame field, and SQL names, changed in ways the trace must not miss.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::{check_project, errors_of};
use super::*;

#[test]
fn test_should_count_a_store_a_classmethod_makes_through_cls() {
    let errors = check_stored(
        &format!(
            "{DATACLASS}\n    @classmethod\n    def of(cls, df):\n        return cls(\"m\", df)\n"
        ),
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_change_a_subclass_makes_to_the_field() {
    let errors = check_stored(
        &format!("{DATACLASS}\n\nclass Tiered(MemberFrame):\n    def add_tier(self):\n        self.frame.insert(0, \"tier\", 1)\n"),
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_follow_a_query_stored_through_a_subclass() {
    let errors = check_stored(
        &format!("{DATACLASS}\n\nclass Tiered(MemberFrame):\n    pass\n"),
        &format!("from app.model import Tiered\n\n\ndef load(repo):\n    return Tiered(name=\"m\", frame={QUERY})\n"),
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_store_made_by_dataclasses_replace() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other(m: MemberFrame, df):\n    return dataclasses.replace(m, frame=df)\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_store_made_by_setattr() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other(m: MemberFrame, df):\n    setattr(m, \"frame\", df)\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_store_through_an_alias_of_the_class() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\nMF = MemberFrame\n\n\ndef other(df):\n    return MF(\"o\", df)\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_store_in_a_function_defined_under_an_if() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\nif True:\n\n    def other(df):\n        return MemberFrame(\"o\", df)\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_give_a_field_a_query_s_columns_once_the_result_is_merged() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo, tiers):\n    return MemberFrame(\"m\", pd.merge({QUERY}, tiers, on=\"member_id\"))\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_give_a_field_a_query_s_columns_once_a_column_is_inserted() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    df = {QUERY}\n    df.insert(0, \"tier\", 1)\n    return MemberFrame(\"m\", df)\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_count_a_column_added_through_a_local_bound_to_the_field() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other(m: MemberFrame):\n    frame = m.frame\n    frame[\"spnd\"] = 0\n"),
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

const LOADER: &str = "from pathlib import Path\n\nSQL = Path(__file__).parent / \"sql\"\n\n\ndef load_sql(name):\n    return (SQL / f\"{name}.sql\").read_text()\n";

// `app/main.py` reads `spnd` off `pd.read_sql(query, conn)`; `orders.sql` has no `spnd` either.
fn check_query(files: &[(&str, &str)], imports: &str, query: &str) -> Vec<LintError> {
    let main = format!(
        "import pandas as pd\n{imports}\n\n\ndef load(conn):\n    df = pd.read_sql({query}, conn)\n    return df[\"spnd\"]\n"
    );
    check_project(files, &main)
}

#[test]
fn test_should_not_follow_a_table_whose_item_is_replaced() {
    let queries = "from pathlib import Path\n\nQUERIES = {p.stem: p.read_text() for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\")}\nQUERIES[\"members\"] = \"SELECT spnd FROM members\"\n";
    let errors = check_query(
        &[("app/queries.py", queries)],
        "from app.queries import QUERIES",
        "QUERIES[\"members\"]",
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_follow_a_module_name_another_module_sets() {
    let queries = format!("{LOADER}\nMEMBERS = load_sql(\"members\")\n");
    let patch = "from app import queries\n\nqueries.MEMBERS = \"SELECT spnd FROM members\"\n";
    let errors = check_query(
        &[("app/queries.py", &queries), ("app/patch.py", patch)],
        "from app import queries",
        "queries.MEMBERS",
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_follow_an_attribute_set_on_the_object_from_outside() {
    let loader = format!(
        "{LOADER}\n\nclass Loader:\n    def __init__(self):\n        self.query = load_sql(\"members\")\n\n\nloader = Loader()\n"
    );
    let patch = "from app.queries import loader\n\n\ndef swap():\n    loader.query = \"SELECT spnd FROM members\"\n";
    let errors = check_query(
        &[("app/queries.py", &loader), ("app/patch.py", patch)],
        "from app.queries import loader",
        "loader.query",
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_take_an_attribute_a_folder_scan_class_sets_itself_from_the_scan() {
    let queries = "from pathlib import Path\n\n\nclass Queries:\n    def __init__(self):\n        for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\"):\n            setattr(self, p.stem, p.read_text())\n        self.members = \"SELECT spnd FROM members\"\n\n\nqueries = Queries()\n";
    let errors = check_query(
        &[("app/queries.py", queries)],
        "from app.queries import queries",
        "queries.members",
    );

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_follow_a_local_rebound_by_a_walrus() {
    let main = format!(
        "import pandas as pd\nfrom app.queries import load_sql\n\n\ndef load(conn):\n    q = load_sql(\"members\")\n    if (q := \"SELECT spnd FROM members\"):\n        pass\n    df = pd.read_sql(q, conn)\n    return df[\"spnd\"]\n"
    );
    let errors = check_project(&[("app/queries.py", LOADER)], &main);

    assert!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_still_follow_a_query_nothing_changes() {
    let errors = check_query(
        &[("app/queries.py", LOADER)],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert_eq!(
        errors_of(&errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}
