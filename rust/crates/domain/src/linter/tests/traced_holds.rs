//! Frames in a field handed to calls, classes handed around, and stores the index must see
//! for a field's columns to be known.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::{check_project, check_project_from, errors_of};
use super::*;

const NOTEBOOK: &str = r#"{"cells": [{"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [], "source": ["import pandas as pd\n", "from app.model import MemberFrame\n", "m = MemberFrame(\"n\", pd.read_parquet(\"x.parquet\"))\n"]}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}"#;

fn assert_unchecked(errors: &[LintError]) {
    assert!(
        errors_of(errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

fn assert_checked(errors: &[LintError]) {
    assert_eq!(
        errors_of(errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

#[test]
fn test_should_not_check_a_field_handed_to_a_project_function_that_changes_it() {
    let errors = check_stored(
        DATACLASS,
        &format!("def tidy(df):\n    df.drop(columns=[\"spend\"], inplace=True)\n\n\ndef load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    tidy(members.frame)\n    return members\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_handed_on_through_a_function_to_one_that_changes_it() {
    let errors = check_stored(
        DATACLASS,
        &format!("def tidy(df):\n    df.insert(0, \"tier\", 1)\n\n\ndef relay(frame):\n    tidy(frame)\n\n\ndef load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    relay(frame=members.frame)\n    return members\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_still_check_a_field_handed_to_calls_that_only_read_it() {
    let errors = check_stored(
        DATACLASS,
        &format!("def size(df):\n    return len(df)\n\n\ndef load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    print(size(members.frame), members.frame.head())\n    return members\n"),
    );

    assert_checked(&errors);
}

#[test]
fn test_should_not_check_a_field_whose_class_is_handed_to_partial() {
    let errors = check_stored(
        DATACLASS,
        &format!("from functools import partial\n\n\ndef load(repo):\n    make = partial(MemberFrame, \"m\")\n    return MemberFrame(\"m\", {QUERY}), make\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_whose_class_is_kept_in_a_list() {
    let errors = check_stored(
        DATACLASS,
        &format!(
            "KINDS = [MemberFrame]\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"
        ),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_stored_from_a_lambda_parameter() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    make = lambda df: MemberFrame(\"m\", df)\n    return MemberFrame(\"m\", {QUERY}), make\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_a_notebook_stores_into() {
    let load = format!("from company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n");
    let errors = check_project(
        &[
            ("app/queries.py", super::traced_sql::QUERIES),
            ("app/model.py", DATACLASS),
            ("app/load.py", &load),
            ("notebooks/explore.ipynb", NOTEBOOK),
        ],
        READ_FIELD,
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_when_only_part_of_the_project_is_indexed() {
    let load = format!("from company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n");
    let errors = check_project_from(
        &[
            ("app/queries.py", super::traced_sql::QUERIES),
            ("app/model.py", DATACLASS),
            ("app/load.py", &load),
        ],
        READ_FIELD,
        "app",
    );

    assert_unchecked(&errors);
}

const READ_FIELD: &str = "from app.model import MemberFrame\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"member_id\"], members.frame[\"spend\"], members.frame[\"spnd\"]\n";

#[test]
fn test_should_count_a_column_added_through_getattr() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    frame = getattr(members, \"frame\")\n    frame[\"spnd\"] = 0\n    return members\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_stored_through_a_class_imported_inside_a_function() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other(df):\n    from app.model import MemberFrame as MF\n\n    return MF(\"o\", df)\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_stored_through_the_class_by_its_module_path() {
    let errors = check_stored(
        DATACLASS,
        &format!("import app.model\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\ndef other():\n    return app.model.MemberFrame(\"o\", pd.read_parquet(\"x.parquet\"))\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_trust_a_local_also_bound_by_an_except_clause() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo, fallback):\n    df = {QUERY}\n    try:\n        return MemberFrame(\"m\", df)\n    except ValueError as df:\n        return MemberFrame(\"m\", df)\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_positions_past_a_field_left_out_of_the_constructor() {
    let model = "from dataclasses import dataclass, field\n\nimport pandas as pd\n\n\n@dataclass\nclass MemberFrame:\n    name: str = field(init=False, default=\"m\")\n    frame: pd.DataFrame = None\n";
    let errors = check_stored(
        model,
        "def load():\n    return MemberFrame(pd.read_parquet(\"x.parquet\"))\n",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_module_name_set_through_sys_modules() {
    let queries = "from pathlib import Path\n\nMEMBERS = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n";
    let patch = "import sys\n\n\ndef swap():\n    module = sys.modules[\"app.queries\"]\n    module.MEMBERS = \"SELECT 1 AS spnd\"\n";
    let main = "import pandas as pd\n\nfrom app.queries import MEMBERS\n\n\ndef load(conn):\n    df = pd.read_sql(MEMBERS, conn)\n    return df[\"spnd\"]\n";
    let errors = check_project(
        &[("app/queries.py", queries), ("app/patch.py", patch)],
        main,
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_follow_positions_of_a_frozen_dataclass() {
    let model = DATACLASS.replace("@dataclass\n", "@dataclass(frozen=True)\n");
    let errors = check_stored(
        &model,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
    );

    assert_checked(&errors);
}
