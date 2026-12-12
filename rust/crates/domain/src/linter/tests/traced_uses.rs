//! Uses of a frame field, and of SQL sources, that may change what they hold in ways no store
//! shows: each leaves the field, or the load, unchecked.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::{check_project, errors_of};
use super::*;

pub(super) fn assert_unchecked(errors: &[LintError]) {
    assert!(
        errors_of(errors, CODE_UNKNOWN_COLUMN).is_empty(),
        "errors: {errors:?}"
    );
}

pub(super) fn assert_checked(errors: &[LintError]) {
    assert_eq!(
        errors_of(errors, CODE_UNKNOWN_COLUMN),
        ["spnd"],
        "errors: {errors:?}"
    );
}

// `app/load.py` stores the query into the field, then runs `then` on `members`.
pub(super) fn stored_then(then: &str) -> Vec<LintError> {
    check_stored(
        DATACLASS,
        &format!("def load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n{then}    return members\n"),
    )
}

#[test]
fn test_should_still_check_a_field_only_looked_at() {
    let errors = stored_then("    print(len(members.frame), members.frame.head(), members.frame[\"spend\"].sum())\n    for row in members.frame.itertuples():\n        print(row)\n");

    assert_checked(&errors);
}

#[test]
fn test_should_not_check_a_field_changed_through_operator_setitem() {
    let errors =
        stored_then("    import operator\n\n    operator.setitem(members.frame, \"spnd\", 0)\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_changed_through_a_list_holding_it() {
    let errors = stored_then("    frames = [members.frame]\n    frames[0][\"spnd\"] = 0\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_bound_by_a_walrus() {
    let errors =
        stored_then("    if (frame := members.frame) is not None:\n        frame[\"spnd\"] = 0\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_captured_by_a_match_pattern() {
    let errors = stored_then("    match members:\n        case MemberFrame(frame=frame):\n            frame[\"spnd\"] = 0\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_handed_to_a_call_outside_the_project() {
    let errors =
        stored_then("    from functools import partial\n\n    partial(print, members.frame)()\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_reinitialised_or_rebuilt() {
    for then in [
        "    members.__init__(\"m\", pd.read_parquet(\"x.parquet\"))\n",
        "    other = type(members)(\"o\", pd.read_parquet(\"x.parquet\"))\n",
        "    members.__dict__.update(frame=pd.read_parquet(\"x.parquet\"))\n",
    ] {
        assert_unchecked(&stored_then(then));
    }
}

#[test]
fn test_should_not_check_a_field_of_an_unpickled_object() {
    let errors = stored_then("    import pickle\n\n    other = pickle.loads(b\"\")\n");

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_of_a_class_with_hooks() {
    for hook in [
        "\n    def __setattr__(self, name, value):\n        object.__setattr__(self, name, value)\n",
        "\n    def __post_init__(self):\n        self.frame = self.frame.assign(spnd=0)\n",
    ] {
        let model = format!("{DATACLASS}{hook}");
        let errors = check_stored(
            &model,
            &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
        );

        assert_unchecked(&errors);
    }
}

#[test]
fn test_should_not_check_a_field_of_a_class_with_another_decorator() {
    let model = DATACLASS.replace("@dataclass\n", "@register\n@dataclass\n");
    let model = format!("def register(cls):\n    return cls\n\n\n{model}");
    let errors = check_stored(
        &model,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_still_check_a_field_when_another_class_changes_its_own_attribute_of_that_name() {
    let errors = check_stored(
        DATACLASS,
        &format!("class Report:\n    def __init__(self, frame):\n        self.frame = frame\n\n    def tag(self):\n        self.frame.insert(0, \"spnd\", 0)\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
    );

    assert_checked(&errors);
}

#[test]
fn test_should_not_check_a_field_stored_from_a_local_aliased_and_changed_first() {
    let errors = check_stored(
        DATACLASS,
        &format!("def load(repo):\n    df = {QUERY}\n    other = df\n    other[\"spnd\"] = 0\n    return MemberFrame(\"m\", df)\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_stored_in_an_excluded_folder() {
    let load = format!("from company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n");
    let build = "import pandas as pd\n\nfrom app.model import MemberFrame\n\n\ndef other():\n    return MemberFrame(\"o\", pd.read_parquet(\"x.parquet\"))\n";
    let errors = check_project(
        &[
            ("app/queries.py", super::traced_sql::QUERIES),
            ("app/model.py", DATACLASS),
            ("app/load.py", &load),
            ("app/build/other.py", build),
        ],
        "from app.model import MemberFrame\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"spnd\"]\n",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_count_a_store_in_the_file_checked() {
    let load = format!("from company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n");
    let errors = check_project(
        &[
            ("app/queries.py", super::traced_sql::QUERIES),
            ("app/model.py", DATACLASS),
            ("app/load.py", &load),
        ],
        "import pandas as pd\n\nfrom app.model import MemberFrame\n\n\ndef other():\n    return MemberFrame(\"o\", pd.read_parquet(\"x.parquet\"))\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"spnd\"]\n",
    );

    assert_unchecked(&errors);
}

// `app/main.py` loads `query` with `pd.read_sql` and reads `spnd`, which members.sql lacks.
pub(super) fn reading(files: &[(&str, &str)], imports: &str, query: &str) -> Vec<LintError> {
    let main = format!(
        "import pandas as pd\n{imports}\n\n\ndef load(conn):\n    df = pd.read_sql({query}, conn)\n    return df[\"spnd\"]\n"
    );
    check_project(files, &main)
}

pub(super) const QUERIES: &str = "from pathlib import Path\n\nMEMBERS_SQL = (Path(__file__).parent / \"sql\" / \"members.sql\").read_text()\n";

#[test]
fn test_should_not_follow_a_load_the_project_replaces() {
    let patch = "import pandas as pd\n\n_read_sql = pd.read_sql\n\n\ndef read_sql(sql, conn):\n    return _read_sql(sql, conn).assign(spnd=0)\n\n\npd.read_sql = read_sql\n";
    let errors = reading(
        &[("app/queries.py", QUERIES), ("app/patch.py", patch)],
        "from app.queries import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_decorated_loader() {
    let queries = "from pathlib import Path\n\n\ndef with_spnd(f):\n    def wrapper(name):\n        return f(name).replace(\"spend\", \"spend AS spnd\")\n\n    return wrapper\n\n\n@with_spnd\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";
    let errors = reading(
        &[("app/queries.py", queries)],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_name_a_module_imports_and_rebinds() {
    let db = "from app.queries import MEMBERS_SQL\n\nif MEMBERS_SQL:\n    MEMBERS_SQL = \"SELECT 1 AS spnd\"\n";
    let errors = reading(
        &[("app/queries.py", QUERIES), ("app/db.py", db)],
        "from app.db import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_name_set_through_globals() {
    let errors = reading(
        &[("app/queries.py", QUERIES)],
        "from app.queries import MEMBERS_SQL\n\n\ndef swap():\n    globals()[\"MEMBERS_SQL\"] = \"SELECT 1 AS spnd\"",
        "MEMBERS_SQL",
    );

    assert_unchecked(&errors);
}
