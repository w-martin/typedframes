//! Code that may change what a traced query or a frame field holds where no store shows it:
//! each leaves the load, or the field, unchecked.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::check_project;
use super::traced_uses::{assert_checked, assert_unchecked, reading, stored_then, QUERIES};

#[test]
fn test_should_still_check_a_query_read_from_a_constant() {
    let errors = reading(
        &[("app/queries.py", QUERIES)],
        "from app.queries import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_checked(&errors);
}

#[test]
fn test_should_still_follow_a_loader_cached_by_functools() {
    let queries = "from functools import cache\nfrom pathlib import Path\n\n\n@cache\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";
    let errors = reading(
        &[("app/queries.py", queries)],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert_checked(&errors);
}

#[test]
fn test_should_not_follow_sql_text_changed_or_chosen_where_it_is_read() {
    let sql = "(Path(__file__).parent / \"sql\" / \"members.sql\")";
    let loader = |body: &str| format!("from pathlib import Path\n\n\ndef load_sql(name):\n{body}");
    for queries in [
        format!("from pathlib import Path\n\nMEMBERS_SQL = {sql}.read_text().replace(\"spend\", \"spend AS spnd\")\n"),
        format!("{QUERIES}\nmatch MEMBERS_SQL:\n    case \"\":\n        MEMBERS_SQL = \"SELECT 1 AS spnd\"\n"),
        format!("from pathlib import Path\n\n{sql}.write_text(\"SELECT 1 AS spnd\")\nMEMBERS_SQL = {sql}.read_text()\n"),
        format!("{}\n\nMEMBERS_SQL = load_sql(\"members\")\n", loader(&format!("    try:\n        return {sql}.read_text()\n    except OSError:\n        return \"SELECT 1 AS spnd\"\n"))),
        format!("{}\n\nMEMBERS_SQL = load_sql(\"members\")\n", loader(&format!("    while name:\n        return \"SELECT 1 AS spnd\"\n    return {sql}.read_text()\n"))),
    ] {
        let errors = reading(
            &[("app/queries.py", &queries)],
            "from app.queries import MEMBERS_SQL",
            "MEMBERS_SQL",
        );

        assert_unchecked(&errors);
    }
}

#[test]
fn test_should_not_follow_a_loader_with_a_decorator_named_like_a_cache() {
    let queries = "from pathlib import Path\n\nfrom app.caching import cache\n\n\n@cache\ndef load_sql(name):\n    return (Path(__file__).parent / \"sql\" / f\"{name}.sql\").read_text()\n";
    let errors = reading(
        &[
            ("app/queries.py", queries),
            (
                "app/caching.py",
                "def cache(f):\n    return lambda name: \"SELECT 1 AS spnd\"\n",
            ),
        ],
        "from app.queries import load_sql",
        "load_sql(\"members\")",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_name_a_comprehension_binds_again() {
    let main = "import pandas as pd\nfrom app.queries import MEMBERS_SQL\n\n\ndef load(conn, other):\n    return [pd.read_sql(MEMBERS_SQL, conn)[\"spnd\"] for MEMBERS_SQL in [other]]\n";
    let errors = check_project(&[("app/queries.py", QUERIES)], main);

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_follow_a_table_changed_through_a_local() {
    let queries = "from pathlib import Path\n\nQUERIES = {p.stem: p.read_text() for p in (Path(__file__).parent / \"sql\").glob(\"*.sql\")}\n";
    let swap = "from app import queries\n\n\ndef swap():\n    q = queries.QUERIES\n    q[\"members\"] = \"SELECT 1 AS spnd\"\n";
    let errors = reading(
        &[("app/queries.py", queries), ("app/swap.py", swap)],
        "from app import queries",
        "queries.QUERIES[\"members\"]",
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_whose_class_others_may_change() {
    for model in [
        format!("{DATACLASS}\n\nclass TierFrame(MemberFrame):\n    def __init__(self, frame):\n        super().__init__(\"t\", frame.assign(spnd=0))\n"),
        format!("{DATACLASS}\n\nclass Loader:\n    def tag(self):\n        self.frame[\"spnd\"] = 0\n\n\nclass TierFrame(Loader, MemberFrame):\n    pass\n"),
        format!("def tag(self):\n    self.frame[\"spnd\"] = 0\n\n\n{DATACLASS}    tag = tag\n"),
        DATACLASS.replace("    frame: pd.DataFrame\n", "    frame: pd.DataFrame = pd.DataFrame()\n"),
    ] {
        let errors = check_stored(
            &model,
            &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
        );

        assert_unchecked(&errors);
    }
}

#[test]
fn test_should_not_check_a_field_of_a_class_patched_or_derived_at_run_time() {
    for then in [
        "    MemberFrame.tag = lambda self: None\n",
        "    class Local(MemberFrame):\n        pass\n\n",
        "    other = MemberFrame[int](\"o\", pd.read_parquet(\"x.parquet\"))\n",
    ] {
        assert_unchecked(&stored_then(then));
    }
}

#[test]
fn test_should_not_check_a_field_stored_through_a_holder_of_any_class() {
    for holder in [
        "def swap(m: object):\n    m.frame = pd.read_parquet(\"x.parquet\")\n".to_string(),
        "from typing import Protocol\n\n\nclass HasFrame(Protocol):\n    frame: pd.DataFrame\n\n\ndef swap(m: HasFrame):\n    m.frame = pd.read_parquet(\"x.parquet\")\n".to_string(),
    ] {
        let errors = check_stored(
            DATACLASS,
            &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n\n\n{holder}"),
        );

        assert_unchecked(&errors);
    }
}

#[test]
fn test_should_not_check_a_field_constructed_under_another_name() {
    let load = format!("from company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\ndef load(repo):\n    return MemberFrame(\"m\", {QUERY})\n");
    let other = |import: &str, class: &str| {
        format!("import pandas as pd\n{import}\n\n\ndef other():\n    return {class}(\"o\", pd.read_parquet(\"x.parquet\"))\n")
    };
    let main = "from app.model import MemberFrame\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"spnd\"]\n";
    for extra in [
        vec![(
            "app/other.py",
            other("from app.model import *", "MemberFrame"),
        )],
        vec![
            (
                "app/types.py",
                "from app.model import MemberFrame as Members\n".to_string(),
            ),
            (
                "app/other.py",
                other("from app.types import Members", "Members"),
            ),
        ],
        vec![
            (
                "app/aliases.py",
                "from app.model import MemberFrame\n\nMembers = MemberFrame\n".to_string(),
            ),
            (
                "app/other.py",
                other("from app.aliases import Members", "Members"),
            ),
        ],
    ] {
        let mut files = vec![
            ("app/queries.py", super::traced_sql::QUERIES),
            ("app/model.py", DATACLASS),
            ("app/load.py", load.as_str()),
        ];
        files.extend(extra.iter().map(|(path, source)| (*path, source.as_str())));

        assert_unchecked(&check_project(&files, main));
    }
}

#[test]
fn test_should_not_check_a_field_its_uses_may_hand_back_changed() {
    for then in [
        "    frame = (members.frame,)[0]\n    frame[\"spnd\"] = 0\n",
        "    frame = members and members.frame\n    frame[\"spnd\"] = 0\n",
        "    sorted([members.frame], key=len)[0][\"spnd\"] = 0\n",
        "    members.frame.rename(columns={\"spend\": \"spnd\"}, **{\"inplace\": True})\n",
        "    members.frame.columns.values[1] = \"spnd\"\n",
        "    from functools import reduce\n\n    reduce(getattr, [\"frame\"], members)[\"spnd\"] = 0\n",
        "    import pandas.api.extensions as ext\n\n    ext.register_dataframe_accessor(\"geo\")\n",
    ] {
        assert_unchecked(&stored_then(then));
    }
}

#[test]
fn test_should_not_check_a_field_stored_from_a_local_changed_where_it_is_handed() {
    for body in [
        format!("def tag(first, *rest):\n    rest[0][\"spnd\"] = 0\n\n\ndef load(repo):\n    df = {QUERY}\n    tag(1, df)\n    return MemberFrame(\"m\", df)\n"),
        format!("def tag(**kw):\n    kw[\"df\"][\"spnd\"] = 0\n\n\ndef load(repo):\n    df = {QUERY}\n    tag(df=df)\n    return MemberFrame(\"m\", df)\n"),
        format!("def load(repo):\n    df = {QUERY}\n\n    def enrich():\n        df[\"spnd\"] = 0\n\n    enrich()\n    return MemberFrame(\"m\", df)\n"),
        format!("class Loader:\n    def enrich(self, df):\n        return None\n\n    def load(self, repo):\n        df = {QUERY}\n        self.enrich(df)\n        return MemberFrame(\"m\", df)\n\n\nclass TierLoader(Loader):\n    def enrich(self, df):\n        df[\"spnd\"] = 0\n"),
    ] {
        assert_unchecked(&check_stored(DATACLASS, &body));
    }
}
