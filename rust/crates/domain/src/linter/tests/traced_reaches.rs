//! Code that reaches a traced class, query or frame other than by name: each leaves the field,
//! or the load, unchecked.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_uses::{assert_checked, assert_unchecked, reading, stored_then, QUERIES};

#[test]
fn test_should_still_check_a_field_stored_by_name() {
    assert_checked(&stored_then(""));
}

#[test]
fn test_should_not_check_a_field_whose_query_a_local_may_shadow() {
    for body in [
        format!("def load(repo, queries):\n    return MemberFrame(\"m\", {QUERY})\n"),
        "def load(get):\n    return MemberFrame(\"m\", get(QueryDto(sql=queries.members.sql)))\n"
            .to_string(),
    ] {
        assert_unchecked(&check_stored(DATACLASS, &body));
    }
}

#[test]
fn test_should_not_check_a_field_of_a_class_reached_other_than_by_name() {
    for body in [
        format!("def load(repo):\n    kind = (MemberFrame,)[0]\n    return kind(\"m\", {QUERY})\n"),
        format!("class Repo:\n    model = MemberFrame\n\n    def load(self, repo):\n        return self.model(\"m\", {QUERY})\n"),
        format!("def load(repo, cls: type[MemberFrame]):\n    return cls(\"m\", {QUERY})\n"),
    ] {
        assert_unchecked(&check_stored(DATACLASS, &body));
    }
}

#[test]
fn test_should_not_check_a_field_of_a_class_made_by_another_dataclass() {
    let model = DATACLASS.replace(
        "from dataclasses import dataclass",
        "from app.util import dataclass",
    );
    let errors = check_stored(
        &model,
        &format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n"),
    );

    assert_unchecked(&errors);
}

#[test]
fn test_should_not_check_a_field_whose_frame_method_is_taken_off_it() {
    assert_unchecked(&stored_then(
        "    ins = members.frame.insert\n    ins(0, \"spnd\", 1)\n",
    ));
}

#[test]
fn test_should_not_follow_a_constant_bound_again_by_unpacking() {
    let queries = format!("import os\n\n{QUERIES}\nif os.environ.get(\"Q\"):\n    [MEMBERS_SQL] = [\"SELECT 1 AS spnd\"]\n");
    let errors = reading(
        &[("app/queries.py", &queries)],
        "from app.queries import MEMBERS_SQL",
        "MEMBERS_SQL",
    );

    assert_unchecked(&errors);
}
