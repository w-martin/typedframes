//! A holder, or the frame stored in it, built, fetched or swapped other than by the stores the
//! project spells out: each leaves the field unchecked. And calls that only look like that,
//! which leave it checked.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::{check_project, QUERIES};
use super::traced_uses::{assert_checked, assert_unchecked, stored_then};
use super::*;

const READER: &str = "from app.model import MemberFrame\n\n\ndef report(members: MemberFrame):\n    return members.frame[\"member_id\"], members.frame[\"spend\"], members.frame[\"spnd\"]\n";

// `app/load.py` stores the query as `body` says; `app/main.py` is `reader`; `extra` adds files.
fn checked(model: &str, body: &str, reader: &str, extra: &[(&str, &str)]) -> Vec<LintError> {
    let load = format!(
        "import pandas as pd\nfrom company_db import QueryDto\n\nfrom app import queries\nfrom app.model import MemberFrame\n\n\n{body}"
    );
    let mut files = vec![
        ("app/queries.py", QUERIES),
        ("app/model.py", model),
        ("app/load.py", load.as_str()),
    ];
    files.extend_from_slice(extra);
    check_project(&files, reader)
}

fn stored() -> String {
    format!("def load(repo):\n    return MemberFrame(\"m\", {QUERY})\n")
}

#[test]
fn test_should_still_check_a_field_beside_calls_that_only_look_like_dynamic_ones() {
    for then in [
        "    import json\n\n    json.loads(\"{}\")\n",
        "    import argparse\n\n    opts = vars(argparse.ArgumentParser().parse_args())\n",
        "    from operator import attrgetter, methodcaller\n\n    sorted([], key=attrgetter(\"name\"))\n    map(methodcaller(\"upper\"), [])\n",
        "    print(\"{name}\".format(**locals()))\n",
        "    print(repr(MemberFrame))\n",
    ] {
        assert_checked(&stored_then(then));
    }
}

#[test]
fn test_should_still_check_a_field_beside_unrelated_classes() {
    let body = format!(
        "{}\n\nclass Opts:\n    def __setattr__(self, k, v):\n        object.__setattr__(self, k, v)\n\n\nclass Base:\n    def __init__(self, x):\n        self.x = x\n\n\nclass Child(Base):\n    def __init__(self, x):\n        Base.__init__(self, x)\n",
        stored()
    );

    assert_checked(&check_stored(DATACLASS, &body));
}

#[test]
fn test_should_check_a_field_read_through_a_quoted_or_type_checking_annotation() {
    for reader in [
        READER.replace("members: MemberFrame", "members: \"MemberFrame\""),
        READER.replace(
            "from app.model import MemberFrame",
            "from __future__ import annotations\n\nfrom typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    from app.model import MemberFrame",
        ),
    ] {
        assert_checked(&checked(DATACLASS, &stored(), &reader, &[]));
    }
}

#[test]
fn test_should_give_a_field_the_columns_of_a_literal_frame_stored_in_it() {
    let test = "import pandas as pd\n\nfrom app.model import MemberFrame\n\n\ndef test_report():\n    MemberFrame(\"m\", pd.DataFrame({\"member_id\": [1], \"spend\": [2]}))\n";

    assert_checked(&checked(
        DATACLASS,
        &stored(),
        READER,
        &[("tests/test_main.py", test)],
    ));
}

#[test]
fn test_should_not_check_a_field_fetched_by_name() {
    for fetch in [
        "    import inspect\n\n    for name, value in inspect.getmembers(members):\n        value[\"spnd\"] = 0\n",
        "    members.__getstate__()[\"frame\"][\"spnd\"] = 0\n",
        "    object.__getattribute__(members, \"frame\")[\"spnd\"] = 0\n",
        "    members.__reduce_ex__(2)[2][\"frame\"][\"spnd\"] = 0\n",
    ] {
        assert_unchecked(&stored_then(fetch));
    }
}

#[test]
fn test_should_not_check_a_field_whose_frame_is_also_stored_elsewhere() {
    let model = "from dataclasses import dataclass\n\nimport pandas as pd\n\n\n@dataclass\nclass MemberFrame:\n    name: str\n    frame: pd.DataFrame\n    raw: pd.DataFrame\n";
    let body =
        format!("def load(repo):\n    df = {QUERY}\n    return MemberFrame(\"m\", df, df)\n");
    let tag = "from app.model import MemberFrame\n\n\ndef tag(m: MemberFrame):\n    m.raw[\"spnd\"] = 0\n";

    assert_unchecked(&checked(model, &body, READER, &[("app/tag.py", tag)]));
}

#[test]
fn test_should_not_check_a_field_whose_init_parameter_is_kept_elsewhere() {
    for kept in [
        "        self.view = frame\n",
        "        self.history = [frame]\n",
        "        df = frame\n",
        "        _tag(frame)\n",
        "        frame.pipe(_tag)\n",
    ] {
        let model = format!("import pandas as pd\n\n\nclass MemberFrame:\n    def __init__(self, name: str, frame: pd.DataFrame):\n        self.name = name\n        self.frame = frame\n{kept}\n\ndef _tag(d):\n    d[\"spnd\"] = 0\n");

        assert_unchecked(&checked(&model, &stored(), READER, &[]));
    }
}

#[test]
fn test_should_not_check_a_field_of_a_holder_attribute_set_again() {
    for swap in [
        "    def swap(self, o):\n        self.members = o\n",
        "    def __init__(self, members: MemberFrame, alt=None):\n        self.members = members\n        if alt is not None:\n            self.members = alt\n",
    ] {
        let init = if swap.contains("__init__") {
            String::new()
        } else {
            "    def __init__(self, members: MemberFrame):\n        self.members = members\n\n".to_string()
        };
        let reader = format!("from app.model import MemberFrame\n\n\nclass Svc:\n{init}{swap}\n    def report(self):\n        return self.members.frame[\"spnd\"]\n");

        assert_unchecked(&checked(DATACLASS, &stored(), &reader, &[]));
    }
}

#[test]
fn test_should_still_check_a_field_of_a_holder_attribute_set_once() {
    let reader = "from app.model import MemberFrame\n\n\nclass Svc:\n    def __init__(self, members: MemberFrame):\n        self.members = members\n\n    def report(self):\n        return self.members.frame[\"spnd\"]\n";

    assert_checked(&checked(DATACLASS, &stored(), reader, &[]));
}

#[test]
fn test_should_not_check_a_field_read_through_a_protocol() {
    let model = "from dataclasses import dataclass\nfrom typing import Protocol\n\nimport pandas as pd\n\n\nclass HasFrame(Protocol):\n    frame: pd.DataFrame\n\n\n@dataclass\nclass MemberFrame(HasFrame):\n    name: str\n    frame: pd.DataFrame\n";
    let reader = READER.replace("MemberFrame", "HasFrame");

    assert_unchecked(&checked(model, &stored(), &reader, &[]));
}

#[test]
fn test_should_not_check_a_field_a_library_may_build() {
    let decorated = READER.replace(
        "def report",
        "from pydantic import validate_call\n\n\n@validate_call\ndef report",
    );
    assert_unchecked(&checked(DATACLASS, &stored(), &decorated, &[]));

    let api = "from pydantic import BaseModel\n\nfrom app.model import MemberFrame\n\n\nclass Req(BaseModel):\n    members: list[MemberFrame]\n";
    assert_unchecked(&checked(
        DATACLASS,
        &stored(),
        READER,
        &[("app/api.py", api)],
    ));
}

#[test]
fn test_should_not_check_a_field_a_script_without_an_extension_may_change() {
    let script = "#!/usr/bin/env python\nfrom app.model import MemberFrame\n\n\ndef tag(m: MemberFrame):\n    m.frame[\"spnd\"] = 0\n";

    assert_unchecked(&checked(
        DATACLASS,
        &stored(),
        READER,
        &[("bin/tagger", script)],
    ));
}

#[test]
fn test_should_leave_a_field_changed_through_what_it_hands_out_or_a_callable_unchecked() {
    for then in [
        "    members.frame.groupby(\"member_id\").obj[\"tier\"] = 1\n",
        "    g = members.frame.groupby(\"member_id\")\n    g.obj[\"tier\"] = 1\n",
        "    members.frame.where(lambda d: d.insert(0, \"tier\", 1) or d.notna())\n",
        "    g = members.frame.groupby(\"member_id\")[[\"spend\"]]\n    g.obj[\"tier\"] = 1\n",
        "    g = members.frame.groupby(\"member_id\")\n    h = g[[\"spend\"]]\n    h.obj[\"tier\"] = 1\n",
        "    s = members.frame.style\n    t = s.format(\"{:.2f}\")\n    t.data[\"tier\"] = 1\n",
    ] {
        assert_unchecked(&stored_then(then));
    }
}

#[test]
fn test_should_leave_a_field_given_to_a_helper_that_reaches_it_indirectly_unchecked() {
    for helper in [
        "def tag(d):\n    xs = [d]\n    xs[0][\"tier\"] = 1\n",
        "def audited(f):\n    return f\n\n\n@audited\ndef tag(d):\n    print(d)\n",
        "def tag(d):\n    d.insert(0, \"tier\", 1)\n    return d.notna()\n",
    ] {
        let call = if helper.contains("notna") {
            "members.frame.where(tag)"
        } else {
            "tag(members.frame)"
        };
        let body = format!(
            "{helper}\n\ndef load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n    {call}\n    return members\n"
        );

        assert_unchecked(&check_stored(DATACLASS, &body));
    }
}

#[test]
fn test_should_still_check_a_field_only_looked_at_through_callables_and_helpers() {
    for then in [
        "    members.frame.where(lambda d: d.notna())\n",
        "    members.frame.groupby(\"member_id\").agg(lambda s: s.sum())\n",
        "    g = members.frame.groupby(\"member_id\")\n    print(g.size())\n",
    ] {
        assert_checked(&stored_then(then));
    }
}
