//! A traced frame reached by code of the project other than through a named parameter: through
//! another name for it, an object or container it is stored in, a call that maps it to no one
//! parameter, a callee found only through an import or class, or a hook. Each leaves it
//! unchecked; reads and library calls leave it checked.

use super::traced_fields::{check_stored, DATACLASS, QUERY};
use super::traced_sql::check_project;
use super::traced_uses::{assert_checked, assert_unchecked};
use super::*;

pub(super) const HELPERS: &str = "def tag(d):\n    d[\"tier\"] = 1\n";

// `app/main.py`: `defs`, then a function that loads a frame without `tier`, runs `body` and
// reads `tier`; `extra` adds files. The number of unknown columns reported.
pub(super) fn reported(defs: &str, body: &str, extra: &[(&str, &str)]) -> usize {
    let main = format!(
        "import pandas as pd\n\n{defs}\n\ndef run(conn):\n    df = pd.read_sql(\"SELECT member_id, spend FROM members\", conn)\n{body}    return df[\"tier\"]\n"
    );
    check_project(extra, &main)
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .count()
}

#[test]
fn test_should_forget_a_frame_changed_through_another_name_for_it() {
    for (defs, body) in [
        ("", "    e: pd.DataFrame = df\n    e[\"tier\"] = 1\n"),
        ("", "    e = f = df\n    e[\"tier\"] = 1\n"),
        ("", "    (e := df)[\"tier\"] = 1\n"),
        (
            "",
            "    e = df if conn is None else df\n    e[\"tier\"] = 1\n",
        ),
        ("", "    e, n = df, 1\n    e[\"tier\"] = 1\n"),
        (
            "from typing import cast\n",
            "    e = cast(pd.DataFrame, df)\n    e[\"tier\"] = 1\n",
        ),
        (
            "",
            "    e = df.pandera.add_schema(None)\n    e[\"tier\"] = 1\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_stored_where_code_of_the_project_may_reach_it() {
    let boxed = "class B:\n    @property\n    def p(self):\n        self.d[\"tier\"] = 1\n\n    def run(self):\n        self.d[\"tier\"] = 1\n\n\nbox = B()\n";
    let looped = "def bump(frames):\n    for d in frames:\n        d[\"tier\"] = 1\n";
    for (defs, body) in [
        (boxed, "    box.d = df\n    box.d[\"tier\"] = 1\n"),
        (boxed, "    box.d = df\n    box.p\n"),
        (boxed, "    p = B()\n    p.d = df\n    p.run()\n"),
        (
            boxed,
            "    g = df.groupby(\"member_id\")\n    box.g = g\n    box.p\n",
        ),
        (looped, "    bump([df])\n"),
        (looped, "    bump((df, 1))\n"),
        (
            "",
            "    xs = {}\n    xs[\"a\"] = df\n    xs[\"a\"][\"tier\"] = 1\n",
        ),
        (
            "from types import SimpleNamespace\n",
            "    ns = SimpleNamespace(d=df)\n    ns.d[\"tier\"] = 1\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_handed_on_with_a_callable_of_the_project() {
    for body in [
        "    tag(*[df])\n",
        "    args = (df,)\n    tag(*args)\n",
        "    list(map(tag, [df]))\n",
        "    [tag(x) for x in [df]]\n",
        "    partial(tag, df)()\n",
        "    t = threading.Thread(target=tag, args=(df,))\n    t.start()\n",
    ] {
        let defs = format!("import threading\nfrom functools import partial\n\n{HELPERS}");
        assert_eq!(reported(&defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_find_a_callee_through_any_import_or_class_that_names_it() {
    let helpers = [("app/helpers.py", HELPERS)];
    for (defs, body) in [
        ("from . import helpers\n", "    helpers.tag(df)\n"),
        ("import app.helpers\n", "    app.helpers.tag(df)\n"),
        ("", "    from app.helpers import tag\n    tag(df)\n"),
        (
            "try:\n    from fast import tag\nexcept ImportError:\n    from app.helpers import tag\n",
            "    tag(df)\n",
        ),
        (
            "class T:\n    tag = staticmethod(lambda d: d.insert(0, \"tier\", 1))\n",
            "    T().tag(df)\n",
        ),
        ("def _tag(self, d):\n    d[\"tier\"] = 1\n\n\nclass T:\n    tag = _tag\n", "    T().tag(df)\n"),
        ("class B:\n    def run(self, d):\n        d[\"tier\"] = 1\n", "    B.run(B(), df)\n"),
    ] {
        assert_eq!(reported(defs, body, &helpers), 0, "{defs}{body}");
    }
}

#[test]
fn test_should_follow_a_method_or_import_that_gives_the_frame_back() {
    let ident = [("app/util.py", "def ident(x):\n    return x\n")];
    for (defs, body) in [
        (
            "class H:\n    def ident(self, x):\n        return x\n",
            "    e = H().ident(df)\n",
        ),
        (
            "class T:\n    @staticmethod\n    def ident(x):\n        return x\n",
            "    e = T.ident(df)\n",
        ),
        ("", "    from app.util import ident\n    e = ident(df)\n"),
    ] {
        let body = format!("{body}    e[\"tier\"] = 1\n");
        assert_eq!(reported(defs, &body, &ident), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_handed_to_a_hook_or_changed_through_unpacked_arguments() {
    for (defs, body) in [
        ("class K:\n    def __iadd__(self, o):\n        o[\"tier\"] = 1\n        return self\n", "    k = K()\n    k += df\n"),
        ("class K:\n    def __setattr__(self, n, v):\n        v[\"tier\"] = 1\n", "    k = K()\n    k.p = df\n"),
        (
            "class D:\n    def __set__(self, obj, v):\n        v[\"tier\"] = 1\n\n\nclass K:\n    p = D()\n",
            "    k = K()\n    k.p = df\n",
        ),
        ("class K:\n    def __getitem__(self, o):\n        o[\"tier\"] = 1\n", "    K()[df]\n"),
        ("", "    kw = {\"columns\": {\"spend\": \"tier\"}, \"inplace\": True}\n    df.rename(**kw)\n"),
        ("", "    df.__init__(df.assign(tier=1))\n"),
    ] {
        assert_eq!(reported(defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_still_check_a_frame_only_stored_read_or_handed_to_a_library() {
    for (defs, body) in [
        (
            "class B:\n    pass\n\n\nbox = B()\n",
            "    box.d = df\n    print(len(df))\n",
        ),
        (
            "",
            "    frames = [df]\n    for d in frames:\n        print(d.shape)\n",
        ),
        (
            "def pick(d, n):\n    return d if n else d.head()\n",
            "    pick(df, 1)\n",
        ),
        (
            "import numpy as np\n\n\ndef show(d):\n    return np.asarray(d)\n",
            "    show(df)\n",
        ),
        (
            "def comb(d):\n    return pd.concat([d, d])\n",
            "    comb(df)\n",
        ),
        (
            "def tag(d):\n    d = d.copy()\n    d[\"tier\"] = 1\n",
            "    tag(df)\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 1, "{defs}{body}");
    }
}

// `app/load.py` defines `defs`, stores the query into a field and runs `then` on `members`.
fn field_then(defs: &str, then: &str) -> Vec<LintError> {
    check_stored(
        DATACLASS,
        &format!("{defs}\n\ndef load(repo):\n    members = MemberFrame(\"m\", {QUERY})\n{then}    return members\n"),
    )
}

#[test]
fn test_should_leave_a_field_unchecked_when_project_code_reaches_its_frame_indirectly() {
    for (defs, then) in [
        ("def pick(d, n):\n    return d if n else d.head()\n", "    e = pick(members.frame, 1)\n    e[\"spnd\"] = 1\n"),
        ("def tag(**kw):\n    kw.get(\"d\")[\"spnd\"] = 1\n", "    tag(d=members.frame)\n"),
        ("def tag(*frames):\n    for f in frames:\n        f[\"spnd\"] = 1\n", "    tag(members.frame)\n"),
        ("def tag(d):\n    return d.head()\n", "    tag = lambda d: d.insert(0, \"spnd\", 1)\n    tag(members.frame)\n"),
        ("class B:\n    def run(self, d):\n        d[\"spnd\"] = 1\n", "    B.run(B(), members.frame)\n"),
        ("class K:\n    def __getitem__(self, o):\n        o[\"spnd\"] = 1\n", "    K()[members.frame]\n"),
        ("", "    def add(d):\n        d.insert(0, \"spnd\", 1)\n        return d.notna()\n\n    members.frame.where(add)\n"),
        ("", "    e = members.frame.pandera.add_schema(None)\n    e[\"spnd\"] = 1\n"),
    ] {
        assert_unchecked(&field_then(defs, then));
    }
}

#[test]
fn test_should_still_check_a_field_handed_to_a_helper_whose_result_is_dropped() {
    let errors = field_then(
        "def pick(d, n):\n    return d if n else d.head()\n",
        "    pick(members.frame, 1)\n",
    );

    assert_checked(&errors);
}

#[test]
fn test_should_stop_following_a_name_cast_to_itself() {
    let errors = field_then(
        "from typing import cast\n\n\ndef f(other):\n    other = cast(\"T\", other)\n    g(other)\n",
        "",
    );

    assert_checked(&errors);
}
