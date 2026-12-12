//! A traced frame reached by code the statement walk does not follow: a nested function,
//! lambda or class body, a callee that may be any code of the project, another spelling of a
//! changing method, a call's result kept without a name, or a helper reaching the items of
//! what it is given. Each leaves it unchecked; plain reads and copies leave it checked.

use super::reached_frames::{reported, HELPERS};

#[test]
fn test_should_forget_a_frame_nested_code_of_the_function_may_change() {
    for body in [
        "    def inner():\n        df[\"tier\"] = 1\n    inner()\n",
        "    def inner(d=df):\n        d[\"tier\"] = 1\n    inner()\n",
        "    cbs = [lambda: df.insert(0, \"tier\", 1)]\n    for c in cbs:\n        c()\n",
        "    class K:\n        df[\"tier\"] = 1\n",
        "    @staticmethod\n    def inner():\n        df[\"tier\"] = 1\n",
    ] {
        assert_eq!(reported("", body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_handed_to_a_callee_that_may_be_any_code_of_the_project() {
    let defs = format!(
        "from functools import partial\n\n{HELPERS}\nHOOKS = [tag]\n\nclass P:\n    def __init__(self):\n        self.fn = tag\n\n\ndef make():\n    return tag\n\n\ndef bump():\n    LAST[\"tier\"] = 1\n"
    );
    for body in [
        "    make()(df)\n",
        "    for h in HOOKS:\n        h(df)\n",
        "    p = P()\n    p.fn(df)\n",
        "    P().fn(df)\n",
        "    tag.__call__(df)\n",
        "    partial(tag)(df)\n",
        "    global LAST\n    LAST = df\n    bump()\n",
    ] {
        assert_eq!(reported(&defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_changed_through_another_spelling() {
    for (defs, body) in [
        ("", "    [e, n] = df, 1\n    e[\"tier\"] = 1\n"),
        ("", "    *r, e = 1, 2, df\n    e[\"tier\"] = 1\n"),
        ("", "    it = iter([df])\n    next(it)[\"tier\"] = 1\n"),
        (
            "",
            "    for e in reversed([df]):\n        e[\"tier\"] = 1\n",
        ),
        ("", "    for e in [df] + []:\n        e[\"tier\"] = 1\n"),
        (
            "from contextlib import nullcontext\n",
            "    with nullcontext(df) as e:\n        e[\"tier\"] = 1\n",
        ),
        (
            "",
            "    match df:\n        case e:\n            e[\"tier\"] = 1\n",
        ),
        ("", "    type(df).__setitem__(df, \"tier\", 1)\n"),
        ("", "    getattr(df, \"insert\")(0, \"tier\", 1)\n"),
        ("", "    pd.DataFrame.insert(df, 0, \"tier\", 1)\n"),
        ("", "    args = (0, \"tier\", 1)\n    df.insert(*args)\n"),
        ("", "    [df.insert(0, \"tier\", 1) for _ in [1]]\n"),
        ("", "    e = df\n    locals()[\"e\"][\"tier\"] = 1\n"),
        (
            "import queue\n",
            "    q = queue.Queue()\n    q.put(df)\n    q.get()[\"tier\"] = 1\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_a_kept_call_result_may_be() {
    let defs = format!(
        "import weakref\n\n{HELPERS}\ndef pick(d, n=1):\n    return d\n\n\ndef proxied(d):\n    return weakref.proxy(d)\n\n\ndef local(d):\n    return locals()[\"d\"]\n\n\nclass B:\n    pass\n"
    );
    for body in [
        "    pick(df).insert(0, \"tier\", 1)\n",
        "    tag(pick(df))\n",
        "    box = B()\n    box.d = pick(df)\n    box.d[\"tier\"] = 1\n",
        "    e = pick(*[df])\n    e[\"tier\"] = 1\n",
        "    e = proxied(df)\n    e[\"tier\"] = 1\n",
        "    e = local(df)\n    e[\"tier\"] = 1\n",
    ] {
        assert_eq!(reported(&defs, body, &[]), 0, "{body}");
    }
}

#[test]
fn test_should_forget_a_frame_whose_container_goes_to_a_helper_reaching_its_items() {
    for (defs, body) in [
        (
            "def tag(*frames):\n    for d in frames[::-1]:\n        d[\"tier\"] = 1\n",
            "    tag(df)\n",
        ),
        (
            "def tag(frames):\n    d = next(iter(frames))\n    d[\"tier\"] = 1\n",
            "    tag([df])\n",
        ),
        (
            "def tag(frames):\n    [d.insert(0, \"tier\", 1) for d in frames]\n",
            "    tag([df])\n",
        ),
        (
            "def tag(frames):\n    list(map(lambda d: d.insert(0, \"tier\", 1), frames))\n",
            "    tag([df])\n",
        ),
        (
            "def inner(d):\n    d[\"tier\"] = 1\n\n\ndef tag(frames):\n    inner(frames[0])\n",
            "    tag([df])\n",
        ),
        (
            "def tag(m):\n    for d in list(m.values()):\n        d[\"tier\"] = 1\n",
            "    tag({\"a\": df})\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 0, "{defs}{body}");
    }
}

#[test]
fn test_should_still_check_a_frame_only_read_copied_or_handed_to_a_library() {
    for (defs, body) in [
        (
            "def pick(d):\n    return d\n",
            "    e = pick(df).copy()\n    e[\"tier\"] = 1\n",
        ),
        ("", "    [d.head() for d in [df]]\n"),
        (
            "def cast(t, d):\n    return d.copy()\n",
            "    e = cast(pd.DataFrame, df)\n    e[\"tier\"] = 1\n",
        ),
        (
            "",
            "    for k, sub in df.groupby(\"member_id\"):\n        sub[\"tier\"] = 1\n",
        ),
        (
            "from sklearn.linear_model import LinearRegression\n",
            "    m = LinearRegression()\n    m.fit(df)\n",
        ),
    ] {
        assert_eq!(reported(defs, body, &[]), 1, "{defs}{body}");
    }
}
