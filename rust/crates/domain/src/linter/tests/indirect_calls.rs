//! A frame handed to a call of the project that may change it, give it back as itself or keep
//! it, or held through a grouping, styler or selection of one.

use super::*;

// `defs` at module level, then a frame of column `a`, then `then`, then a read of `zzz`.
fn read_after(defs: &str, then: &str) -> Vec<LintError> {
    lint_source(&format!(
        "import pandas as pd\n\n{defs}\ndf = pd.read_csv(\"a.csv\", usecols=[\"a\"])\n{then}print(df[\"zzz\"])\n"
    ))
    .1
}

fn unknown(errors: &[LintError]) -> usize {
    errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .count()
}

#[test]
fn test_should_forget_a_frame_changed_through_a_selection_or_alias_of_what_it_hands_out() {
    for then in [
        "g = df.groupby(\"a\")[[\"a\"]]\ng.obj[\"zzz\"] = 1\n",
        "g = df.groupby(\"a\")\nh = g[[\"a\"]]\nh.obj[\"zzz\"] = 1\n",
        "s = df.style\nt = s.format(\"{:.2f}\")\nt.data[\"zzz\"] = 1\n",
    ] {
        let errors = read_after("", then);

        assert_eq!(unknown(&errors), 0, "{then}: {errors:?}");
    }
}

#[test]
fn test_should_not_read_attributes_of_a_selected_grouping_as_columns() {
    // arrange / act
    let (_, errors) = lint_source(
        "import pandas as pd\n\ndf = pd.read_csv(\"a.csv\", usecols=[\"a\", \"b\"])\ng = df.groupby(\"a\")[[\"b\"]]\nprint(g.ngroups, g.groups, g.obj)\n",
    );

    // assert
    assert_eq!(unknown(&errors), 0, "errors: {errors:?}");
}

#[test]
fn test_should_forget_a_frame_a_call_of_the_project_may_change_give_back_or_keep() {
    for (defs, then) in [
        ("def ident(x):\n    return x\n", "e = ident(df)\ne[\"zzz\"] = 1\n"),
        ("def ident(x):\n    return x\n", "ident(df)[\"zzz\"] = 1\n"),
        ("", "f = lambda d: d\nf(df)[\"zzz\"] = 1\n"),
        ("def grp(d):\n    return d.groupby(\"a\")\n", "grp(df).obj[\"zzz\"] = 1\n"),
        ("def tag(n, d):\n    d[\"zzz\"] = n\n", "tag(1, df)\n"),
        ("def inner(x):\n    x[\"zzz\"] = 1\n\n\ndef tag(d):\n    inner(x=d)\n", "tag(df)\n"),
        ("def tag(*frames):\n    frames[0][\"zzz\"] = 1\n", "tag(df)\n"),
        ("class T:\n    @staticmethod\n    def tag(d):\n        d[\"zzz\"] = 1\n", "T.tag(df)\n"),
        (
            "class T:\n    def __init__(self, d):\n        self.d = d\n\n    def tag(self):\n        self.d[\"zzz\"] = 1\n",
            "T(df).tag()\n",
        ),
    ] {
        let errors = read_after(defs, then);

        assert_eq!(unknown(&errors), 0, "{defs}{then}: {errors:?}");
    }
}

#[test]
fn test_should_still_check_a_frame_a_call_of_the_project_only_looks_at() {
    for (defs, then) in [
        (
            "def copy_of(x):\n    return x.copy()\n",
            "e = copy_of(df)\ne[\"zzz\"] = 1\n",
        ),
        ("def look(n, d):\n    print(n, len(d))\n", "look(1, df)\n"),
        ("def star(*frames):\n    print(len(frames))\n", "star(df)\n"),
        (
            "class T:\n    @staticmethod\n    def head(d):\n        return d.head()\n",
            "T.head(df)\n",
        ),
        ("", "df.join(pd.DataFrame({\"b\": [1]}))\n"),
    ] {
        let errors = read_after(defs, then);

        assert_eq!(unknown(&errors), 1, "{defs}{then}: {errors:?}");
    }
}

#[test]
fn test_should_forget_a_frame_once_code_may_reach_a_holder_stored_elsewhere() {
    // arrange
    let defs =
        "class Box:\n    pass\n\n\nBOX = Box()\n\n\ndef later():\n    BOX.g.obj[\"zzz\"] = 1\n";
    let stored = "g = df.groupby(\"a\")\nBOX.g = g\n";

    // act
    let before = read_after(defs, stored);
    let after = read_after(defs, &format!("{stored}later()\n"));

    // assert
    assert_eq!(unknown(&before), 1, "errors: {before:?}");
    assert_eq!(unknown(&after), 0, "errors: {after:?}");
}

#[test]
fn test_should_not_know_the_columns_after_an_in_place_reset_index_that_keeps_the_index() {
    // arrange / act
    let kept = read_after("", "df.reset_index(inplace=True)\n");
    let dropped = read_after("", "df.reset_index(drop=True, inplace=True)\n");

    // assert
    assert_eq!(unknown(&kept), 0, "errors: {kept:?}");
    assert_eq!(unknown(&dropped), 1, "errors: {dropped:?}");
}
