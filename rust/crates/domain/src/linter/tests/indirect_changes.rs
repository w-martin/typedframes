//! A frame changed through what it hands out, a callable it hands itself to, or a helper that
//! reaches it other than by a plain edit: its columns are unknown from there on.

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
fn test_should_forget_a_frame_changed_through_what_it_hands_out() {
    for then in [
        "df.groupby(\"a\").obj[\"zzz\"] = 1\n",
        "g = df.groupby(\"a\")\ng.obj[\"zzz\"] = 1\n",
        "s = df.style\ns.data[\"zzz\"] = 1\n",
        "df.rolling(2).obj.insert(0, \"zzz\", 1)\n",
    ] {
        let errors = read_after("", then);

        assert_eq!(unknown(&errors), 0, "{then}: {errors:?}");
    }
}

#[test]
fn test_should_forget_a_frame_handed_to_a_callable_that_may_change_it() {
    for (defs, then) in [
        (
            "",
            "df.where(lambda d: d.insert(0, \"zzz\", 1) or d.notna())\n",
        ),
        ("", "df[lambda d: d.pop(\"a\") is not None]\n"),
        (
            "def add(d):\n    d[\"zzz\"] = 1\n    return d.notna()\n\n",
            "df.where(add)\n",
        ),
        ("", "f = lambda d: d.insert(0, \"zzz\", 1)\nf(df)\n"),
        ("def tag(d):\n    d[\"zzz\"] = 1\n\n", "df.pipe(tag)\n"),
    ] {
        let errors = read_after(defs, then);

        assert_eq!(unknown(&errors), 0, "{then}: {errors:?}");
    }
}

#[test]
fn test_should_forget_a_frame_given_to_a_helper_that_reaches_it_indirectly() {
    for defs in [
        "def tag(d):\n    xs = [d]\n    xs[0][\"zzz\"] = 1\n\n",
        "def tag(d):\n    e = d\n    e[\"zzz\"] = 1\n\n",
        "def tag(d):\n    def inner():\n        d[\"zzz\"] = 1\n    inner()\n\n",
        "def tag(d):\n    d.groupby(\"a\").obj[\"zzz\"] = 1\n\n",
        "def audited(f):\n    return f\n\n\n@audited\ndef tag(d):\n    print(d)\n\n",
    ] {
        let errors = read_after(defs, "tag(df)\n");

        assert_eq!(unknown(&errors), 0, "{defs}: {errors:?}");
    }
}

#[test]
fn test_should_still_check_a_frame_only_looked_at_through_callables_and_helpers() {
    for (defs, then) in [
        ("", "df.where(lambda d: d.notna())\n"),
        ("", "df.groupby(\"a\").agg(lambda s: s.sum())\n"),
        ("", "g = df.groupby(\"a\")\nprint(g.size())\n"),
        ("def show(d):\n    return d.head()\n\n", "show(df)\n"),
        (
            "def pick(d, n):\n    return d if n else d.head()\n\n",
            "pick(df, 1)\n",
        ),
    ] {
        let errors = read_after(defs, then);

        assert_eq!(unknown(&errors), 1, "{then}: {errors:?}");
    }
}

#[test]
fn test_should_not_read_a_registered_accessor_as_a_column_whatever_the_file_imports() {
    // arrange / act
    let (_, with_import) = lint_source(
        "import pandas as pd\nimport pandera\n\ndf = pd.read_csv(\"a.csv\", usecols=[\"a\"])\nprint(df.pandera.schema)\n",
    );
    let (_, without) = lint_source(
        "import pandas as pd\n\ndf = pd.read_csv(\"a.csv\", usecols=[\"a\"])\nprint(df.pandera.schema)\n",
    );

    // assert
    assert_eq!(unknown(&with_import), 0, "errors: {with_import:?}");
    assert_eq!(unknown(&without), 0, "errors: {without:?}");
}
