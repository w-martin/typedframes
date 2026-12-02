use super::*;

fn unknown_lines(source: &str) -> Vec<usize> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .map(|e| e.line)
        .collect()
}

#[test]
fn test_should_visit_each_branch_from_the_state_before_the_if() {
    // arrange: the `else` branch never ran the `elif` branch's `set_index`
    let source = "import pandas as pd\ndef t(kind):\n    df = pd.DataFrame({\"x\": [1], \"y\": [2]})\n\
        \x20   if kind == \"range\":\n        keys = [\"x\"]\n\
        \x20   elif kind == \"single\":\n        df = df.set_index(\"x\")\n\
        \x20   else:\n        df[\"x2\"] = df[\"x\"]\n        df = df.set_index([\"x\", \"x2\"])\n    return df\n";

    // act / assert
    assert_eq!(unknown_lines(source), Vec::<usize>::new());
}

#[test]
fn test_should_flag_after_an_if_only_a_column_every_path_lacks() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1], \"b\": [2], \"c\": [3]})\n\
        if flag:\n    df = df.drop(columns=[\"a\"])\nelse:\n    df = df.drop(columns=[\"a\", \"b\"])\n\
        df[\"a\"]\ndf[\"b\"]\ndf[\"c\"]\n\
        g = pd.DataFrame({\"a\": [1]})\nif flag:\n    g = g.drop(columns=[\"a\"])\ng[\"a\"]\n";

    // act / assert: `b` is there when the first branch ran, `a` in `g` when the `if` did not
    assert_eq!(unknown_lines(source), [7]);
}

#[test]
fn test_should_still_check_reads_inside_each_branch() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1]})\n\
        if flag:\n    df[\"aa\"]\nelif other:\n    df = df.rename(columns={\"a\": \"b\"})\n    df[\"a\"]\nelse:\n    df[\"a\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [4, 7]);
}

#[test]
fn test_should_not_track_a_name_one_path_leaves_without_a_frame() {
    // arrange: on one path `obj` is a Series, whose `flags` is an attribute, not a column
    let source = "import pandas as pd\nobj = pd.DataFrame({\"A\": [1, 2]})\n\
        if series:\n    obj = obj[\"A\"]\nobj.flags\nobj[\"zz\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), Vec::<usize>::new());
}

#[test]
fn test_should_count_the_loop_that_may_not_run() {
    // arrange: `items` may be empty; the literal loop and `while True` run at least once
    let source = "import pandas as pd\n\
        a = pd.DataFrame({\"x\": [1], \"y\": [1]})\nfor i in items:\n    a = a.drop(columns=[\"x\"])\na[\"x\"]\n\
        b = pd.DataFrame({\"x\": [1], \"y\": [1]})\nfor c in [\"q\"]:\n    b = b.drop(columns=[\"x\"])\nb[\"x\"]\n\
        c = pd.DataFrame({\"x\": [1], \"y\": [1]})\nwhile more():\n    c = c.drop(columns=[\"x\"])\nc[\"x\"]\n\
        d = pd.DataFrame({\"x\": [1], \"y\": [1]})\nwhile True:\n    d = d.drop(columns=[\"x\"])\n    break\nd[\"x\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [9, 18]);
}

#[test]
fn test_should_start_an_except_from_any_point_the_try_could_stop() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1], \"b\": [2]})\n\
        try:\n    df = df.drop(columns=[\"a\"])\n    df = df.rename(columns={\"b\": \"c\"})\n\
        except ValueError:\n    df[\"a\"]\n    df[\"zz\"]\ndf[\"b\"]\ndf[\"zz\"]\n";

    // act / assert: `a` is there if the first statement raised; `b` if the handler ran
    assert_eq!(unknown_lines(source), [8, 10]);
}

#[test]
fn test_should_not_read_a_frame_attribute_as_a_column() {
    // arrange
    let source = "import pandas as pd\nimport polars as pl\ndf = pd.DataFrame({\"a\": [1]})\n\
        df.style\ndf.plot\ndf.attrs\ndf.flags\ndf.at\ndf.emial\n\
        p = pl.DataFrame({\"a\": [1]})\np.flags\np.plot\n";

    // act / assert
    assert_eq!(unknown_lines(source), [9]);
}

#[test]
fn test_should_keep_a_frame_a_raising_or_returning_path_never_reaches_past() {
    // arrange: each other path raises, exits, returns or never binds `df`
    let source = "import sys\nimport polars as pl\n\
        try:\n    a = pl.DataFrame({\"x\": [1]})\nexcept Exception:\n    raise\na[\"zz\"]\n\
        try:\n    b = pl.DataFrame({\"x\": [1]})\nexcept Exception:\n    sys.exit(1)\nb[\"zz\"]\n\
        if mode == \"c\":\n    c = pl.DataFrame({\"x\": [1]})\nelif mode == \"d\":\n    c = pl.DataFrame({\"x\": [2]})\nc[\"zz\"]\n\
        def f(flag):\n    if flag:\n        raise ValueError\n    else:\n        d = pl.DataFrame({\"x\": [1]})\n    return d[\"zz\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [7, 12, 17, 23]);
}

#[test]
fn test_should_not_track_a_name_another_path_bound_to_something_else() {
    // arrange: `df` holds an unknown value, or a parameter, on the path that skips the `if`
    let source = "import polars as pl\ndf = load()\nif flag:\n    df = pl.DataFrame({\"x\": [1]})\ndf[\"zz\"]\n\
        def f(frame):\n    if flag:\n        frame = pl.DataFrame({\"x\": [1]})\n    return frame[\"zz\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), Vec::<usize>::new());
}

#[test]
fn test_should_take_break_and_continue_paths_to_the_end_of_the_loop() {
    // arrange: the `break` leaves `b` before the drop; a `return` guards the added column
    let source = "import polars as pl\n\
        a = pl.DataFrame({\"x\": [1], \"y\": [2]})\nwhile True:\n    if done:\n        break\n    a = a.drop(\"y\")\na[\"y\"]\n\
        b = pl.DataFrame({\"x\": [1], \"y\": [2]})\nfor i in items:\n    if i:\n        continue\n    b = b.drop(\"y\")\nb[\"y\"]\n\
        def f(c, flag):\n    c = pl.DataFrame({\"x\": [1]})\n    if flag:\n        c = c.with_columns(z=pl.lit(1))\n        return c\n    return c[\"z\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [19]);
}

#[test]
fn test_should_check_a_loop_body_against_what_an_earlier_iteration_left() {
    // arrange: the second iteration reads `c`, which the first added
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        for i in range(2):\n    if i == 1:\n        df[\"c\"]\n    df = df.with_columns(c=pl.lit(1))\n    df[\"zz\"]\n\
        other = pl.read_csv(\"x.csv\")\n";

    // act
    let (linter, errors) = lint_source(source);

    // assert: one report per read, and the frames counted as for one visit (the
    // `with_columns` result counts as its own)
    let lines: Vec<usize> = errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .map(|e| e.line)
        .collect();
    assert_eq!(lines, [7]);
    assert_eq!(linter.dataframes_total, 3);
}

#[test]
fn test_should_follow_each_value_of_a_short_literal_loop_in_turn() {
    // arrange: the "b" pass continues, the "c" pass drops `b`; a guard on known columns, and
    // the code after a `continue`, never run for a missing name
    let source = "import polars as pl\n\
        df = pl.DataFrame({\"a\": [1], \"b\": [2], \"c\": [3]})\n\
        for col in [\"b\", \"c\"]:\n    if col == \"b\":\n        continue\n    df = df.drop(\"b\")\n\
        df[\"b\"]\n\
        g = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        for col in [\"a\", \"zz\"]:\n    if col in g.columns:\n        g[col]\n    if col == \"zz\":\n        continue\n    g[col]\n\
        h = pl.DataFrame({\"a\": [1]})\n\
        for col in [\"x\", \"y\"]:\n    h = h.with_columns(pl.lit(1).alias(col))\nh[\"x\"]\nh[\"zz\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [7, 19]);
}
