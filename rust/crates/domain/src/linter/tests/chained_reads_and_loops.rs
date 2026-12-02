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
fn test_should_check_a_column_of_a_frame_no_name_holds() {
    // arrange: a column of a series (`df["a"]["x"]`) and a reset index are no frame columns
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1], \"b\": [2]})\n\
        df.sort_values(\"a\")[\"zz\"]\ndf[df[\"a\"] > 1][\"zz\"]\ndf.head()[\"b\"]\n\
        df[\"a\"][\"x\"]\ndf.groupby(\"a\")[\"b\"]\ndf.rename(columns={\"a\": \"x\"})[\"x\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [3, 4]);
}

#[test]
fn test_should_check_each_case_of_a_match_from_the_state_before_it() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\nmatch kind:\n\
        \x20   case 1:\n        df[\"zz\"]\n        df = df.drop(\"b\")\n    case _:\n        df = df.drop(\"b\")\n\
        df[\"b\"]\n";

    // act / assert: every case drops `b`, and the wildcard leaves no other way past
    assert_eq!(unknown_lines(source), [5, 9]);
}

#[test]
fn test_should_check_the_columns_more_methods_and_expressions_name() {
    // arrange
    let source = "import polars as pl\nimport pandas as pd\n\
        d = pl.DataFrame({\"a\": [1], \"t\": [1]})\np = pd.DataFrame({\"a\": [1], \"b\": [2]})\n\
        d.filter(zz=1)\nd.get_column_index(\"zz\")\nd.rows_by_key(key=\"zz\")\n\
        d.upsample(time_column=\"zz\", every=\"1d\")\nd.select(pl.col(\"a\", \"zz\"))\n\
        d.select(pl.struct([\"a\", \"zz\"]))\nd.select(pl.sum_horizontal(\"a\", \"zz\"))\n\
        d.select(pl.concat_str([\"a\", \"zz\"], separator=\"-\"))\n\
        p.duplicated(subset=[\"zz\"])\np.groupby(\"a\").agg({\"zz\": \"sum\"})\np.at[0, \"zz\"]\n\
        d.select(pl.col(\"^a.*$\"), pl.concat_str([\"a\", \"t\"]))\np.groupby(\"a\").agg({\"b\": \"sum\"})\n";

    // act / assert
    assert_eq!(unknown_lines(source), (5..=15).collect::<Vec<usize>>());
}

#[test]
fn test_should_check_a_read_every_iteration_of_a_literal_loop_reaches() {
    // arrange: a guard, a `continue`, a rebinding or a filter may keep a read from running
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        for c in [\"a\", \"zz\"]:\n    df[c]\n\
        [df[c] for c in [\"b\", \"yy\"]]\n\
        for c in [\"a\", \"zz\"]:\n    if c in df.columns:\n        df[c]\n\
        for c in [\"a\", \"zz\"]:\n    x = df[c] if c in df.columns else None\n\
        for c in [\"a\", \"zz\"]:\n    if c == \"zz\":\n        continue\n    df[c]\n\
        for c in [\"a\", \"zz\"]:\n    c = \"a\"\n    df[c]\n\
        [df[c] for c in [\"a\", \"zz\"] if c in df.columns]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [4, 5]);
}

#[test]
fn test_should_bind_a_name_an_assignment_expression_gives_a_frame() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        if (d2 := df.drop(\"b\")) is not None:\n    d2[\"b\"]\n    d2[\"a\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [4]);
}

#[test]
fn test_should_follow_a_loop_over_a_list_of_frames_through_each_frame() {
    // arrange: the notebook shape, a list bound first, a dict's items, and `at` adding a column
    let source = "import pandas as pd\n\
        train = pd.DataFrame({\"a\": [1]})\ntest = pd.DataFrame({\"a\": [2]})\n\
        combine = [train, test]\nfor d in combine:\n    d[\"b\"] = d[\"a\"] + 1\n\
        for name, d in {\"x\": train, \"y\": test}.items():\n    d[\"c\"] = 1\n\
        train[\"b\"]\ntest[\"c\"]\ntest[\"zz\"]\n\
        for d in (train, test):\n    d.drop(columns=[\"a\"], inplace=True)\ntrain[\"a\"]\n\
        e = pd.DataFrame({\"a\": [1]})\ne.at[0, \"n\"] = 5\ne[\"n\"]\n";

    // act / assert
    assert_eq!(unknown_lines(source), [11, 14]);
}
