use super::*;

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.severity == "error")
        .map(|e| (e.line, e.code.clone()))
        .collect()
}

fn unknown(lines: &[usize]) -> Vec<(usize, String)> {
    lines
        .iter()
        .map(|l| (*l, CODE_UNKNOWN_COLUMN.to_string()))
        .collect()
}

#[test]
fn test_should_read_the_columns_of_common_reductions() {
    // arrange: each reads a column it has, then one it lacks
    let source =
        "import pandas as pd\ndf = pd.DataFrame({\"k\": [\"x\"], \"v\": [1], \"w\": [2]})\n\
        a = df.set_index(\"k\").reset_index()\na[\"k\"]\na[\"zz\"]\n\
        b = df[\"k\"].value_counts().reset_index()\nb[\"count\"]\nb[\"zz\"]\n\
        c = df.groupby(\"k\").v.sum().reset_index()\nc[\"v\"]\nc[\"w\"]\n\
        d = df.groupby(\"k\", as_index=False)[\"v\"].sum()\nd[\"k\"]\nd[\"w\"]\n\
        e = df.groupby(\"k\").sum().reset_index()\ne[\"w\"]\ne[\"zz\"]\n";

    // act / assert
    assert_eq!(codes(source), unknown(&[5, 8, 11, 14, 17]));
}

#[test]
fn test_should_check_the_rows_of_a_loop_over_a_frame() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"k\": [\"x\"], \"v\": [1]})\n\
        for _, row in df.iterrows():\n    row[\"k\"]\n    row[\"zz\"]\n\
        for row in df.itertuples():\n    row.k\n    row.Index\n    row.zz\n\
        for _, row in df.iterrows():\n    row = {\"zz\": 1}\n    row[\"zz\"]\n";

    // act / assert
    assert_eq!(codes(source), unknown(&[5, 9]));
}

#[test]
fn test_should_flag_an_accessor_the_column_dtype_lacks() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"v\": [1], \"s\": [\"x\"]})\n\
        df[\"v\"].str.lower()\ndf[\"s\"].dt.year\ndf[\"s\"].str.lower()\n";

    // act / assert
    let mismatch = CODE_COLUMN_TYPE_MISMATCH.to_string();
    assert_eq!(codes(source), [(3, mismatch.clone()), (4, mismatch)]);
}

#[test]
fn test_should_follow_what_a_constructor_and_a_while_test_make_certain() {
    // arrange: `**extra` adds unknown columns; a `while` ends once its test fails
    let source = "import polars as pl\nextra = {\"x\": [1]}\n\
        a = pl.DataFrame({\"a\": [1], **extra})\na[\"x\"]\n\
        pl.Series(\"s\", [300], pl.Int8)\n\
        b = pl.DataFrame({\"a\": [1], \"b\": [2]})\nwhile \"a\" in b.columns:\n    b = b.drop(\"a\")\n\
        b[\"b\"]\nb[\"a\"]\n";

    // act / assert
    assert_eq!(
        codes(source),
        [
            (5, CODE_COLUMN_TYPE_MISMATCH.to_string()),
            (10, CODE_UNKNOWN_COLUMN.to_string())
        ]
    );
}

#[test]
fn test_should_leave_a_row_alone_where_a_lambda_hides_it_or_a_store_adds_to_it() {
    // arrange: a keyword column gets a positional field in `itertuples`, so it is not checked
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1], \"class\": [2]})\n\
        other = pd.DataFrame({\"zz\": [1]})\n\
        for _, row in df.iterrows():\n    other.apply(lambda row: row[\"zz\"], axis=1)\n\
        for _, row in df.iterrows():\n    row[\"new\"] = 1\n    row[\"new\"]\n\
        for row in df.itertuples():\n    row._2\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}
