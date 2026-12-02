use super::*;

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors.iter().map(|e| (e.line, e.code.clone())).collect()
}

#[test]
fn test_should_flag_pandas_merges_and_joins_that_raise() {
    // arrange
    let source = "import pandas as pd\n\
        l = pd.DataFrame({\"k\": [1], \"a\": [1]})\nr = pd.DataFrame({\"k\": [\"1\"], \"b\": [2]})\n\
        l.merge(r, on=\"k\")\npd.merge(l, r, on=\"k\", how=\"left\")\nl.merge(r, how=\"cross\")\nl.merge(r)\n\
        s = pd.DataFrame({\"k\": [1], \"a\": [2]})\n\
        l.merge(s, on=\"k\", suffixes=(None, None))\nl.merge(s, on=\"k\")\n\
        l.join(s, on=\"k\")\nl.join(s, on=\"k\", rsuffix=\"_r\")\nl.join(pd.DataFrame({\"b\": [2]}))\n\
        l.join(s, suffixes=(\"\", \"_r\"))\nl.join(s, suffixes=(None, None))\n";

    // act / assert
    let mismatch = CODE_COLUMN_TYPE_MISMATCH.to_string();
    let duplicate = CODE_DUPLICATE_COLUMN.to_string();
    assert_eq!(
        codes(source),
        [
            (4, mismatch.clone()),
            (5, mismatch.clone()),
            (7, mismatch),
            (9, duplicate.clone()),
            (11, duplicate.clone()),
            (15, duplicate)
        ]
    );
}

#[test]
fn test_should_leave_a_join_alone_where_the_frame_may_be_polars() {
    // arrange: polars suffixes the right-hand names itself
    let source = "import pandas as pd\nimport polars as pl\n\
        l = pd.DataFrame({\"k\": [1], \"a\": [1]})\ns = pd.DataFrame({\"k\": [1], \"a\": [2]})\nl.join(s, on=\"k\")\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}
