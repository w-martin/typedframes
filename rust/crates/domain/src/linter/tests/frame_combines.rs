use super::*;

fn found(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors.iter().map(|e| (e.line, e.code.clone())).collect()
}

fn at(line: usize, code: &str) -> (usize, String) {
    (line, code.to_string())
}

#[test]
fn test_should_flag_join_keys_of_different_kinds() {
    // arrange: integer widths and float widths join; an int and a str do not
    let source = "import polars as pl\n\
        left = pl.DataFrame({\"k\": [1], \"v\": [1.0]})\nright = pl.DataFrame({\"k\": [\"1\"], \"w\": [3]})\n\
        a = left.join(right, on=\"k\")\n\
        narrow = pl.DataFrame({\"k\": [1]}, schema={\"k\": pl.Int32})\nb = left.join(narrow, on=\"k\")\n";

    // act / assert
    assert_eq!(found(source), [at(4, CODE_COLUMN_TYPE_MISMATCH)]);
}

#[test]
fn test_should_flag_vertical_stacks_of_frames_that_differ() {
    // arrange
    let source = "import polars as pl\n\
        a = pl.DataFrame({\"k\": [1], \"v\": [1]})\n\
        pl.concat([a, pl.DataFrame({\"k\": [\"x\"], \"v\": [1]})])\n\
        pl.concat([a, pl.DataFrame({\"k\": [1], \"w\": [1]})])\n\
        pl.concat([a, pl.DataFrame({\"v\": [1], \"k\": [1]})])\n\
        a.vstack(pl.DataFrame({\"k\": [1.5], \"v\": [1]}))\n\
        pl.concat([a, pl.DataFrame({\"k\": [2], \"v\": [3]})])\n\
        pl.concat([a, pl.DataFrame({\"w\": [1]})], how=\"diagonal\")\n";

    // act / assert
    assert_eq!(
        found(source),
        [
            at(3, CODE_COLUMN_TYPE_MISMATCH),
            at(4, CODE_MISSING_COLUMN),
            at(5, CODE_COLUMN_ORDER_MISMATCH),
            at(6, CODE_COLUMN_TYPE_MISMATCH)
        ]
    );
}

#[test]
fn test_should_flag_more_ways_of_repeating_a_name() {
    // arrange
    let source = "import polars as pl\n\
        df = pl.DataFrame({\"a\": [1], \"b\": [2]})\nother = pl.DataFrame({\"a\": [3]})\n\
        r1 = df.rename({\"a\": \"b\"})\nr2 = df.rename({\"a\": \"b\", \"b\": \"a\"})\n\
        h = df.hstack(other)\nc = pl.concat([df, other], how=\"horizontal\")\n\
        s = pl.DataFrame([[1], [2]], schema=[\"a\", \"a\"])\n\
        k = pl.DataFrame({\"k\": [1], \"k_right\": [1]})\nf = k.join(pl.DataFrame({\"k\": [1]}), on=\"k\", how=\"full\")\n\
        g = df.group_by(pl.col(\"a\") // 10).agg(pl.col(\"a\").sum())\n";

    // act
    let lines: Vec<usize> = found(source)
        .into_iter()
        .filter(|(_, c)| c == CODE_DUPLICATE_COLUMN)
        .map(|(l, _)| l)
        .collect();

    // assert: swapping two names is fine
    assert_eq!(lines, [4, 6, 7, 8, 10, 11]);
}

#[test]
fn test_should_check_constructor_data_against_its_schema_and_shape() {
    // arrange
    let source = "import polars as pl\n\
        pl.DataFrame({\"a\": [\"x\"]}, schema={\"a\": pl.Int64})\n\
        pl.DataFrame({\"a\": [\"x\"]}, schema_overrides={\"a\": pl.Int64})\n\
        pl.DataFrame({\"a\": [1]}, schema={\"a\": pl.Float64})\n\
        pl.DataFrame({\"a\": [1000]}, schema={\"a\": pl.Int8})\n\
        pl.DataFrame({\"a\": [\"x\"]}, schema={\"a\": pl.Int64}, strict=False)\n\
        pl.LazyFrame({\"a\": [1, \"x\"]})\npl.from_dict({\"a\": [1, \"x\"]})\npl.Series(\"a\", [1, \"x\"])\n\
        pl.Series([2.5, 1])\n\
        pl.DataFrame({\"a\": [1, 2], \"b\": [1]})\npl.DataFrame({\"a\": [1, 2], \"b\": 1})\n\
        pl.DataFrame({\"a\": [1], \"b\": [2]}, schema=[\"x\"])\n";

    // act / assert: 1000 is out of Int8's range
    assert_eq!(
        found(source),
        [
            at(2, CODE_COLUMN_TYPE_MISMATCH),
            at(3, CODE_COLUMN_TYPE_MISMATCH),
            at(5, CODE_COLUMN_TYPE_MISMATCH),
            at(7, CODE_COLUMN_TYPE_MISMATCH),
            at(8, CODE_COLUMN_TYPE_MISMATCH),
            at(9, CODE_COLUMN_TYPE_MISMATCH),
            at(11, CODE_COLUMN_LENGTH_MISMATCH),
            at(13, CODE_COLUMN_LENGTH_MISMATCH)
        ]
    );
}

#[test]
fn test_should_track_the_columns_of_a_lazy_frame_literal() {
    // arrange
    let source = "import polars as pl\nlf = pl.LazyFrame({\"a\": [1]})\nlf.select(\"b\")\n";

    // act / assert
    assert_eq!(found(source), [at(3, CODE_UNKNOWN_COLUMN)]);
}

#[test]
fn test_should_follow_dtypes_through_chains_concat_aggregation_and_untracked_loads() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
        def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        raw = pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\n\
        f(raw.filter(pl.col(\"temp\") > 0).select(\"station\", \"temp\"))\n\
        f(pl.concat([raw, raw]))\n\
        f(raw.group_by(\"station\").agg(pl.col(\"temp\").max()))\n\
        f(raw.group_by(\"station\").agg(pl.col(\"temp\")))\n\
        lf = pl.scan_csv(\"r.csv\", schema_overrides={\"temp\": pl.Int64})\nf(lf.collect())\n\
        f(raw.fill_null(0))\n";

    // act
    let lines: Vec<usize> = found(source)
        .into_iter()
        .filter(|(_, c)| c == CODE_COLUMN_TYPE_MISMATCH)
        .map(|(l, _)| l)
        .collect();

    // assert: a bare column in `agg` is a list, and a fill value may widen the dtype
    assert_eq!(lines, [8, 9, 10, 13]);
}

#[test]
fn test_should_follow_pandas_dtypes_through_selections_concat_and_merge() {
    // arrange
    let source = "from typing import Annotated\nimport pandas as pd\nfrom typedframes import BaseSchema, Column\n\
        class Reading(BaseSchema):\n    station = Column(type=str)\n    temp = Column(type=float)\n\
        def f(df: Annotated[pd.DataFrame, Reading]) -> None: ...\n\
        a = pd.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\n\
        f(a.loc[a[\"temp\"] > 0])\nf(a[[\"station\", \"temp\"]])\nf(pd.concat([a, a]))\n\
        keys = pd.DataFrame({\"station\": [\"x\"], \"k\": [1]})\nf(keys.merge(a, on=\"station\"))\n\
        f(keys.merge(a, on=\"station\", how=\"left\"))\nf(a.head())\n";

    // act
    let lines: Vec<usize> = found(source)
        .into_iter()
        .filter(|(_, c)| c == CODE_COLUMN_TYPE_MISMATCH)
        .map(|(l, _)| l)
        .collect();

    // assert: handing `a` to `f`, which never writes to it, keeps its dtypes; a left merge may
    // fill with NaN
    assert_eq!(lines, [9, 10, 11, 13, 15]);
}
