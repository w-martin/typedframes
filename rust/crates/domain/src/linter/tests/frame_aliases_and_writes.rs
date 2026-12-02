use super::*;

const PANDAS_READING: &str = "from typing import Annotated\nimport pandas as pd\n\
    from typedframes import BaseSchema, Column\n\
    class Reading(BaseSchema):\n    station = Column(type=str)\n    temp = Column(type=float)\n\
    def f(df: Annotated[pd.DataFrame, Reading]) -> None: ...\n";

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors.iter().map(|e| (e.line, e.code.clone())).collect()
}

#[test]
fn test_should_forget_dtypes_of_a_frame_written_through_a_loop_over_a_list_of_frames() {
    // arrange: the tutorial `combine = [train, test]` loop casts both frames
    let source = format!(
        "{PANDAS_READING}train = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\n\
        test = pd.DataFrame({{\"station\": [\"y\"], \"temp\": [2]}})\n\
        for d in [train, test]:\n    d[\"temp\"] = d[\"temp\"].astype(float)\nf(train)\n\
        combine = [train, test]\nf(test)\n"
    );

    // act / assert
    assert_eq!(codes(&source), []);
}

#[test]
fn test_should_forget_dtypes_of_a_frame_written_through_an_alias_or_a_writing_helper() {
    // arrange
    let source = format!(
        "{PANDAS_READING}def fix(d):\n    e = d\n    e[\"temp\"] = e[\"temp\"].astype(float)\n\
        def fix_all(*ds):\n    for d in ds:\n        d[\"temp\"] = d[\"temp\"].astype(float)\n\
        a = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nb = a\nb[\"temp\"] = b[\"temp\"].astype(float)\nf(a)\n\
        c = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nfix(c)\nf(c)\n\
        g = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nfix_all(g)\nf(g)\n"
    );

    // act / assert
    assert_eq!(codes(&source), []);
}

#[test]
fn test_should_keep_dtypes_through_a_library_call_that_takes_a_list() {
    // arrange: `pd.concat([a, a])` does not keep `a`
    let source = format!(
        "{PANDAS_READING}a = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nb = pd.concat([a, a])\nf(a)\n"
    );

    // act / assert
    assert_eq!(
        codes(&source),
        [(10, CODE_COLUMN_TYPE_MISMATCH.to_string())]
    );
}

#[test]
fn test_should_follow_a_pandas_alias_until_either_name_is_written_to() {
    // arrange
    let source = "import pandas as pd\nsrc = pd.DataFrame({\"a\": [1]})\nw = src\nw[\"zz\"]\n\
        w[\"new\"] = 1\nsrc[\"new\"]\nw[\"new\"]\n";

    // act / assert: after the write through `w`, `src` is no longer followed
    assert_eq!(codes(source), [(4, CODE_UNKNOWN_COLUMN.to_string())]);
}

#[test]
fn test_should_not_use_dtypes_a_closure_reads_when_called() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
        def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        df = pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\n\
        def later():\n    f(df)\n\
        df = df.cast({\"temp\": pl.Float64})\nlater()\n";

    // act / assert
    assert_eq!(codes(source), []);
}

#[test]
fn test_should_forget_columns_after_a_polars_in_place_edit() {
    // arrange
    let source = "import polars as pl\na = pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\n\
        a.insert_column(1, pl.Series(\"temp2\", [1.5]))\na.drop_in_place(\"temp\")\n\
        a = a.rename({\"temp2\": \"temp\"})\n";

    // act / assert
    assert_eq!(codes(source), []);
}

#[test]
fn test_should_forget_polars_dtypes_handed_to_a_function_of_this_file_that_edits_in_place() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
        def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        def fix(d):\n    d.replace_column(1, pl.Series(\"temp\", [1.5]))\n\
        a = pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\nfix(a)\nf(a)\n\
        b = pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]})\nprint(b)\nf(b)\n";

    // act / assert
    assert_eq!(codes(source), [(14, CODE_COLUMN_TYPE_MISMATCH.to_string())]);
}
