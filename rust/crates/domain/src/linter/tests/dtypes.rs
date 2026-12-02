use super::*;

const POLARS_READING: &str = "from typing import Annotated\nimport polars as pl\n\
    class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
    def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n";

const PANDAS_READING: &str = "from typing import Annotated\nimport pandas as pd\n\
    from typedframes import BaseSchema, Column\n\
    class Reading(BaseSchema):\n    station = Column(type=str)\n    temp = Column(type=float)\n\
    def f(df: Annotated[pd.DataFrame, Reading]) -> None: ...\n";

fn mismatch_lines(source: &str) -> Vec<usize> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .map(|e| e.line)
        .collect()
}

#[test]
fn test_should_flag_a_literal_frame_whose_column_dtype_differs_from_the_schema() {
    // arrange
    let source = format!(
        "{POLARS_READING}f(pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}}))\n\
        df = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nf(df)\n\
        f(pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.5]}}))\n"
    );

    // act
    let (_, errors) = lint_source(&source);

    // assert
    let lines: Vec<_> = errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .map(|e| e.line)
        .collect();
    assert_eq!(lines, [7, 9], "{errors:?}");
    assert!(errors[0]
        .message
        .contains("is Int64, but its schema declares Float64"));
}

#[test]
fn test_should_follow_dtypes_through_casts_selects_renames_and_passthroughs() {
    // arrange
    let source = format!(
        "{POLARS_READING}raw = pl.DataFrame({{\"station\": [\"x\"], \"t\": [1]}})\n\
        fixed = raw.rename({{\"t\": \"temp\"}}).with_columns(pl.col(\"temp\").cast(pl.Float64))\n\
        a = raw.rename({{\"t\": \"temp\"}})\nf(a)\n\
        b = a.with_columns(pl.col(\"temp\").cast(pl.Float64))\nf(b)\n\
        c = a.filter(pl.col(\"temp\") > 0)\nf(c)\n\
        d = a.select(\"station\", pl.col(\"temp\").alias(\"temp\"))\nf(d)\n\
        e = a.cast({{\"temp\": pl.Float64}}).lazy().collect()\nf(e)\n"
    );

    // act / assert: the uncast frames only
    assert_eq!(mismatch_lines(&source), [10, 14, 16]);
}

#[test]
fn test_should_not_claim_a_dtype_an_expression_does_not_certainly_keep() {
    // arrange
    let source = format!(
        "{POLARS_READING}a = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\n\
        b = a.with_columns(pl.col(\"temp\") * 2)\nf(b)\n\
        c = a.with_columns(temp=pl.col(\"temp\").sum() / 2)\nf(c)\n\
        d = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}}, strict=False)\nf(d)\n"
    );

    // act / assert
    assert_eq!(mismatch_lines(&source), Vec::<usize>::new());
}

#[test]
fn test_should_forget_dtypes_once_the_frame_may_have_been_written_to() {
    // arrange
    let source = format!(
        "{PANDAS_READING}import helpers\n\
        a = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\na[\"temp\"] = a[\"temp\"].astype(float)\nf(a)\n\
        b = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nb.loc[:, \"temp\"] = 1.5\nf(b)\n\
        c = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nc.fillna(0.5, inplace=True)\nf(c)\n\
        d = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nhelpers.fix(d)\nf(d)\n\
        e = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nprint(e)\nf(e)\n"
    );

    // act / assert: only the frame nothing wrote to
    assert_eq!(mismatch_lines(&source), [23]);
}

#[test]
fn test_should_read_pandas_dtypes_from_literals_astype_and_read_csv() {
    // arrange
    let source = format!(
        "{PANDAS_READING}\
        f(pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1, 2]}}))\n\
        f(pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1, None]}}))\n\
        f(pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1, 2.5]}}))\n\
        g = pd.read_csv(\"r.csv\", usecols=[\"station\", \"temp\"], dtype={{\"temp\": \"int64\"}})\nf(g)\n\
        h = g.astype({{\"temp\": \"float64\"}})\nf(h)\n"
    );

    // act / assert: a null makes pandas ints float, so line 9 is not claimed
    assert_eq!(mismatch_lines(&source), [8, 12]);
}

#[test]
fn test_should_read_polars_load_and_constructor_schemas() {
    // arrange
    let source = format!(
        "{POLARS_READING}\
        a = pl.read_csv(\"r.csv\", columns=[\"station\", \"temp\"], schema_overrides={{\"temp\": pl.Int32}})\nf(a)\n\
        f(pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}}, schema={{\"station\": pl.String, \"temp\": pl.Float64}}))\n\
        f(pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}}, schema_overrides={{\"temp\": pl.Float64}}))\n"
    );

    // act / assert
    assert_eq!(mismatch_lines(&source), [8]);
}

#[test]
fn test_should_check_a_returned_frames_dtypes() {
    // arrange
    let source = format!(
        "{POLARS_READING}def g() -> Annotated[pl.DataFrame, Reading]:\n\
        \x20   return pl.DataFrame({{\"station\": [\"x\"], \"temp\": [\"warm\"]}})\n"
    );

    // act / assert
    assert_eq!(mismatch_lines(&source), [8]);
}

#[test]
fn test_should_follow_dtypes_through_a_polars_join() {
    // arrange
    let source = format!(
        "{POLARS_READING}left = pl.DataFrame({{\"id\": [1], \"station\": [\"x\"]}})\n\
        right = pl.DataFrame({{\"id\": [1], \"temp\": [1]}})\nf(left.join(right, on=\"id\"))\n\
        joined = left.join(right, on=\"id\")\nf(joined)\n"
    );

    // act / assert: written in place or assigned first
    assert_eq!(mismatch_lines(&source), [9, 11]);
}

#[test]
fn test_should_check_dtypes_declared_in_another_file() {
    // arrange
    let helpers =
        "import polars as pl\n\nclass Reading:\n    station: pl.String\n    temp: pl.Float64\n";
    let main = "from typing import Annotated\nimport polars as pl\nfrom helpers import Reading\n\
        def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        f(pl.DataFrame({\"station\": [\"x\"], \"temp\": [1]}))\n";

    // act
    let (_, errors) = check_against_helpers(helpers, main);

    // assert
    let lines: Vec<_> = errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .map(|e| e.line)
        .collect();
    assert_eq!(lines, [5], "{errors:?}");
}

#[test]
fn test_should_keep_polars_dtypes_across_a_call_but_not_an_in_place_method() {
    // arrange
    let source = format!(
        "{POLARS_READING}from helpers import log\n\
        a = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nlog(a)\nf(a)\n\
        b = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nb.replace_column(1, pl.Series(\"temp\", [1.5]))\nf(b)\n"
    );

    // act / assert
    assert_eq!(mismatch_lines(&source), [10]);
}

#[test]
fn test_should_take_any_integer_width_for_a_python_int_column() {
    // arrange
    let source = "from typing import Annotated\nimport pandas as pd\nimport polars as pl\n\
        from typedframes import BaseSchema, Column\n\
        class Users(BaseSchema):\n    user_id = Column(type=int)\n\
        class Strict:\n    user_id: pl.Int64\n\
        def load(df: Annotated[pd.DataFrame, Users]) -> None: ...\n\
        def strict(df: Annotated[pl.DataFrame, Strict]) -> None: ...\n\
        df = pd.read_csv(\"u.csv\", usecols=[\"user_id\"], dtype={\"user_id\": \"int32\"})\nload(df)\n\
        load(pd.DataFrame({\"user_id\": [1.5]}))\n\
        strict(pl.DataFrame({\"user_id\": [1]}, schema={\"user_id\": pl.Int32}))\n";

    // act / assert: a float is not an int, and pyrefly's own form keeps its exact width
    assert_eq!(mismatch_lines(source), [13, 14]);
}

#[test]
fn test_should_follow_dtypes_a_name_rebinds_to_itself() {
    // arrange: `kept` is still the frame before the `astype`
    let pandas = format!(
        "{PANDAS_READING}df = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\nkept = df\n\
        df = df.astype({{\"temp\": \"float64\"}})\nf(df)\n\
        g = pd.DataFrame({{\"station\": [\"x\"], \"temp\": [\"1\"]}})\n\
        g = g.replace({{\"1\": 1}}).astype(\"float64\")\nf(g)\nf(kept)\n"
    );
    let polars = format!(
        "{POLARS_READING}df = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.5]}})\n\
        df = df.cast({{\"temp\": pl.Int64}})\nf(df)\n"
    );

    // act / assert
    assert_eq!(mismatch_lines(&pandas), [15]);
    assert_eq!(mismatch_lines(&polars), [9]);
}
