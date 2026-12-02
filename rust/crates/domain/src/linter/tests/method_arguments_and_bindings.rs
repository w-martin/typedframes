use super::*;

fn lines_with(source: &str, code: &str) -> Vec<usize> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.code == code)
        .map(|e| e.line)
        .collect()
}

#[test]
fn test_should_check_column_names_polars_methods_look_up() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        df.cast({\"zz\": pl.Int64})\ndf.drop(\"zz\")\ndf.drop(\"zz\", strict=False)\n\
        df.drop_nulls(subset=[\"zz\"])\ndf.top_k(1, by=\"zz\")\ndf.unpivot(index=\"zz\")\n\
        df.get_column(\"zz\")\ndf.item(0, \"zz\")\ndf.partition_by(\"zz\")\n\
        df.pivot(on=\"zz\", index=\"a\", values=\"b\")\ndf.select(pl.col(\"a\").sort_by(\"zz\"))\n\
        df.lazy().drop(\"zz\")\ndf.unique(subset=\"a\")\n";

    // act / assert: `strict=False` ignores a missing name
    assert_eq!(
        lines_with(source, CODE_UNKNOWN_COLUMN),
        [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    );
}

#[test]
fn test_should_check_column_names_pandas_methods_look_up() {
    // arrange
    let source = "import pandas as pd\np = pd.DataFrame({\"a\": [1, 2]})\n\
        p.astype({\"zz\": int})\np.astype({\"zz\": int}, errors=\"ignore\")\np.dropna(subset=[\"zz\"])\n\
        p.set_index(\"zz\")\np.nlargest(1, \"zz\")\np.rename(columns={\"zz\": \"y\"}, errors=\"raise\")\n\
        p.rename(columns={\"zz\": \"y\"})\n";

    // act / assert
    assert_eq!(lines_with(source, CODE_UNKNOWN_COLUMN), [3, 5, 6, 7, 8]);
}

#[test]
fn test_should_keep_the_keyword_outputs_of_an_assigned_select() {
    // arrange
    let source = "import polars as pl\nsrc = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        x = src.select(pl.col(\"a\"), b=pl.col(\"b\"))\nx[\"b\"]\nx[\"zz\"]\n";

    // act / assert
    assert_eq!(lines_with(source, CODE_UNKNOWN_COLUMN), [5]);
}

#[test]
fn test_should_know_the_order_of_appended_aggregated_and_stacked_frames() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\nclass R:\n    a: pl.Int64\n    b: pl.Int64\n\
        def f(df: Annotated[pl.DataFrame, R]) -> None: ...\n\
        src = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        f(src.drop(\"a\").with_columns(a=pl.lit(1)))\nf(src.with_columns(a=pl.lit(1)))\n\
        f(src.group_by(\"b\").agg(pl.col(\"a\").max()))\n\
        f(pl.concat([src.select(\"b\"), src.select(\"a\")], how=\"horizontal\"))\n\
        f(src.select(\"b\").hstack(src.select(\"a\")))\n\
        f(pl.read_csv(\"x.csv\", columns=[\"b\", \"a\"]))\nf(pl.from_dict({\"b\": [1], \"a\": [2]}))\n";

    // act / assert: replacing `a` keeps it in place
    assert_eq!(
        lines_with(source, CODE_COLUMN_ORDER_MISMATCH),
        [8, 10, 11, 12, 13, 14]
    );
}

#[test]
fn test_should_check_star_parameters_class_calls_and_string_annotations() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\nclass R:\n    r: pl.Int64\n\
        def star(*frames: Annotated[pl.DataFrame, R]) -> None: ...\n\
        def kw(**frames: Annotated[pl.DataFrame, R]) -> None: ...\n\
        def quoted(df: \"Annotated[pl.DataFrame, R] | None\" = None) -> None: ...\n\
        class Base:\n    @staticmethod\n    def run(df: Annotated[pl.DataFrame, R]) -> None: ...\n\
        \x20   def m(self, df: Annotated[pl.DataFrame, R]) -> None: ...\n\
        class Child(Base):\n    pass\n\
        s = pl.DataFrame({\"s\": [1]})\nb = Base()\n\
        star(s)\nkw(a=s)\nquoted(s)\nChild.run(s)\nBase.m(b, s)\n";

    // act / assert
    assert_eq!(
        lines_with(source, CODE_MISSING_COLUMN),
        [16, 17, 18, 19, 20]
    );
}

#[test]
fn test_should_not_flag_a_null_column_stacked_under_a_typed_one_or_an_empty_default() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
        b = pl.DataFrame({\"k\": [1]})\nn = pl.DataFrame({\"k\": [None]}, schema={\"k\": pl.Null})\n\
        out = pl.concat([b, n])\n\
        class Bundle:\n    frame: Annotated[pl.DataFrame, Reading] = pl.DataFrame()\n\
        pl.Series(\"a\", [b\"x\"], dtype=pl.Date)\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    assert!(errors.is_empty(), "{errors:?}");
}
