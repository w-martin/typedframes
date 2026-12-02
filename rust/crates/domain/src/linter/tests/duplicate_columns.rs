use super::*;

fn duplicates(errors: &[LintError]) -> Vec<(usize, usize)> {
    errors
        .iter()
        .filter(|e| e.code == CODE_DUPLICATE_COLUMN)
        .map(|e| (e.line, e.col))
        .collect()
}

#[test]
fn test_should_flag_a_select_that_outputs_a_name_twice() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        df.select(pl.col(\"a\"), pl.col(\"b\").alias(\"a\"))\n";

    // act
    let (_, errors) = lint_source(source);

    // assert: at the second occurrence
    assert_eq!(duplicates(&errors), [(3, 24)], "{errors:?}");
}

#[test]
fn test_should_flag_a_with_columns_that_outputs_a_name_twice() {
    // arrange
    let body = "out = df.with_columns(pl.col(\"a\") * 2, pl.col(\"a\") + 1)\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert_eq!(duplicates(&errors).len(), 1, "{errors:?}");
    assert!(errors.iter().any(|e| e.message.contains("ComputeError")));
}

#[test]
fn test_should_flag_a_with_columns_keyword_that_repeats_a_positional_output() {
    // arrange
    let body = "out = df.with_columns(pl.col(\"b\").alias(\"z\"), z=pl.col(\"a\"))\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert_eq!(duplicates(&errors).len(), 1, "{errors:?}");
}

#[test]
fn test_should_flag_an_aggregation_named_like_a_group_key() {
    // arrange
    let body = "out = df.group_by(\"a\").agg(pl.col(\"b\").alias(\"a\"))\n\
        out2 = df.group_by(\"a\").agg(pl.col(\"b\"), pl.col(\"b\").sum().alias(\"b\"))\n";

    // act
    let errors = lint_polars(body);

    // assert
    let lines: Vec<_> = duplicates(&errors).into_iter().map(|(l, _)| l).collect();
    assert_eq!(lines, [3, 4], "{errors:?}");
}

#[test]
fn test_should_flag_a_join_whose_suffixed_name_the_left_already_has() {
    // arrange
    let source = "import polars as pl\n\
        left = pl.DataFrame({\"id\": [1], \"v\": [1], \"v_right\": [2]})\n\
        right = pl.DataFrame({\"id\": [1], \"v\": [3]})\n\
        out = left.join(right, on=\"id\")\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    assert_eq!(duplicates(&errors).len(), 1, "{errors:?}");
    assert!(errors.iter().any(|e| e.message.contains("'v_right'")));
}

#[test]
fn test_should_flag_a_name_repeated_three_times_once() {
    // arrange
    let body = "out = df.select(\"a\", \"a\", pl.col(\"b\").alias(\"a\"))\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert_eq!(duplicates(&errors).len(), 1, "{errors:?}");
}

#[test]
fn test_should_not_flag_a_with_columns_that_replaces_an_existing_column() {
    // arrange
    let body = "out = df.with_columns(pl.col(\"a\") * 2)\nout2 = df.select(pl.col(\"a\"), pl.col(\"a\").alias(\"c\"))\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert_eq!(duplicates(&errors), [], "{errors:?}");
}

#[test]
fn test_should_not_flag_outputs_it_cannot_name() {
    // arrange
    let body =
        "out = df.select(pl.all(), pl.col(\"a\"))\nout2 = df.select(pl.col(\"a\", \"b\"), \"b\")\n\
        out3 = df.with_columns(pl.col(\"a\").name.suffix(\"_x\"), pl.col(\"a\") * 2)\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert_eq!(duplicates(&errors), [], "{errors:?}");
}

#[test]
fn test_should_not_flag_pandas_frames() {
    // arrange
    let source = "import pandas as pd\nimport polars as pl\n\
        left = pd.DataFrame({\"id\": [1], \"v\": [1], \"v_right\": [2]})\n\
        right = pd.DataFrame({\"id\": [1], \"v\": [3]})\n\
        out = left.join(right, on=\"id\", rsuffix=\"_right\")\n\
        g = left.groupby(\"id\").agg(id=(\"v\", \"sum\"))\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    assert_eq!(duplicates(&errors), [], "{errors:?}");
}

#[test]
fn test_should_not_flag_selects_on_objects_not_known_to_be_polars_frames() {
    // arrange: a pyarrow table, a Spark table and an untyped parameter
    let source = "import polars as pl\nimport pyarrow as pa\n\
        t = pa.table({\"a\": [1], \"b\": [2]})\nout = t.select([\"a\", \"a\"])\nprint(out.column_names)\n\
        s = spark.table(\"t\").select(\"a\", \"a\")\n\
        def f(thing):\n    return thing.select(\"a\", \"a\")\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    assert_eq!(
        errors.iter().map(|e| e.code.as_str()).collect::<Vec<_>>(),
        Vec::<&str>::new(),
        "{errors:?}"
    );
}

#[test]
fn test_should_not_name_a_piped_expression_after_its_receiver() {
    // arrange
    let body = "out = df.select(pl.col(\"a\"), pl.col(\"a\").pipe(doubled))\n\
        w = df.with_columns(pl.col(\"a\").pipe(doubled))\nw[\"a2\"]\n\
        u = df.select(pl.col(\"a\"), pl.col(\"a\").alias(\"b\").meta.undo_aliases())\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert!(
        errors
            .iter()
            .all(|e| e.code != CODE_DUPLICATE_COLUMN && e.code != CODE_UNKNOWN_COLUMN),
        "{errors:?}"
    );
}
