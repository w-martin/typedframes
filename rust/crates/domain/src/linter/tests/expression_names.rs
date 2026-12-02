use super::*;

#[test]
fn test_should_track_the_columns_of_a_with_columns_of_unaliased_expressions() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        w = df.with_columns(pl.col(\"a\") * 2, (pl.col(\"a\") + pl.col(\"b\")).alias(\"s\"))\n\
        w[\"a\"]\nw[\"s\"]\nw[\"q\"]\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    let flagged: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(flagged, [(6, CODE_UNKNOWN_COLUMN)], "{errors:?}");
}

#[test]
fn test_should_warn_on_an_arithmetic_sibling_read_of_a_column_another_expression_creates() {
    // arrange
    let source = "import polars as pl\ndf = pl.read_parquet(\"e.parquet\")\n\
        df = df.with_columns(pl.col(\"b\").alias(\"a\"), pl.col(\"a\") * 2)\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    assert!(
        errors
            .iter()
            .any(|e| e.code == CODE_READ_BEFORE_ASSIGNMENT && e.message.contains("'a'")),
        "{errors:?}"
    );
}

#[test]
fn test_should_track_a_select_of_comparisons_and_whens() {
    // arrange
    let body = "out = df.select(pl.col(\"a\") > 1, pl.when(pl.col(\"a\") > 0).then(pl.col(\"b\")).otherwise(0), 2 * pl.col(\"a\"))\n\
        out[\"a\"]\nout[\"b\"]\nout[\"literal\"]\nout[\"zz\"]\n";

    // act
    let errors = lint_polars(body);

    // assert
    let flagged: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(flagged, [(7, CODE_UNKNOWN_COLUMN)], "{errors:?}");
}

#[test]
fn test_should_not_narrow_a_select_of_a_multi_column_pl_col_to_its_first_name() {
    // arrange
    let body = "out = df.select(pl.col(\"a\", \"b\"))\nout[\"b\"]\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "{errors:?}"
    );
}

#[test]
fn test_should_read_a_rebinding_selects_columns_off_the_frame_before_it() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        df = df.select(pl.col(\"a\").alias(\"z\"))\ndf[\"z\"]\n\
        g = pl.DataFrame({\"a\": [1]})\ng = g.select(pl.col(\"aa\").alias(\"z\"))\n";

    // act
    let (_, errors) = lint_source(source);

    // assert: the typo is still caught, against the frame it was read from
    let flagged: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(flagged, [(6, CODE_UNKNOWN_COLUMN)], "{errors:?}");
    assert!(errors[0].message.contains("'aa'"));
}

#[test]
fn test_should_not_read_a_wildcard_or_regex_pl_col_as_a_column() {
    // arrange
    let body = "out = df.select(pl.col(\"*\"))\nout2 = df.select(pl.col(\"^a.*$\"))\n";

    // act
    let errors = lint_polars(body);

    // assert
    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "{errors:?}"
    );
}
