use super::*;

fn mismatches(source: &str) -> Vec<(usize, usize)> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .map(|e| (e.line, e.col))
        .collect()
}

#[test]
fn test_should_flag_a_str_element_in_a_column_that_starts_as_int() {
    // arrange
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1, \"x\"]})\n";

    // act
    let (_, errors) = lint_source(source);

    // assert: at the element that does not fit
    let found: Vec<_> = errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .collect();
    assert_eq!(found.len(), 1, "{errors:?}");
    assert_eq!((found[0].line, found[0].col), (2, 29));
    assert!(found[0].message.contains("an int, so this str"));
}

#[test]
fn test_should_flag_a_float_after_an_int_but_not_an_int_after_a_float() {
    // arrange
    let source = "import polars as pl\n\
        pl.DataFrame({\"a\": [None, 1, 2.5]})\n\
        pl.DataFrame({\"a\": [2.5, 1, True], \"b\": (1, True)})\n";

    // act / assert
    assert_eq!(mismatches(source), [(2, 30)]);
}

#[test]
fn test_should_not_flag_a_column_of_nulls_or_a_non_literal_element() {
    // arrange
    let source = "import polars as pl\nfrom m import f\n\
        pl.DataFrame({\"a\": [None, None], \"b\": [1, f(), \"s\"], \"c\": [[1], \"s\"]})\n";

    // act / assert
    assert_eq!(mismatches(source), []);
}

#[test]
fn test_should_not_flag_a_constructor_told_how_to_infer() {
    // arrange
    let source = "import polars as pl\n\
        pl.DataFrame({\"a\": [1, \"x\"]}, strict=False)\n\
        pl.DataFrame({\"a\": [1, \"x\"]}, schema={\"a\": pl.String})\n\
        pl.DataFrame({\"a\": [1, \"x\"]}, schema_overrides={\"a\": pl.String})\n\
        pl.DataFrame([{\"a\": 1}, {\"a\": b\"x\"}], infer_schema_length=None)\n\
        pl.DataFrame(data={\"a\": [1, \"x\"]}, strict=True)\n";

    // act / assert: an int is never built as String, whatever the schema says; strict=False casts
    assert_eq!(mismatches(source), [(3, 21), (4, 21), (6, 29)]);
}

#[test]
fn test_should_flag_records_that_mix_bytes_with_numbers() {
    // arrange
    let source = "import polars as pl\n\
        pl.DataFrame([{\"a\": 1}, {\"b\": 2}, {\"a\": b\"x\"}])\n";

    // act / assert
    assert_eq!(mismatches(source), [(2, 41)]);
}

#[test]
fn test_should_not_flag_records_whose_mix_polars_accepts_or_depends_on_order() {
    // arrange: records unify int and str, and bytes beside a str depends on the row order
    let source = "import polars as pl\n\
        pl.DataFrame([{\"a\": 1}, {\"a\": \"x\"}, {\"a\": 2.5}])\n\
        pl.DataFrame([{\"a\": 1}, {\"a\": \"x\"}, {\"a\": b\"x\"}])\n";

    // act / assert
    assert_eq!(mismatches(source), []);
}

#[test]
fn test_should_not_flag_pandas_constructors() {
    // arrange
    let source = "import pandas as pd\nimport polars as pl\n\
        pd.DataFrame({\"a\": [1, \"x\"]})\nfrom pandas import DataFrame\nDataFrame({\"a\": [1, \"x\"]})\n";

    // act / assert
    assert_eq!(mismatches(source), []);
}

#[test]
fn test_should_flag_an_integer_its_schema_dtype_cannot_hold() {
    // arrange
    let source = "import polars as pl\n\
        pl.DataFrame({\"c\": [-1]}, schema={\"c\": pl.UInt8})\n\
        pl.DataFrame({\"c\": [300]}, schema={\"c\": pl.Int8})\n\
        pl.DataFrame({\"c\": [2147483648]}, schema={\"c\": pl.Date})\n\
        pl.DataFrame({\"c\": [255, -128]}, schema={\"c\": pl.UInt8})\n\
        pl.DataFrame({\"c\": [255]}, schema={\"c\": pl.UInt8})\n";

    // act
    let (_, errors) = lint_source(source);

    // assert
    let lines: Vec<usize> = errors
        .iter()
        .filter(|e| e.code == CODE_COLUMN_TYPE_MISMATCH)
        .map(|e| e.line)
        .collect();
    assert_eq!(lines, [2, 3, 4, 5], "{errors:?}");
    assert!(
        errors[0].message.contains("cannot hold -1"),
        "{}",
        errors[0].message
    );
}
