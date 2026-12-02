use super::*;

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors.iter().map(|e| (e.line, e.code.clone())).collect()
}

#[test]
fn test_should_flag_an_attribute_a_polars_frame_does_not_have() {
    // arrange: polars has no attribute for a column, nor pandas' `at`
    let source = "import polars as pl\ndf = pl.DataFrame({\"a\": [1]})\n\
        df.a\ndf.at\ndf.zz\ndf.shape\ndf.lazy\n";

    // act / assert
    let missing = CODE_MISSING_ATTRIBUTE.to_string();
    assert_eq!(
        codes(source),
        [(3, missing.clone()), (4, missing.clone()), (5, missing)]
    );
}

#[test]
fn test_should_read_a_name_only_polars_has_as_a_column_of_a_pandas_frame() {
    // arrange
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1]})\ndf.a\ndf.lazy\ndf.at\n";

    // act / assert
    assert_eq!(codes(source), [(4, CODE_UNKNOWN_COLUMN.to_string())]);
}

#[test]
fn test_should_allow_either_library_where_the_frame_could_be_both() {
    // arrange: `p` left polars at `to_pandas()`; a registered namespace adds attributes
    let mixed = "import pandas as pd\nimport polars as pl\nk = pl.DataFrame({\"a\": [1]})\n\
        p = k.to_pandas()\np.at\np.lazy\n";
    let namespaced = "import polars as pl\n@pl.api.register_dataframe_namespace(\"geo\")\nclass Geo:\n    pass\n\
        df = pl.DataFrame({\"a\": [1]})\ndf.geo\n";

    // act / assert
    assert_eq!(codes(mixed), Vec::<(usize, String)>::new());
    assert_eq!(codes(namespaced), Vec::<(usize, String)>::new());
}
