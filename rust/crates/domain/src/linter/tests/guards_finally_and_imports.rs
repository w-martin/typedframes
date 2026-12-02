use super::*;

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.severity == "error")
        .map(|e| (e.line, e.code.clone()))
        .collect()
}

#[test]
fn test_should_decide_a_columns_test_only_for_an_exact_unwritten_frame() {
    // arrange: `dropna(axis=1)` may drop `s`; `at` may add `x`
    let source = "import pandas as pd\ndf = pd.DataFrame({\"a\": [1], \"s\": [None]})\n\
        sub = df.dropna(axis=1)\nif \"s\" in sub.columns:\n    out = sub\nelse:\n    out = sub.assign(z=1)\nout[\"z\"]\n\
        e = pd.DataFrame({\"a\": [1]})\ne.at[0, \"x\"] = 5\nif \"x\" in e.columns:\n    e = e.assign(flag=1)\ne[\"flag\"]\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}

#[test]
fn test_should_check_a_finally_on_every_way_out() {
    // arrange
    let source = "import polars as pl\n\
        def f():\n    df = pl.DataFrame({\"a\": [1]})\n    try:\n        return 1\n    finally:\n        df[\"zz\"]\n\
        def g():\n    df = pl.DataFrame({\"a\": [1]})\n    try:\n        df = df.with_columns(b=pl.lit(1))\n        return 1\n    finally:\n        df[\"b\"]\n\
        h = pl.DataFrame({\"a\": [1]})\nwhile True:\n    try:\n        break\n    finally:\n        h = h.with_columns(b=pl.lit(1))\nh[\"b\"]\n";

    // act / assert
    assert_eq!(codes(source), [(7, CODE_UNKNOWN_COLUMN.to_string())]);
}

#[test]
fn test_should_read_merge_keys_given_positionally() {
    // arrange
    let source = "import pandas as pd\na = pd.DataFrame({\"k\": [1], \"v\": [1]})\nb = pd.DataFrame({\"k\": [1], \"v\": [\"x\"]})\n\
        pd.merge(a, b, \"inner\", \"k\")\na.merge(b, \"inner\", \"k\")\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}

#[test]
fn test_should_not_take_another_module_frame_for_this_file_library() {
    // arrange: polars frames made elsewhere, joined in a pandas-only file
    let maker = "import polars as pl\n\n\ndef make_a():\n    return pl.DataFrame({\"k\": [1], \"v\": [1]})\n";
    let main = "import pandas as pd\nfrom maker import make_a\na = make_a()\nb = make_a()\nj = a.join(b, on=\"k\")\n";

    // act
    let (_, errors) = check_in_project(&[("maker.py", maker)], main);

    // assert
    assert!(
        errors.iter().all(|e| e.code != CODE_DUPLICATE_COLUMN),
        "{errors:?}"
    );
}

#[test]
fn test_should_read_an_alias_a_function_defines_over_an_imported_one() {
    // arrange
    let m2 = "from typing import Annotated\nimport polars as pl\n\nclass S:\n    a: pl.Int64\n\nFrame = Annotated[pl.DataFrame, S]\n";
    let main = "from typing import Annotated\nimport polars as pl\nfrom m2 import Frame\n\nclass Q:\n    q: pl.Int64\n\n\
        def outer():\n    Frame = Annotated[pl.DataFrame, Q]\n    def f(df: Frame) -> None:\n        df[\"q\"]\n    return f\n";

    // act
    let (_, errors) = check_in_project(&[("m2.py", m2)], main);

    // assert
    assert!(
        errors.iter().all(|e| e.code != CODE_UNKNOWN_COLUMN),
        "{errors:?}"
    );
}
