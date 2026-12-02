use super::*;

const READING: &str = "from typing import Annotated, TypeAlias\nimport polars as pl\n\
    class Reading:\n    station: pl.String\n    temp: pl.Float64\n";

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors.iter().map(|e| (e.line, e.code.clone())).collect()
}

fn at(line: usize, code: &str) -> (usize, String) {
    (line, code.to_string())
}

#[test]
fn test_should_check_reads_against_a_pyrefly_style_schema_class() {
    // arrange
    let source = format!(
        "{READING}def f(df: Annotated[pl.DataFrame, Reading]) -> None:\n    df[\"tmep\"]\n    df[\"temp\"]\n"
    );

    // act / assert
    assert_eq!(codes(&source), [at(7, CODE_UNKNOWN_COLUMN)]);
}

#[test]
fn test_should_require_a_pyrefly_style_schemas_columns_at_a_call_site() {
    // arrange
    let source = format!(
        "{READING}def f(df: Annotated[pl.DataFrame, Reading]) -> None: ...\nf(pl.DataFrame({{\"station\": [\"x\"]}}))\n"
    );

    // act / assert
    assert_eq!(codes(&source), [at(7, CODE_MISSING_COLUMN)]);
}

#[test]
fn test_should_not_take_other_classes_for_pyrefly_style_schemas() {
    // arrange: a dataclass, a base, a method, a default, a non-dtype annotation
    let source = "from dataclasses import dataclass\nfrom typing import Annotated\nimport polars as pl\n\
        @dataclass\nclass A:\n    a: pl.Int64\n\
        class B(Base):\n    a: pl.Int64\n\
        class C:\n    a: pl.Int64\n    def m(self): ...\n\
        class D:\n    a: pl.Int64 = 1\n\
        class E:\n    a: int\n\
        def f(a: Annotated[pl.DataFrame, A], c: Annotated[pl.DataFrame, C], d: Annotated[pl.DataFrame, D], e: Annotated[pl.DataFrame, E]) -> None:\n\
        \x20   a[\"zz\"], c[\"zz\"], d[\"zz\"], e[\"zz\"]\n";

    // act
    let found = codes(source);

    // assert
    assert!(
        found.iter().all(|(_, code)| code != CODE_UNKNOWN_COLUMN),
        "{found:?}"
    );
}

#[test]
fn test_should_match_a_pyrefly_style_schema_exactly_at_a_call_site() {
    // arrange
    let source = format!(
        "{READING}def f(df: Annotated[pl.DataFrame, Reading]) -> None: ...\n\
        extra = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.0], \"c\": [1]}})\n\
        swapped = pl.DataFrame({{\"temp\": [1.0], \"station\": [\"x\"]}})\n\
        exact = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.0]}})\n\
        f(extra)\nf(swapped)\nf(exact)\n"
    );

    // act / assert
    assert_eq!(
        codes(&source),
        [
            at(10, CODE_EXTRA_COLUMN),
            at(11, CODE_COLUMN_ORDER_MISMATCH)
        ]
    );
}

#[test]
fn test_should_not_compare_column_order_it_cannot_be_sure_of() {
    // arrange: pandas `usecols` keeps the file's order, whatever order it lists
    let source = "from typing import Annotated\nimport pandas as pd\nimport polars as pl\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\
        def f(df: Annotated[pd.DataFrame, Reading]) -> None: ...\n\
        loaded = pd.read_csv(\"r.csv\", usecols=[\"temp\", \"station\"])\nf(loaded)\n";

    // act / assert
    assert_eq!(codes(source), []);
}

#[test]
fn test_should_let_an_open_annotation_take_extra_columns_and_reads() {
    // arrange
    let source = format!(
        "{READING}def f(df: Annotated[pl.DataFrame, Reading, ...]) -> None:\n    df[\"other\"]\n\
        f(pl.DataFrame({{\"temp\": [1.0], \"station\": [\"x\"], \"other\": [1]}}))\n\
        f(pl.DataFrame({{\"temp\": [1.0]}}))\n"
    );

    // act / assert: declared columns are still required
    assert_eq!(codes(&source), [at(9, CODE_MISSING_COLUMN)]);
}

#[test]
fn test_should_treat_a_base_schema_annotated_open_as_open() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\nfrom typedframes import BaseSchema, Column\n\
        class R(BaseSchema):\n    a = Column(type=int)\n\
        def f(df: Annotated[pl.DataFrame, R, ...]) -> None:\n    df[\"zz\"]\n\
        def g(df: Annotated[pl.DataFrame, R]) -> None:\n    df[\"zz\"]\n";

    // act / assert
    assert_eq!(codes(source), [at(9, CODE_UNKNOWN_COLUMN)]);
}

#[test]
fn test_should_match_base_schemas_as_a_subset() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\nfrom typedframes import BaseSchema, Column\n\
        class R(BaseSchema):\n    a = Column(type=int)\n    b = Column(type=str)\n\
        def k(df: Annotated[pl.DataFrame, R]) -> None: ...\n\
        k(pl.DataFrame({\"b\": [\"x\"], \"a\": [1], \"c\": [1.0]}))\n";

    // act / assert
    assert_eq!(codes(source), []);
}

#[test]
fn test_should_check_a_return_against_its_annotation() {
    // arrange
    let source = format!(
        "{READING}def h() -> Annotated[pl.DataFrame, Reading]:\n    return pl.DataFrame({{\"station\": [\"x\"]}})\n\
        def w(df: Annotated[pl.DataFrame, Reading]) -> Annotated[pl.DataFrame, Reading]:\n    return df.with_columns(c=pl.lit(1))\n\
        def o(df: Annotated[pl.DataFrame, Reading]) -> Annotated[pl.DataFrame, Reading, ...]:\n    return df.with_columns(c=pl.lit(1))\n\
        def u(path) -> Annotated[pl.DataFrame, Reading]:\n    return pl.read_parquet(path)\n"
    );

    // act / assert: an unknown return set is not checked
    assert_eq!(
        codes(&source),
        [at(7, CODE_MISSING_COLUMN), at(9, CODE_EXTRA_COLUMN)]
    );
}

#[test]
fn test_should_read_an_annotation_through_a_type_alias() {
    // arrange
    let source = format!(
        "{READING}Exact = Annotated[pl.DataFrame, Reading]\nOpen: TypeAlias = Annotated[pl.DataFrame, Reading, ...]\n\
        type Named = Annotated[pl.DataFrame, Reading]\n\
        def f(df: Exact, o: Open, n: Named) -> None:\n    df[\"x\"], o[\"x\"], n[\"y\"]\n"
    );

    // act
    let (_, errors) = lint_source(&source);

    // assert
    let unknown: Vec<_> = errors
        .iter()
        .filter(|e| e.code == CODE_UNKNOWN_COLUMN)
        .map(|e| e.message.contains("'x'"))
        .collect();
    assert_eq!(unknown, [true, false], "{errors:?}");
}

#[test]
fn test_should_match_a_pyrefly_style_schema_from_another_file_exactly() {
    // arrange
    let helpers =
        "import polars as pl\n\nclass Reading:\n    station: pl.String\n    temp: pl.Float64\n";
    let main = "from typing import Annotated\nimport polars as pl\nfrom helpers import Reading\n\
        def g(df: Annotated[pl.DataFrame, Reading]) -> None:\n    df[\"tmep\"]\n\
        def f(df: Annotated[pl.DataFrame, Reading]) -> None: ...\n\
        f(pl.DataFrame({\"station\": [\"x\"], \"temp\": [1.0], \"c\": [1]}))\n";

    // act
    let (_, errors) = check_against_helpers(helpers, main);

    // assert
    let found: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(
        found,
        [(5, CODE_UNKNOWN_COLUMN), (7, CODE_EXTRA_COLUMN)],
        "{errors:?}"
    );
}

#[test]
fn test_should_read_an_alias_through_the_module_it_is_imported_from() {
    // arrange: two modules define `Frame` differently; `pkg` re-exports one of them
    let alias = |schema: &str, column: &str| {
        format!("from typing import Annotated\nimport polars as pl\n\nclass {schema}:\n    {column}: pl.Int64\n\nFrame = Annotated[pl.DataFrame, {schema}]\n")
    };
    let (a, b, p) = (alias("A", "a"), alias("B", "b"), alias("P", "p"));
    let files = [
        ("m1.py", a.as_str()),
        ("m2.py", b.as_str()),
        ("pkg/__init__.py", "from pkg.schemas import Frame\n"),
        ("pkg/schemas.py", p.as_str()),
    ];
    let main = "import polars as pl\nimport m2\nfrom pkg import Frame\nfrom m1 import Frame as F1\n\n\
        def f(df: m2.Frame) -> None: ...\ndef g(df: Frame) -> None: ...\ndef h(df: F1) -> None: ...\n\
        f(pl.DataFrame({\"b\": [1]}))\nf(pl.DataFrame({\"z\": [1]}))\n\
        g(pl.DataFrame({\"p\": [1]}))\ng(pl.DataFrame({\"z\": [1]}))\n\
        h(pl.DataFrame({\"a\": [1]}))\nh(pl.DataFrame({\"z\": [1]}))\n";

    // act
    let (_, errors) = check_in_project(&files, main);

    // assert
    let lines: Vec<usize> = errors
        .iter()
        .filter(|e| e.code == CODE_MISSING_COLUMN)
        .map(|e| e.line)
        .collect();
    assert_eq!(lines, [10, 12, 14], "{errors:?}");
}
