use super::*;

const READING: &str = "from typing import Annotated, Optional\nimport polars as pl\n\
    class Reading:\n    station: pl.String\n    temp: pl.Float64\n";

fn lines_with(source: &str, code: &str) -> Vec<usize> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.code == code)
        .map(|e| e.line)
        .collect()
}

#[test]
fn test_should_check_every_annotated_parameter() {
    // arrange
    let source = format!(
        "{READING}def opt(df: Optional[Annotated[pl.DataFrame, Reading, ...]] = None) -> None: ...\n\
        def union(df: Annotated[pl.DataFrame, Reading, ...] | None = None) -> None: ...\n\
        def kwonly(*, df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        def second(x: int, df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        class Svc:\n    @staticmethod\n    def s(df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        \x20   @classmethod\n    def c(cls, df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        bad = pl.DataFrame({{\"station\": [\"x\"]}})\n\
        opt(bad)\nunion(bad)\nkwonly(df=bad)\nsecond(1, bad)\nSvc.s(bad)\nSvc.c(bad)\n"
    );

    // act / assert
    assert_eq!(
        lines_with(&source, CODE_MISSING_COLUMN),
        [16, 17, 18, 19, 20, 21]
    );
}

#[test]
fn test_should_not_call_an_instance_method_through_its_class_a_contract() {
    // arrange: `Svc.m(frame)` passes the frame as `self`
    let source = format!(
        "{READING}class Svc:\n    def m(self, df: Annotated[pl.DataFrame, Reading, ...]) -> None: ...\n\
        Svc.m(pl.DataFrame({{\"station\": [\"x\"]}}))\n"
    );

    // act / assert
    assert_eq!(
        lines_with(&source, CODE_MISSING_COLUMN),
        Vec::<usize>::new()
    );
}

#[test]
fn test_should_check_an_annotated_assignment_against_its_value() {
    // arrange
    let source = format!(
        "{READING}a: Annotated[pl.DataFrame, Reading] = pl.DataFrame({{\"station\": [\"x\"]}})\n\
        b: Annotated[pl.DataFrame, Reading] = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1]}})\n\
        c: Annotated[pl.DataFrame, Reading] = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.0], \"z\": [1]}})\n\
        d: Annotated[pl.DataFrame, Reading] = pl.DataFrame({{\"station\": [\"x\"], \"temp\": [1.0]}})\n"
    );

    // act
    let (_, errors) = lint_source(&source);

    // assert
    let found: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(
        found,
        [
            (6, CODE_MISSING_COLUMN),
            (7, CODE_COLUMN_TYPE_MISMATCH),
            (8, CODE_EXTRA_COLUMN)
        ],
        "{errors:?}"
    );
}

#[test]
fn test_should_flag_returning_an_open_frame_that_dropped_a_declared_column() {
    // arrange
    let source = format!(
        "{READING}def r(df: Annotated[pl.DataFrame, Reading, ...]) -> Annotated[pl.DataFrame, Reading, ...]:\n\
        \x20   out = df.drop(\"temp\")\n    return out\n\
        def s(df: Annotated[pl.DataFrame, Reading, ...]) -> Annotated[pl.DataFrame, Reading, ...]:\n\
        \x20   return df.drop(\"other\")\n"
    );

    // act / assert
    assert_eq!(lines_with(&source, CODE_MISSING_COLUMN), [8]);
}

#[test]
fn test_should_follow_a_polars_alias() {
    // arrange
    let source = format!(
        "{READING}def f(df: Annotated[pl.DataFrame, Reading]) -> None: ...\n\
        src = pl.DataFrame({{\"station\": [\"x\"]}})\nw = src\nw[\"zz\"]\nf(w)\n"
    );

    // act
    let (_, errors) = lint_source(&source);

    // assert
    let found: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(
        found,
        [(9, CODE_UNKNOWN_COLUMN), (10, CODE_MISSING_COLUMN)],
        "{errors:?}"
    );
}

#[test]
fn test_should_know_the_order_of_selected_dropped_and_schema_built_frames() {
    // arrange
    let source = "from typing import Annotated\nimport polars as pl\nclass R:\n    a: pl.Int64\n    b: pl.Int64\n\
        def f(df: Annotated[pl.DataFrame, R]) -> None: ...\n\
        src = pl.DataFrame({\"a\": [1], \"b\": [2], \"c\": [3]})\n\
        x = src.select(\"b\", \"a\")\nf(x)\nf(src.select(\"b\", \"a\"))\nf(src.drop(\"c\"))\n\
        z = pl.DataFrame({\"b\": [1], \"a\": [2]}).lazy().collect()\nf(z)\n\
        v = pl.read_csv(\"x.csv\", schema={\"b\": pl.Int64, \"a\": pl.Int64})\nf(v)\n";

    // act / assert: dropping `c` keeps `a, b` in order
    assert_eq!(
        lines_with(source, CODE_COLUMN_ORDER_MISMATCH),
        [9, 10, 13, 15]
    );
}

#[test]
fn test_should_resolve_a_frame_alias_imported_made_in_another_module() {
    // arrange
    let helpers = "from typing import Annotated\nimport polars as pl\n\n\
        class Reading:\n    station: pl.String\n    temp: pl.Float64\n\n\
        ReadingFrame = Annotated[pl.DataFrame, Reading, ...]\n";
    let main = "import polars as pl\nfrom helpers import ReadingFrame\n\
        def f(df: ReadingFrame) -> None: ...\nf(pl.DataFrame({\"station\": [\"x\"]}))\n";

    // act
    let (_, errors) = check_against_helpers(helpers, main);

    // assert
    let found: Vec<_> = errors.iter().map(|e| (e.line, e.code.as_str())).collect();
    assert_eq!(found, [(4, CODE_MISSING_COLUMN)], "{errors:?}");
}

#[test]
fn test_should_not_require_column_set_names_or_regex_members() {
    // arrange
    let source = "from typing import Annotated\nimport pandas as pd\nfrom typedframes import BaseSchema, Column, ColumnSet\n\
        class Users(BaseSchema):\n    user_id = Column(type=int)\n\
        \x20   metadata = ColumnSet(members=[\"age\"], type=str)\n\
        \x20   scores = ColumnSet(members=[r\"score_\\d+\"], regex=True)\n\
        def f(df: Annotated[pd.DataFrame, Users]) -> None: ...\n\
        f(pd.DataFrame({\"user_id\": [1], \"age\": [\"1\"], \"score_1\": [1]}))\n\
        a: Annotated[pd.DataFrame, Users] = pd.DataFrame({\"user_id\": [1], \"age\": [\"1\"]})\n\
        f(pd.DataFrame({\"age\": [\"1\"]}))\n";

    // act / assert
    assert_eq!(lines_with(source, CODE_MISSING_COLUMN), [11]);
}
