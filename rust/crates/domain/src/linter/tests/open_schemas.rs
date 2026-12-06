use super::*;

const MODEL: &str = r#"
from typing import Annotated

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series


class Members(pa.DataFrameModel):
    signup_date: Series[str]
    joined: Series[str] = pa.Field(alias="join_date")
    visits: Series[int] = pa.Field(alias=r"visits_week\d+", regex=True)
"#;

const STRICT: &str = "\n    class Config:\n        strict = True\n";

fn found(source: &str) -> Vec<(String, usize)> {
    let (_, errors) = lint_source(source);
    let first = source.lines().count() - source.lines().rev().take_while(|l| !l.is_empty()).count();
    errors
        .into_iter()
        .map(|e| (e.code, e.line - first))
        .collect()
}

// `model` followed by a function whose body is `body`; codes and lines within the function.
fn in_function(model: &str, body: &str) -> Vec<(String, usize)> {
    found(&format!(
        "{model}\n\ndef f(df: Annotated[pd.DataFrame, Members]):\n{body}"
    ))
}

fn expected(codes: &[(&str, usize)]) -> Vec<(String, usize)> {
    codes.iter().map(|(c, l)| (c.to_string(), *l)).collect()
}

#[test]
fn test_should_accept_undeclared_columns_of_a_model_that_is_not_strict() {
    let explicit = format!("{MODEL}\n    class Config:\n        strict = False\n");

    for model in [MODEL, &explicit] {
        let errors = in_function(
            model,
            "    print(df[\"page_count\"], df[[\"signup_date\", \"other\"]], df.another)\n    out = df.assign(z=1)\n    print(out[\"page_count\"], out[\"z\"])\n",
        );

        assert!(errors.is_empty(), "{errors:?}");
    }
}

#[test]
fn test_should_warn_of_a_near_miss_on_a_model_that_is_not_strict() {
    let errors = in_function(MODEL, "    print(df[\"signup_dat\"])\n");

    assert_eq!(errors, expected(&[("likely-column-typo", 2)]));
}

#[test]
fn test_should_report_a_column_once_when_a_list_misspells_it() {
    let errors = in_function(MODEL, "    print(df[[\"join_date\", \"signup_dat\"]])\n");

    assert_eq!(errors, expected(&[("likely-column-typo", 2)]));
}

#[test]
fn test_should_reject_undeclared_columns_of_a_strict_model() {
    for strict in ["True", "\"filter\""] {
        let model = format!("{MODEL}\n    class Config:\n        strict = {strict}\n");
        let errors = in_function(
            &model,
            "    print(df[\"join_date\"], df[\"visits_week3\"])\n    print(df[\"page_count\"])\n    print(df[[\"signup_date\", \"week3\"]])\n    print(df[\"my_visits_week3\"])\n",
        );

        assert_eq!(
            errors,
            expected(&[
                ("unknown-column", 3),
                ("unknown-column", 4),
                ("unknown-column", 5)
            ])
        );
    }
}

#[test]
fn test_should_inherit_whether_a_model_is_strict() {
    let model = format!("{MODEL}{STRICT}\n\nclass Child(Members):\n    extra: Series[int]\n");
    let errors = found(&format!(
        "{model}\n\ndef f(df: Annotated[pd.DataFrame, Child]):\n    print(df[\"extra\"], df[\"visits_week3\"])\n    print(df[\"page_count\"])\n"
    ));

    assert_eq!(errors, expected(&[("unknown-column", 3)]));
}

#[test]
fn test_should_keep_columns_written_to_a_frame_of_a_strict_regex_model() {
    let errors = in_function(
        &format!("{MODEL}{STRICT}"),
        "    df[\"new\"] = 1\n    print(df[\"new\"])\n    renamed = df.rename(columns={\"visits_week3\": \"m3\"})\n    print(renamed[\"m3\"])\n",
    );

    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn test_should_match_the_columns_of_a_regex_column_set() {
    let source = "from typing import Annotated\nimport pandas as pd\nfrom typedframes import BaseSchema, Column, ColumnSet\n\n\nclass S(BaseSchema):\n    a = Column(type=int)\n    m = ColumnSet(type=int, members=r\"m_\\d+\", regex=True)\n    n = ColumnSet(type=int, members=[r\"n_\\d+\"], regex=True)\n\n\ndef f(df: Annotated[pd.DataFrame, S]):\n    print(df[\"a\"], df[\"m_1\"], df[\"n_2\"])\n    print(df[\"o_3\"])\n";

    assert_eq!(found(source), expected(&[("unknown-column", 3)]));
}

#[test]
fn test_should_count_a_frame_of_an_open_model_as_having_columns() {
    let (linter, _) = lint_source(&format!(
        "{MODEL}\n\ndef f(raw):\n    df: Annotated[pd.DataFrame, Members] = raw\n    return df[\"other\"]\n"
    ));

    assert_eq!((linter.dataframes_total, linter.dataframes_typed), (1, 1));
}

#[test]
fn test_should_read_strict_and_regex_off_a_dataframe_schema_object() {
    let source = |strict: &str| {
        format!(
            "import pandas as pd\nimport pandera.pandas as pa\n\nS = pa.DataFrameSchema({{\"a\": pa.Column(int), r\"m_\\d+\": pa.Column(int, regex=True)}}{strict})\n\n\ndef f(raw: pd.DataFrame):\n    df = S.validate(raw)\n    print(df[\"a\"], df[\"m_1\"])\n    print(df[\"other\"])\n"
        )
    };

    assert!(found(&source("")).is_empty());
    assert_eq!(
        found(&source(", strict=True")),
        expected(&[("unknown-column", 4)])
    );
}

#[test]
fn test_should_forget_the_columns_of_a_strict_regex_model_after_an_unmodelled_change() {
    let model = format!("{MODEL}{STRICT}");
    for change in [
        "df = df.merge(other, on=\"join_date\")",
        "df = df.groupby(\"join_date\").agg(new=(\"signup_date\", \"min\"))",
        "df = df.reset_index()",
        "df.reset_index(inplace=True)",
        "df.columns = names",
        "df[names] = 1",
        "df = df.rename(columns=str.upper)",
        "df.columns = df.columns.str.upper()",
    ] {
        let errors = in_function(
            &model,
            &format!("    {change}\n    print(df[\"new\"], df[\"VISITS_WEEK3\"])\n"),
        );

        assert!(
            !errors.iter().any(|(code, _)| code == CODE_UNKNOWN_COLUMN),
            "{change}: {errors:?}"
        );
    }
}

#[test]
fn test_should_accept_undeclared_columns_in_selections_from_an_open_model() {
    let errors = in_function(
        MODEL,
        "    a = df.loc[:, [\"signup_date\", \"other\"]]\n    b = df.filter(items=[\"page_count\"])\n    return a, b\n",
    );

    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn test_should_not_call_a_frame_joined_or_branched_from_an_open_model_unverifiable() {
    let errors = in_function(
        MODEL,
        "    both = df.merge(df, on=\"join_date\")\n    print(both[\"signup_date_x\"])\n    if len(df):\n        df[\"flag\"] = 1\n    print(df[\"flag\"])\n",
    );

    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn test_should_warn_of_a_near_miss_on_a_copy_of_an_open_frame() {
    let errors = in_function(
        MODEL,
        "    other = df.copy()\n    print(other[\"signup_dat\"])\n",
    );

    assert_eq!(errors, expected(&[("likely-column-typo", 3)]));
}

#[test]
fn test_should_not_call_a_column_another_file_writes_a_typo() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("pyproject.toml"), "").unwrap();
    fs::write(
        root.join("steps.py"),
        "def add(df):\n    df[\"signup_day\"] = df[\"signup_date\"]\n",
    )
    .unwrap();
    let main = format!(
        "{MODEL}\n\ndef f(df: Annotated[pd.DataFrame, Members]):\n    print(df[\"signup_day\"])\n"
    );
    let main_path = root.join("main.py");
    fs::write(&main_path, &main).unwrap();
    let index = Arc::new(build_index_internal(root));

    let check = |index: Option<Arc<ProjectIndex>>| {
        let mut linter = Linter::new();
        linter.project_index = index;
        linter.check_file_internal(&main, &main_path).unwrap().len()
    };

    assert_eq!((check(None), check(Some(index))), (1, 0));
}
