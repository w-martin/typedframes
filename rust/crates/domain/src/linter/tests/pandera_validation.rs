use super::*;

fn errors_for(source: &str) -> Vec<LintError> {
    let mut linter = Linter::new();
    linter
        .check_file_internal(source, Path::new("test.py"))
        .unwrap()
}

#[test]
fn test_should_type_the_result_of_a_dataframe_model_validate() {
    // arrange
    let source = r#"
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series


class Members(pa.DataFrameModel):
    member_id: Series[str]
    spend: Series[float]

    class Config:
        strict = True


def score(frame: pd.DataFrame) -> pd.Series:
    members = Members.validate(frame)
    return members["spnd"]
"#;

    // act
    let errors = errors_for(source);

    // assert
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].code, "unknown-column");
    assert!(
        errors[0].message.contains("in Members"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_type_the_result_of_a_dataframe_schema_object_validate() {
    let source = r#"
import pandas as pd
import pandera.pandas as pa

MEMBERS = pa.DataFrameSchema({"member_id": pa.Column(str), "spend": pa.Column(float)}, strict=True)


def score(frame: pd.DataFrame) -> pd.Series:
    members = MEMBERS.validate(frame, lazy=True)
    return members["member_id"] + members["spnd"]
"#;

    let errors = errors_for(source);

    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].message.contains("'spnd'"),
        "{}",
        errors[0].message
    );
    assert!(
        errors[0].message.contains("in MEMBERS"),
        "{}",
        errors[0].message
    );
}

#[test]
fn test_should_read_the_schema_columns_when_suggesting_ahead_of_a_validation() {
    let linter = suggest_for(
        r#"
import pandas as pd
import pandera.pandas as pa

MEMBERS = pa.DataFrameSchema({"member_id": pa.Column(str), "spend": pa.Column(float)})


def score() -> pd.Series:
    frame = pd.read_parquet("members.parquet")
    members = MEMBERS.validate(frame)
    return members["spend"]
"#,
    );

    assert!(linter.withheld.is_empty(), "{:?}", linter.withheld);
    assert_eq!(linter.suggestions.len(), 1);
    let suggestion = &linter.suggestions[0];
    assert_eq!(suggestion.columns, vec!["member_id", "spend"]);
    assert_eq!(suggestion.tier, "review");
    assert!(
        suggestion
            .notes
            .iter()
            .any(|n| n.contains("`MEMBERS.validate()`") && n.contains("strict=True")),
        "{:?}",
        suggestion.notes
    );
}
