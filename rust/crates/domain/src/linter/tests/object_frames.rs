use super::*;

const HOLDER: &str = "from dataclasses import dataclass\nfrom typing import Annotated\n\nimport pandas as pd\nfrom typedframes import BaseSchema, Column\n\n\nclass S(BaseSchema):\n    amount = Column(type=int)\n\n\n@dataclass(frozen=True)\nclass Holder:\n    frame: Annotated[pd.DataFrame, S]\n    name: str\n";

fn reported(body: &str) -> Vec<LintError> {
    lint_source(&format!("{HOLDER}\n\n{body}")).1
}

#[test]
fn test_should_warn_of_a_near_miss_on_a_frame_read_through_an_annotated_field() {
    for body in [
        "def f(h: Holder):\n    print(h.frame[\"amount\"], h.name)\n    print(h.frame[\"amuont\"])\n",
        "def f(h: Holder):\n    df = h.frame\n    print(df[\"amuont\"])\n",
        "def f(raw):\n    h = Holder(raw, \"n\")\n    print(h.frame[\"amuont\"])\n",
        "class User:\n    def __init__(self, h: Holder):\n        self.h = h\n\n    def run(self):\n        print(self.h.frame[\"amuont\"])\n",
        "class Own:\n    def __init__(self, frame: Annotated[pd.DataFrame, S]):\n        self.frame = frame\n\n    def run(self, model):\n        model.fit(self.frame)\n        print(self.frame[\"amuont\"])\n",
        "class Lazy:\n    @property\n    def frame(self) -> Annotated[pd.DataFrame, S]: ...\n\n\ndef f(h: Lazy):\n    print(h.frame[\"amuont\"])\n",
    ] {
        let errors = reported(body);

        assert_eq!(errors.len(), 1, "{body}: {errors:?}");
        assert_eq!(errors[0].code, "likely-column-typo", "{errors:?}");
    }
}

#[test]
fn test_should_accept_any_other_column_of_a_frame_other_code_can_change() {
    for body in [
        "def f(h: Holder):\n    print(h.frame[\"flag\"], h.frame[[\"amount\", \"region\"]])\n",
        "def add(h: Holder):\n    h.frame = h.frame.assign(flag=1)\n    print(h.frame[\"flag\"])\n",
        "def add(h: Holder):\n    h.frame[\"flag\"] = 1\n    print(h.frame[\"flag\"])\n",
        "def trim(h: Holder, reload):\n    h.frame.drop(columns=[\"amount\"], inplace=True)\n    reload(h)\n    print(h.frame[\"amount\"])\n",
        "class Own:\n    def __init__(self, frame: Annotated[pd.DataFrame, S]):\n        self.frame = frame\n        self.frame = self.frame.assign(flag=1)\n\n    def run(self):\n        print(self.frame[\"flag\"])\n",
        "def f(h: Holder, other):\n    h = other\n    print(h.frame[\"amuont\"])\n",
        "def f(h):\n    print(h.frame[\"amuont\"])\n",
    ] {
        let errors = reported(body);

        assert!(errors.is_empty(), "{body}: {errors:?}");
    }
}

#[test]
fn test_should_follow_an_open_model_held_by_a_class_of_another_module() {
    // arrange
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("pyproject.toml"), "").unwrap();
    fs::write(
        root.join("schema.py"),
        "import pandera.pandas as pa\nfrom pandera.typing import Series\n\n\nclass Members(pa.DataFrameModel):\n    signup_date: Series[str]\n",
    )
    .unwrap();
    fs::write(
        root.join("holder.py"),
        "from typing import Annotated\nimport pandas as pd\nfrom schema import Members\n\n\nclass Holder:\n    frame: Annotated[pd.DataFrame, Members]\n",
    )
    .unwrap();
    let main = "from holder import Holder\n\n\ndef f(h: Holder):\n    print(h.frame[\"undeclared\"], h.frame[\"signup_date\"])\n    print(h.frame[\"signup_dte\"])\n";
    let main_path = root.join("main.py");
    fs::write(&main_path, main).unwrap();

    // act
    let index = build_index_internal(root);
    let mut linter = Linter::new();
    linter.fs = Arc::new(OsFiles).into();
    linter.with_context(root.to_path_buf(), &LinterConfig::EMPTY);
    linter.load_cross_file_symbols(&index, main, &main_path, root);
    let errors = linter.check_file_internal(main, &main_path).unwrap();

    // assert
    assert_eq!(
        codes_of(&errors),
        [("likely-column-typo", 6)],
        "{errors:#?}"
    );
}
