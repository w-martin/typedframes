use super::*;

fn codes(source: &str) -> Vec<(usize, String)> {
    let (_, errors) = lint_source(source);
    errors
        .iter()
        .filter(|e| e.severity == "error")
        .map(|e| (e.line, e.code.clone()))
        .collect()
}

fn unknown(lines: &[usize]) -> Vec<(usize, String)> {
    lines
        .iter()
        .map(|l| (*l, CODE_UNKNOWN_COLUMN.to_string()))
        .collect()
}

#[test]
fn test_should_decide_a_guard_on_the_frame_a_loop_pass_stands_for() {
    // arrange: `test` lacks `Survived`; a write before the guard is followed
    let source = "import pandas as pd\n\
        train = pd.DataFrame({\"Age\": [1.0], \"Survived\": [1]})\ntest = pd.DataFrame({\"Age\": [3.0]})\n\
        for dataset in [train, test]:\n    dataset[\"AgeBand\"] = dataset[\"Age\"] // 10\n\
        \x20   if \"Survived\" in dataset.columns:\n        dataset[\"S2\"] = dataset[\"Survived\"] * 2\n\
        \x20   if dataset is train:\n        dataset[\"T\"] = dataset[\"Survived\"]\n\
        train[\"S2\"]\ntrain[\"T\"]\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}

#[test]
fn test_should_follow_more_loops_over_frames_and_forget_a_changed_list() {
    // arrange
    let source = "import pandas as pd\n\
        a = pd.DataFrame({\"k\": [1]})\nb = pd.DataFrame({\"k\": [2]})\n\
        dfs = {\"a\": a, \"b\": b}\nfor name, d in dfs.items():\n    d[\"x\"] = 1\n\
        for i, d in enumerate([a, b]):\n    d[\"n\"] = i\n\
        for d, s in zip([a, b], [\"p\", \"q\"]):\n    d[\"src\"] = s\n\
        a[\"x\"]\nb[\"n\"]\na[\"src\"]\n\
        frames = [a, b]\nframes[0] = pd.DataFrame({\"z\": [1]})\nfor d in frames:\n    d[\"z\"]\n\
        more = [a]\nmore.append(b)\nfor d in more:\n    d[\"m\"] = 1\nb[\"m\"]\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}

#[test]
fn test_should_read_the_columns_of_more_chains() {
    // arrange
    let source = "import pandas as pd\nimport polars as pl\n\
        p = pd.DataFrame({\"a\": [1], \"b\": [2]})\np2 = pd.DataFrame({\"a\": [1], \"d\": [3]})\n\
        pd.concat([p, p2])[\"d\"]\npd.concat([p, p2])[\"zz\"]\n\
        p.groupby(\"a\").first()[\"b\"]\np.groupby(\"a\").first()[\"a\"]\n\
        p.reset_index()[\"index\"]\np.reset_index().rename(columns={\"index\": \"id\"})[\"id\"]\n\
        q = pl.DataFrame({\"a\": [1], \"b\": [2]})\n\
        q.select(pl.exclude(\"a\"))[\"a\"]\nq.group_by(\"a\").len()[\"len\"]\n\
        pl.concat([q, pl.DataFrame({\"c\": [1]})], how=\"diagonal\")[\"c\"]\n";

    // act / assert
    assert_eq!(codes(source), unknown(&[6, 8, 12]));
}

#[test]
fn test_should_follow_dtypes_and_columns_through_fillna_set_axis_and_insert() {
    // arrange
    let source = "import pandas as pd\n\
        a = pd.DataFrame({\"k\": [1]})\nb = pd.DataFrame({\"k\": [\"1\"]})\n\
        a = a.fillna(\"\")\na.merge(b, on=\"k\")\n\
        a.join(b.set_index(\"k\"), on=\"k\")\n\
        c = pd.DataFrame({\"n\": [1], \"s\": [\"x\"]})\nc = c.set_axis([\"m\", \"t\"], axis=1)\nc[\"m\"].str.len()\n\
        d = pd.DataFrame({\"a\": [1]})\nd.insert(0, column=\"x\", value=1)\nd[\"x\"]\n";

    // act / assert
    let mismatch = CODE_COLUMN_TYPE_MISMATCH.to_string();
    assert_eq!(
        codes(source),
        [(5, mismatch.clone()), (6, mismatch.clone()), (9, mismatch)]
    );
}

#[test]
fn test_should_not_take_a_function_write_to_an_outer_frame_as_followed() {
    // arrange
    let source =
        "import pandas as pd\ndf = pd.DataFrame({\"a\": [1]})\ndef add():\n    df[\"x\"] = 1\n\
        add()\nif \"x\" in df.columns:\n    df = df.assign(flag=1)\ndf[\"flag\"]\n";

    // act / assert
    assert_eq!(codes(source), Vec::<(usize, String)>::new());
}
