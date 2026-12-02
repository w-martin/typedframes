"""`column-type-mismatch` on pandas merge keys must agree with the installed pandas."""

import json
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from tests.integration.helpers import check_file

# Each key dtype as `astype` spells it, with a value of that dtype: as source, and as the value.
KEY_DTYPES: dict[str, tuple[str, object]] = {
    "int8": ("1", 1),
    "int16": ("1", 1),
    "int32": ("1", 1),
    "int64": ("1", 1),
    "uint8": ("1", 1),
    "uint16": ("1", 1),
    "uint32": ("1", 1),
    "uint64": ("1", 1),
    "float32": ("1.5", 1.5),
    "float64": ("1.5", 1.5),
    "bool": ("True", True),
    "str": ('"x"', "x"),
    "datetime64[ns]": ('"2020-01-01"', "2020-01-01"),
    "timedelta64[ns]": ('"1 days"', "1 days"),
}


def _frame(dtype: str) -> str:
    return f'pd.DataFrame({{"k": [{KEY_DTYPES[dtype][0]}]}}).astype({{"k": "{dtype}"}})'


def _pandas_rejects(left: str, right: str) -> bool:
    from pandas import DataFrame

    def frame(dtype: str) -> DataFrame:
        return DataFrame({"k": [KEY_DTYPES[dtype][1]]}).astype({"k": dtype})

    try:
        frame(left).merge(frame(right), on="k")
    except (TypeError, ValueError):
        return True
    return False


@skipUnless(find_spec("pandas"), "pandas is not installed")
class TestMergeKeysMatchPandas(TestCase):
    """Every pair of key dtypes `astype` can give."""

    def test_should_flag_exactly_the_merge_key_pairs_pandas_rejects(self) -> None:
        """Test that a merge is flagged if and only if pandas raises on its keys."""
        # arrange
        pairs = list(product(KEY_DTYPES, repeat=2))
        lines = [f'{_frame(left)}.merge({_frame(right)}, on="k")' for left, right in pairs]

        # act
        with TemporaryDirectory() as directory:
            path = Path(directory) / "merges.py"
            path.write_text("import pandas as pd\n" + "\n".join(lines) + "\n", encoding="utf-8")
            errors = json.loads(check_file(str(path)))["errors"]
        flagged = {error["line"] for error in errors if error["code"] == "column-type-mismatch"}

        # assert
        rejected = {index + 2 for index, (left, right) in enumerate(pairs) if _pandas_rejects(left, right)}
        self.assertEqual(rejected, flagged)
