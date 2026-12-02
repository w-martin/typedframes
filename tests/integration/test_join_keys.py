"""`column-type-mismatch` on polars join keys must agree with the installed polars."""

import json
from datetime import date, time, timedelta
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from tests.integration.helpers import check_file

# Each key dtype as `pl.<name>`, with a value of it: as source, and as the value.
KEY_DTYPES: dict[str, tuple[str, object]] = {
    "Int8": ("1", 1),
    "Int32": ("1", 1),
    "Int64": ("1", 1),
    "UInt16": ("1", 1),
    "UInt64": ("1", 1),
    "Float32": ("1.5", 1.5),
    "Float64": ("1.5", 1.5),
    "Boolean": ("True", True),
    "String": ('"x"', "x"),
    "Date": ("date(2020, 1, 1)", date(2020, 1, 1)),
    "Datetime": ("date(2020, 1, 1)", date(2020, 1, 1)),
    "Duration": ("timedelta(1)", timedelta(1)),
    "Time": ("time(1)", time(1)),
}


def _frame(dtype: str) -> str:
    return f'pl.DataFrame({{"k": [{KEY_DTYPES[dtype][0]}]}}, schema={{"k": pl.{dtype}}})'


def _polars_rejects(left: str, right: str) -> bool:
    from polars import DataFrame, datatypes
    from polars.exceptions import PolarsError

    def frame(dtype: str) -> DataFrame:
        return DataFrame({"k": [KEY_DTYPES[dtype][1]]}, schema={"k": getattr(datatypes, dtype)})

    try:
        frame(left).join(frame(right), on="k")
    except (TypeError, ValueError, PolarsError):
        return True
    return False


@skipUnless(find_spec("polars"), "polars is not installed")
class TestJoinKeysMatchPolars(TestCase):
    """Every pair of key dtypes a `schema=` mapping can give."""

    def test_should_flag_exactly_the_join_key_pairs_polars_rejects(self) -> None:
        """Test that a join is flagged if and only if polars raises on its keys."""
        # arrange
        pairs = list(product(KEY_DTYPES, repeat=2))
        header = "from datetime import date, time, timedelta\nimport polars as pl\n"
        lines = [f'{_frame(left)}.join({_frame(right)}, on="k")' for left, right in pairs]

        # act
        with TemporaryDirectory() as directory:
            path = Path(directory) / "joins.py"
            path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
            errors = json.loads(check_file(str(path)))["errors"]
        flagged = {error["line"] for error in errors if error["code"] == "column-type-mismatch"}

        # assert
        rejected = {index + 3 for index, (left, right) in enumerate(pairs) if _polars_rejects(left, right)}
        self.assertEqual(rejected, flagged)
