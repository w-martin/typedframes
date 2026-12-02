"""`column-type-mismatch` on polars' literal constructors must agree with the installed polars."""

import json
from collections.abc import Callable
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase, skipUnless

from tests.integration.helpers import check_file

ELEMENTS: dict[str, Any] = {"int": 1, "float": 2.5, "bool": True, "str": "x", "bytes": b"x", "none": None}

# Several values per type: a value is claimed where polars rejects every value of its type, or,
# for an int into a type with a range, where polars rejects that value.
SCHEMA_VALUES: dict[str, list[Any]] = {
    "int": [0, 1, -1, 1000, 127, 128, -129, 255, 256, 70000, 2**31, -(2**31) - 1],
    "float": [1.0, 1.5, -2.5],
    "bool": [True, False],
    "str": ["x", "1", "2020-01-01", ""],
    "bytes": [b"x"],
}

SCHEMA_DTYPES = [
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "Float32",
    "Float64",
    "Boolean",
    "String",
    "Binary",
    "Date",
    "Datetime",
    "Time",
    "Duration",
]

# The dtypes an int literal is checked against by value: the integer types and `Date`.
RANGED_DTYPES = {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Date"}

# The constructors whose strict inference follows the dict rules: each spelled in source, and
# built from the same values at run time.
DICT_FORMS: dict[str, str] = {
    "dict": 'pl.DataFrame({{"c": [{}]}})',
    "lazy": 'pl.LazyFrame({{"c": [{}]}})',
    "from_dict": 'pl.from_dict({{"c": [{}]}})',
    "series": 'pl.Series("c", [{}])',
}


def _sequences() -> list[tuple[str, ...]]:
    return [sequence for length in (2, 3) for sequence in product(ELEMENTS, repeat=length)]


def _source(form: str, sequence: tuple[str, ...]) -> str:
    values = [repr(ELEMENTS[name]) for name in sequence]
    if form == "records":
        records = ", ".join('{"c": ' + value + "}" for value in values)
        return f"pl.DataFrame([{records}])"
    return DICT_FORMS[form].format(", ".join(values))


def _builder(form: str) -> Callable[[list[Any]], object]:
    from polars import DataFrame, LazyFrame, Series, from_dict

    builders: dict[str, Callable[[list[Any]], object]] = {
        "dict": lambda values: DataFrame({"c": values}),
        "lazy": lambda values: LazyFrame({"c": values}),
        "from_dict": lambda values: from_dict({"c": values}),
        "series": lambda values: Series("c", values),
        "records": lambda values: DataFrame([{"c": value} for value in values]),
    }
    return builders[form]


def _raises(build: Callable[[], object]) -> bool:
    from polars.exceptions import PolarsError

    try:
        build()
    except (TypeError, ValueError, OverflowError, PolarsError):
        return True
    return False


def _polars_rejects(form: str, sequence: tuple[str, ...]) -> bool:
    values = [ELEMENTS[name] for name in sequence]
    return _raises(lambda: _builder(form)(values))


def _schema_rejects(dtype: str, value: object) -> bool:
    from polars import DataFrame, datatypes

    return _raises(lambda: DataFrame({"c": [value]}, schema={"c": getattr(datatypes, dtype)}))


@skipUnless(find_spec("polars"), "polars is not installed")
class TestConstructorDtypesMatchPolars(TestCase):
    """Every pair and triple of literal element types, per constructor, and every schema cell."""

    def _flagged_lines(self, lines: list[str]) -> set[int]:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases.py"
            path.write_text("import polars as pl\n" + "\n".join(lines) + "\n", encoding="utf-8")
            errors = json.loads(check_file(str(path)))["errors"]
        return {error["line"] for error in errors if error["code"] == "column-type-mismatch"}

    def test_should_flag_exactly_the_dict_like_constructors_polars_rejects(self) -> None:
        """Test that dict, LazyFrame, from_dict and Series input is flagged if and only if polars raises."""
        for form in DICT_FORMS:
            with self.subTest(form=form):
                # arrange
                sequences = _sequences()
                lines = [_source(form, sequence) for sequence in sequences]

                # act
                flagged = self._flagged_lines(lines)

                # assert
                rejected = {index + 2 for index, sequence in enumerate(sequences) if _polars_rejects(form, sequence)}
                self.assertEqual(rejected, flagged)

    def test_should_flag_only_records_polars_rejects(self) -> None:
        """Test that records input is never flagged where polars builds it, and bytes mixed with numbers is."""
        # arrange
        sequences = _sequences()
        lines = [_source("records", sequence) for sequence in sequences]

        # act
        flagged = self._flagged_lines(lines)

        # assert
        rejected = {index + 2 for index, sequence in enumerate(sequences) if _polars_rejects("records", sequence)}
        self.assertLessEqual(flagged, rejected)
        self.assertIn(lines.index('pl.DataFrame([{"c": 1}, {"c": b\'x\'}])') + 2, flagged)

    def test_should_flag_exactly_the_schema_values_polars_rejects(self) -> None:
        """Test that a literal is flagged against a `schema=` dtype where polars rejects it, for the claimed kinds."""
        # arrange
        cells: list[tuple[str, str, Any]] = []
        lines: list[str] = []
        for dtype, (kind, values) in product(SCHEMA_DTYPES, SCHEMA_VALUES.items()):
            for value in values:
                lines.append(f'pl.DataFrame({{"c": [{value!r}]}}, schema={{"c": pl.{dtype}}})')
                cells.append((dtype, kind, value))

        # act
        flagged = self._flagged_lines(lines)

        # assert
        for line, (dtype, kind, value) in enumerate(cells, start=2):
            always = all(_schema_rejects(dtype, other) for other in SCHEMA_VALUES[kind])
            by_value = kind == "int" and dtype in RANGED_DTYPES and _schema_rejects(dtype, value)
            self.assertEqual(always or by_value, line in flagged, f"{value!r} as {dtype}")
