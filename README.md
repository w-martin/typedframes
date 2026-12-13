# typedframes

[![CI](https://github.com/w-martin/typedframes/actions/workflows/publish.yml/badge.svg)](https://github.com/w-martin/typedframes/actions/workflows/publish.yml)
[![PyPI version](https://img.shields.io/pypi/v/typedframes.svg)](https://pypi.org/project/typedframes/)
[![Python versions](https://img.shields.io/pypi/pyversions/typedframes.svg)](https://pypi.org/project/typedframes/)
[![Coverage](https://coveralls.io/repos/github/w-martin/typedframes/badge.svg?branch=main)](https://coveralls.io/github/w-martin/typedframes?branch=main)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> ⚠️ **Project Status: Proof of Concept**
>
> `typedframes` (v0.17.0) is currently an experimental proof-of-concept. The core static analysis and mypy/Rust
> integrations work, but expect rough edges. The codebase prioritizes demonstrating the viability of static DataFrame
> column checking over production-grade stability.
>
**A Rust-fast linter for pandas and polars DataFrames. Catches column errors at lint-time, and gates CI on how
much of your codebase it can actually see — no schema classes required to start.**

```python
import pandas as pd

# Checker infers {order_id, amount, status} from usecols= — no schema class needed
orders = pd.read_csv("orders.csv", usecols=["order_id", "amount", "status"])
print(orders["amount"])  # ✓ OK
print(orders["revenue"])  # ✗ unknown-column — 'revenue' not in inferred column set
```

```shell
typedframes check src/ --coverage-fail-under=90
# src/pipeline.py:7:8: error[unknown-column] Column 'revenue' does not exist in inferred column set (defined at line 6)
# ✗ Found 1 error in 12 files (0.0s)
# ✗ DataFrame schema coverage 82.0% is below the required 90.0% (9/11 DataFrames had column info)
```

`--coverage-fail-under=N` is the same idea as a test-coverage or mypy type-coverage gate, applied to how many DataFrames
the checker can resolve to a concrete column list — a DataFrame it merely recognizes but can't resolve columns for
(a Feast retrieval whose entity_df isn't itself concrete, a bare `-> pd.DataFrame` return with no attached Schema)
does not count, and the first column accessed on it is flagged with an `unverifiable-column` warning (once per frame,
with the fix) rather than passed through silently.
See [DataFrame Schema Coverage Thresholds](#dataframe-schema-coverage-thresholds-opt-in).
Add `BaseSchema` classes later for cross-file awareness and IDE autocomplete — see [Quick Start](#quick-start).

---

## Table of Contents

- [Why typedframes?](#why-typedframes)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Column Inference](#column-inference)
- [Static Analysis](#static-analysis)
- [Jupyter Notebooks](#jupyter-notebooks)
- [DataFrame Schema Coverage Thresholds](#dataframe-schema-coverage-thresholds-opt-in)
- [Static Analysis Performance](#static-analysis-performance)
- [Type Safety With Multiple Backends](#type-safety-with-multiple-backends)
- [Advanced Usage](#advanced-usage)
- [Comparison](#comparison)
- [Pandera Integration](#pandera-integration)
- [Examples](#examples)
- [Philosophy](#philosophy)
- [FAQ](#faq)

---

## Why typedframes?

**The problem:** Many pandas bugs are column mismatches — you access a column that doesn't exist, pass a
DataFrame missing a column a function needs, or make a typo. These errors only surface at runtime, often in
production, and it's hard to know how much of a codebase is actually protected against them.

**The solution:** A fast standalone linter that infers column sets from your existing code (`usecols=`,
`dtype=`, method chains) and catches mismatches at lint-time — plus an opt-in coverage threshold so CI fails
when too much of the codebase is invisible to the checker. Add `BaseSchema` classes where you want cross-file
tracking and IDE autocomplete; they're a progressive enhancement, not a prerequisite.

**What you get:**

- ✅ **Works without schema annotations** - Column inference from `usecols=`, `columns=`, dict literals, and method chains catches errors on unannotated code
- ✅ **CI gate via coverage threshold** - `--coverage-fail-under=N` fails the build when too much of your codebase is invisible to the checker, the same way you'd gate on test coverage or a type checker's type-coverage number
- ✅ **Rust-fast** - Milliseconds, not seconds, even on hundreds of files; fast enough for pre-commit hooks and CI (see [benchmarks](#static-analysis-performance))
- ✅ **Cross-file awareness** - Add `BaseSchema` and typed return annotations to follow schemas across module boundaries
- ✅ **Refactor-safe access** - `df[Schema.column_group.s].mean()` (pandas) or `df.select(Schema.col.col)` (polars) instead of scattered string literals
- ✅ **Works with pandas AND polars** - Same schema API, native backend types
- ✅ **Dynamic column matching** - Regex-based ColumnSets for time-series data
- ✅ **Zero runtime overhead** - No validation, no slowdown
- ✅ **Type-safe backends** - Type checker knows pandas vs polars methods

---

## Installation

```shell
pip install typedframes
```
or
```shell
uv add typedframes
```

The `typedframes` command is a native Rust executable included in the wheel — no separate install
needed, and no Python process runs when you use it. Python is only needed for the schema classes and the mypy
plugin. `typedframes` itself has no required dependencies; add the extra for whichever backend(s) your code uses:

```shell
pip install typedframes[pandas]   # includes pandas
pip install typedframes[polars]   # includes polars
```

Linux wheels are built for glibc 2.28 or later (`manylinux_2_28`); on older distributions use the static executable
below.

Without Python, for example in a minimal container, each release also carries a static Linux executable
(`x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl`) with no libc dependency, so it runs on any distribution,
including Alpine and an empty `scratch` image:

```shell
curl -fsSL https://github.com/w-martin/typedframes/releases/latest/download/typedframes-x86_64-unknown-linux-musl.tar.gz \
  | tar -xz --strip-components=1 typedframes-x86_64-unknown-linux-musl/typedframes
./typedframes check src
```

Each archive has a matching `.sha256` file next to it, and a build provenance attestation signed by the release
workflow. To verify an archive you have downloaded:

```shell
gh attestation verify typedframes-x86_64-unknown-linux-musl.tar.gz --repo w-martin/typedframes
```

Where the Python interpreter may run code but no other executable may be started, set `TYPEDFRAMES_INPROC=1`. Then
`python -m typedframes` and the mypy plugin run the same checker inside the interpreter, through an extension module in
the wheel, instead of starting the `typedframes` executable. Results and exit status are the same; when the checker is
asked to capture its output (as the mypy plugin does), a usage error or a missing path comes back with it, and any
warning a command prints still goes to the terminal. Without the extension installed (for example from a source
distribution) `TYPEDFRAMES_INPROC=1` is an error. The `typedframes-py` command always runs in the interpreter, without
the variable. On a free-threaded (no-GIL) Python the extension needs Python 3.15t or later on Linux or macOS, and keeps
the GIL off; elsewhere free-threaded builds use the executable.

---

## Quick Start

### Run on existing code

The checker works from day one without any schema classes. Pass `usecols=` / `columns=` to your read calls and
column access is validated automatically — no schema classes needed:

```python
import pandas as pd

# Checker infers {order_id, amount, status} from usecols=
orders = pd.read_csv("orders.csv", usecols=["order_id", "amount", "status"])
print(orders["amount"])  # ✓ OK
print(orders["revenue"])  # ✗ unknown-column — 'revenue' not in inferred set
```

```shell
typedframes check src/
# src/pipeline.py:7:8: error[unknown-column] Column 'revenue' does not exist in inferred column set (defined at line 6)
# ✗ Found 1 error in 12 files (0.0s)
```

See [`examples/features/multi_file_inference/`](examples/features/multi_file_inference/) for a multi-file example with no `BaseSchema`
classes at all.

### Define Your Schema (Once)

Add `BaseSchema` classes when you want cross-file awareness and IDE autocomplete. Schemas travel with function return
types across module boundaries — the checker validates call sites even in files that have no `usecols=` of their own.

**Descriptors as a bridge:** define once in `Column(type=int)`, access as `df[UserData.user_id.s]` (pandas string
access) or `df.select(UserData.revenue.col)` (polars expression). Refactor by changing the descriptor definition —
all `.s` and `.col` references update automatically. No find-and-replace across string literals.

```python
from typedframes import BaseSchema, Column, ColumnSet


class SalesData(BaseSchema):
    date = Column(type=str)
    revenue = Column(type=float)
    customer_id = Column(type=int)

    # Dynamic columns with regex
    metrics = ColumnSet(type=float, members=r"metric_\d+", regex=True)
```

### Use With Pandas

```python
from typing import Annotated
import pandas as pd

# Annotate your variable — checker validates all column access below
df: Annotated[pd.DataFrame, SalesData] = pd.read_csv("sales.csv")

# String access — validated by the standalone checker
print(df["revenue"].sum())
print(df["profit"])  # ✗ unknown-column: Column 'profit' not in SalesData

# .s gives a refactor-safe string name from the descriptor
print(df[SalesData.revenue.s].sum())  # same as df['revenue'].sum()


# Type-safe function signature
def analyze(data: Annotated[pd.DataFrame, SalesData]) -> float:
    data["revenue"]  # ✓ Validated by checker
    data["profit"]  # ✗ unknown-column: 'profit' not in SalesData
    return data[SalesData.revenue.s].mean()
```

### Use With Polars

```python
from typing import Annotated
import polars as pl

# Annotate your variable — checker validates pl.col() references too
df: Annotated[pl.DataFrame, SalesData] = pl.read_csv("sales.csv")

# pl.col() references are now validated by the standalone checker
print(df.filter(pl.col("revenue") > 1000))
print(df.select(pl.col("profit")))  # ✗ unknown-column: Column 'profit' not in SalesData

# .col gives a refactor-safe polars expression from the descriptor
filtered = df.filter(SalesData.revenue.col > 1000)
grouped = df.group_by("customer_id").agg(SalesData.revenue.col.sum())
```

---

## Column Inference

The standalone checker works without any `BaseSchema` classes.  It infers column sets directly from data
loading calls and method chains, so you get column validation even on completely unannotated code.
`BaseSchema` is a progressive enhancement: it adds cross-file awareness and IDE autocomplete, but the
checker catches real bugs from day one without it.

### Inferred Schemas

When you pass `usecols=` (pandas) or `schema=` / `columns=` (polars), the checker builds an inferred column set
and validates all subscript access against it — no schema annotation required. A pandas `dtype=` mapping is not
a column list (it types some columns and says nothing about the rest); polars' `schema=` is complete. Writing a
new column (`df["new"] = ...`, `df[["a", "b"]] = ...`, `df.loc[mask, "flag"] = ...`) adds it to an inferred set;
only a declared `BaseSchema` rejects a column it does not list:

```python
# Checker infers {user_id, email} from usecols= — no annotation needed
df = pd.read_csv("users.csv", usecols=["user_id", "email"])
print(df["user_id"])  # ✓ OK — in usecols
# print(df["age"])     # ✗ Error: 'age' not in inferred column set
```

The checker also propagates column sets through method chains. Row-preserving operations (`filter`, `query`,
`head`, `tail`, `sort_values`, `dropna`, `fillna`, `ffill`, `bfill`, `reset_index`) pass the column set through
unchanged. Structural operations update it:

```python
from typing import Annotated

df: Annotated[pd.DataFrame, UserData] = pd.read_csv("users.csv")

# Subscript slice — inferred column set {user_id, email}
small = df[["user_id", "email"]]
# print(small["age"])  # ✗ Error: 'age' not in inferred column set

# rename() — old name removed, new name added
renamed = small.rename(columns={"email": "email_address"})
print(renamed["email_address"])  # ✓ OK

# drop() — column removed from inferred set
trimmed = df.drop(columns=["age"])
# print(trimmed["age"])  # ✗ Error: 'age' was dropped

# assign() — new column added to inferred set
augmented = df.assign(created_at="2024-01-01")
print(augmented["created_at"])  # ✓ OK

# query() / eval() strings — bare names are checked as columns
adults = df.query("age >= 18")  # ✓ OK
# df.query("agee >= 18")        # ✗ Error: 'agee' not in inferred column set
```

### Inference Gaps and Warnings

**untracked-dataframe — unannotated data ingestion (on by default)**

When a DataFrame is loaded via `pd.read_csv()` without `usecols=` or a schema annotation, the checker
assumes an *Unknown* state, bypasses strict column validation on it (to avoid false positives on columns
it simply can't see), and flags the load itself as a warning-level diagnostic.

For permissive Exploratory Data Analysis (EDA) work where you don't want that noise yet, downgrade it to
a quiet info-level note with `--lenient-ingest`:

```shell
typedframes check src/ --lenient-ingest
```

By default, loading a DataFrame without a schema or `usecols=` produces:

```python
df = pd.read_csv("users.csv")
# ⚠ untracked-dataframe: columns unknown at lint time; specify `usecols`/`columns`, or
#   annotate the variable's type, e.g. `df: Annotated[pd.DataFrame, MySchema] = pd.read_csv(...)`
```

Fix option 1 — annotate with a schema:
```python
from typing import Annotated

df: Annotated[pd.DataFrame, UserData] = pd.read_csv("users.csv")
```

Fix option 2 — pass `usecols=`:
```python
df = pd.read_csv("users.csv", usecols=["user_id", "email"])
```

**dropped-unknown-column — dropped column does not exist**

Emitted when `drop(columns=[...])` names a column that isn't in the inferred set:

```python
from typing import Annotated

df: Annotated[pd.DataFrame, UserData] = pd.read_csv("users.csv")
trimmed = df.drop(columns=["nonexistent"])
# ⚠ dropped-unknown-column: Dropped column 'nonexistent' does not exist in UserData
```

**Even without a column list, what a frame lost is known.** After
`items.drop(columns=["created_at"], inplace=True)`, `items = items.rename(columns={"old": "new"})` or
`pd.get_dummies(df, columns=["category"])`, reading `created_at`, `old` or `category` off that frame is an
`unknown-column` error, and reading a column ahead of the only statement that assigns it is the warning
`column-read-before-assignment` (the data may already have it). `a.merge(b)` follows pandas' `_x`/`_y`
(or `suffixes=`) renaming of the columns both sides carry. A column read once on such a frame, named nowhere
else in the file, and one slip from exactly one name the code does mention raises the warning
`likely-column-typo`. Details in
[the usage guide](docs/usage.md#frames-known-only-by-name) and the
[method matrix](docs/method-matrix.md).

**Branches.** Each branch of an `if`/`elif`/`else` and each `case` of a `match` is checked from the frame
as it was before it. After it, the frame has the columns any path that gets there left it with: a column is
missing only if every such path lacks it (an `if` with no `else`, or a `match` with no catch-all case, counts
the path that skips it). A path that ends in `return`, `raise` or `sys.exit()` does not count, nor does one
that never bound the name; `break` and `continue` take theirs to the end of the loop, through any `finally`
on the way, and a `finally` is checked from every way out of its `try`. A `for` or `while` body may run no
times, unless it loops over a literal that is not empty or is `while True`, and when it changes a frame it is
checked again as a later iteration starts, so a column it adds further down is not reported missing. A
`while "a" in df.columns:` loop with no `break` leaves `df` without `a`. An `except` starts from what any
statement of its `try` could have left. A name some path leaves without a tracked frame is not followed past
the branch. A name bound by `(d := df.drop("b"))` is followed like an assignment.

**Loops.** A loop over a literal of at most eight values is followed one value at a time, each iteration
from where the last left the frame, so `for c in ["b", "c"]: if c == "b": continue` drops only on the
second, and `for c in ["a", "zz"]: df[c]` reads each value as a column; so is a comprehension over a
literal. A loop over a few frames is followed once per frame, so `d["FamilySize"] = ...` adds the column to
each: `for d in [train, test]:`, a name bound to such a list (and grown by `append`/`extend`/`+=`), a dict's
`.items()`/`.values()` (literal or bound to a name), `enumerate(..)`, and `zip(..)` with a literal list. A list
changed any other way is no longer followed, and a loop over frames that can't be followed once per frame,
or a write through `data[i][..]`, leaves each frame's columns open. So does a change made through what a frame
hands out (`df.groupby("k").obj`, `df.style.data`), a callable given to it that may change it
(`df.where(lambda d: d.insert(..))`, `df.pipe(g)`), a helper that reaches its parameter through another name,
a container or a closure, or carries a decorator, a function, method or class of the project that changes or keeps
the frame at any argument position or keyword, or a name bound to a call that may give the frame back as itself
(`e = ident(df)`). After `df.reset_index(inplace=True)` the columns are open unless `drop=True`. The row of
`for _, row in df.iterrows()` is checked like the frame (`row["zz"]`), and so is the named tuple of `for row in df.itertuples()`
(`row.zz`). A test the checker can decide takes its branch alone: a comparison of the loop's value,
`d is train` in a loop over frames, or `"a" in df.columns` that is certainly false, of a frame whose column
list is exact (a literal, or one only written to in ways the checker follows).

**Reads.** `df.style`, `df.plot`, a private `df._name` and every other attribute or method of a pandas or
polars frame is never read as a column, and a column of a frame no name holds is checked like one of a named
frame: `df.sort("a")["zz"]`, `df[df["a"] > 1]["zz"]`, `pd.concat([a, b])["zz"]`, `df.groupby("k").first()["zz"]`,
`a.join(b.set_index("k"), on="k")["zz"]`, `df.select(pl.exclude("a"))["a"]`, `df.group_by("k").len()["zz"]`,
`pl.concat([..], how="diagonal")["zz"]`. `df.at[row, "new"] = v` and `df.insert(0, column="new", ..)` add
`new`. The columns of `reset_index()` (`index` first for a default index), `set_index(k).reset_index()`,
`df["k"].value_counts().reset_index()` (`k`, `count`), `groupby(k).v.sum().reset_index()`,
`groupby(k).sum().reset_index()`, `groupby(k, as_index=False)` reductions and `set_axis([..], axis=1)` are
followed, and `fillna(value)` keeps the dtypes it can't change. `df["v"].str` on a number, boolean or
temporal column, and `.dt` on a number, boolean or string column, is `column-type-mismatch`: pandas and polars
both raise.

**Polars calls that polars itself rejects.** Each of these is an error where both sides are known:
- `duplicate-column`: a `select`, `with_columns` or `group_by(..).agg` that outputs one name twice
  (`df.select(pl.col("a"), pl.col("b").alias("a"))`, counting the group keys), a `rename` onto a name the
  frame keeps, `hstack` or `pl.concat(how="horizontal")` of frames sharing a name, a constructor's
  `schema=["a", "a"]`, or a `join` (inner, left, full or cross) whose suffixed right-hand name the left
  already has.
- `column-type-mismatch`: a `pl.DataFrame`, `pl.LazyFrame`, `pl.from_dict` or `pl.Series` built from
  literals that polars' strict inference rejects (`[1, "x"]`, or `[1, 2.5]`: the first non-null element sets
  the dtype), a literal its `schema=`/`schema_overrides=` dtype can never hold (`"x"` as `pl.Int64`), an
  integer outside its dtype's range (`-1` as `pl.UInt8`, `300` as `pl.Int8`), join keys of different kinds
  (an int and a str, a `Date` and a `Datetime`; integer widths join, and datetime units and time zones are
  not compared), or a frame stacked by `pl.concat`/`vstack` whose column dtype differs from the first frame's.
- `missing-column`, `extra-column` or `column-order-mismatch`: a frame stacked vertically whose columns are
  not the first frame's, in its order.
- `column-length-mismatch`: list columns of different lengths in one constructor, or a `schema=` list naming
  a different number of columns than the data has.
- `unknown-column` for a column name a method looks up: polars `cast({..})`, `drop(..)` (unless
  `strict=False`), `drop_nulls`/`unique(subset=)`, `top_k(by=)`, `unpivot`, `pivot`, `partition_by`,
  `get_column`, `get_column_index`, `item`, `rows_by_key`, `group_by_dynamic`, `upsample`, `rolling`,
  `join_asof(on=)`, `unnest`, `filter(name=..)`, `.over(.., order_by=..)`,
  `pl.col(..).sort_by(..)`, and the names given to `pl.col("a", "b")`, `pl.struct`, `pl.concat_str`,
  `pl.concat_list`, `pl.coalesce` and the `*_horizontal` functions; pandas `astype({..})`, `dropna(subset=)`,
  `duplicated(subset=)`, `set_index`, `nlargest`/`nsmallest`, `rename(.., errors="raise")`,
  `groupby(..).agg({..})`, `df.at[row, "col"]` and `pd.get_dummies(df, columns=[..])`.
- `column-type-mismatch` for `group_by(k).sum()`/`.mean()`/`.median()` of a frame with a string column
  besides the keys.
- `missing-attribute`: an attribute a polars frame does not have, read as `df.name`: a column (polars has
  no attribute access to columns; read it as `df["name"]`) or a pandas attribute such as `df.at`. A file
  that registers a polars namespace is not checked for it. On pandas, `df.pandera` is the accessor pandera
  registers, not a column.

**pandas calls that pandas itself rejects.** A `merge` (or `pd.merge`) whose keys pandas will not compare
(a number and a string, or a datetime or timedelta and anything else) is `column-type-mismatch`, as is a key
matched against the right's index from `set_index` (`join(b.set_index("k"), on="k")`,
`right_index=True`), and one whose `suffixes=` renames neither side of a shared column is
`duplicate-column`. In a file that imports
pandas and not polars, a `join` of frames that share a column name with no `lsuffix=`, `rsuffix=` or
`suffixes=` is `duplicate-column` too. The key rules are measured against the installed pandas.

Unaliased expressions are named the way polars names them: `pl.col("a") * 2` is `a`, `2 * pl.col("a")` is
`literal`; one passed through `.pipe(..)` or a renaming namespace is left unnamed.

### Function Parameter Contracts

Beyond validating access at the point it happens, the checker infers a *contract* for any function's
first parameter: every column the function needs, drawn from what its body accesses or — taking priority —
from a schema annotation on the parameter itself. Calling that function with a DataFrame that doesn't
satisfy the contract is caught at the **call site**, across files:

```python
# transforms.py
def contact_label(customers):
    return customers["name"] + customers["email"]
```

```python
# pipeline.py
customers = load_customers(path)  # inferred columns: {customer_id, name, region}
contact_label(customers)
# ✗ missing-column: 'customers' passed to contact_label (transforms.py:2) is missing
#   column(s) {email} — available: {customer_id, name, region}, required: {email, name}
```

The body counts only when every statement in it runs on each call: a read behind an `if`, a loop, a
conditional expression or `and`/`or` (`if "a" in df.columns: return df["a"]`) is no requirement.

The contract is resolved *transitively*: if a function only forwards its parameter to other functions
(`step1 = preprocess(df); step2 = enrich(step1)`), the checker follows the chain and unions their
requirements, catching a missing column even when no single function in the chain touches it directly.
Column-list slices (`df[["a", "b"]]`) contribute to the contract too.

Every other parameter has a contract too: the columns the body reads off it on every path, before
anything could have added them (reads after a branch, loop or `return`, or after the frame is written
to or handed to another function, don't count). Arguments are matched to parameters by position and by
keyword (`combine(left, right=orders)`), and a parameter passed straight on to another helper takes on
that helper's requirement, one level deep. A call is checked only when its callee is one known function:
a local function, an imported one, `module.helper(...)`, `self.helper(...)` (unless an instance
attribute of that name shadows it, a subclass in another file overrides it, or one in the same file
overrides it with a different requirement), or a method on a `Protocol`-typed receiver whose every
implementation in the project requires the same columns. Calls with `*args`/`**kwargs`, names bound to
two functions, and frames whose columns are unknown are left alone.

**Annotations as contracts.** Every parameter annotated with a schema is checked where it is passed:
keyword-only, optional (`Optional[...]`, `X | None`) and quoted ones, and each argument an annotated
`*args`/`**kwargs` collects. So are `Class.static_method(..)` and `Class.class_method(..)` calls, through a
subclass too, and `Class.method(instance, frame)`. A function annotated `-> Annotated[pl.DataFrame, Schema]` must return a
frame with every column `Schema` declares, and `x: Annotated[pl.DataFrame, Schema] = frame` must assign
one: a known frame without one is `missing-column` (an unknown one is left alone), as is a frame known only
by name that dropped a declared column. `Annotated[<frame>, Schema, ...]`, with a trailing `...`, leaves the
frame open: the schema's columns are still required where it is passed, but reading another column off it
is not an error. A `ColumnSet`'s own name and a `regex=True` set's patterns are never required. A
module-level alias (`Readings = Annotated[...]`, `X: TypeAlias = ...`, `type X = ...`), in the same file or
imported from another, reads as what it stands for: it is read through the module it comes from
(`from m2 import Frame`, `m2.Frame` after `import m2`, or a package that re-exports it), so two modules may
each define their own `Frame`.

**Frames held by other objects.** `members.frame["spnd"]`, with `members: Members` and `frame` a field `Members`
annotates as a frame, is `unknown-column` when every place in the project that stores into the field, notebooks
included, stores a query result whose SQL selects no `spnd` (or a frame literal without it), and every other use of the
field is known only to read it. When a store is something else, the frame may be changed or replaced where the checker
cannot see (handed to a call not known only to read it, kept elsewhere, reached by `getattr`, `setattr`, `__dict__` or
`inspect.getmembers`, a class with its own `__setattr__`, `__post_init__` or another decorator, a class referred to
other than by calling it or built by a library such as pydantic, a holder reached through a `Protocol` or a decorated
function, changed through what it hands out such as `.groupby(..).obj` or a callable given to it, handed to a setter or
operator of the project that may change it, or handed to a helper that reaches it through another name, container,
loop or closure), or the check covers less than the whole project, the
field keeps
its annotation: with a schema that has `spend`, it is a `likely-column-typo` warning. See [the usage guide](docs/usage.md#frames-known-only-by-name).

**pyrefly's schema classes.** A class with no base, decorator or method whose body is only polars dtype
annotations (`station: pl.String`, `temp: pl.Float64`) is read as a schema, the form pyrefly checks, so the
same class serves both tools. Like pyrefly, typedframes matches it exactly unless the annotation ends in
`...`: an argument, `return` or annotated assignment with a column the class does not declare is
`extra-column`, and one whose columns are in another order is `column-order-mismatch`. The order counts only
where it is certain: a frame built from a literal (`DataFrame`, `LazyFrame`, `from_dict`), a `schema=` mapping
or a polars `read_*(columns=[..])`, a `select` of named columns, a `group_by(..).agg(..)` (keys first), a
side-by-side `concat`/`hstack` of such frames, and `drop`, `rename`, `with_columns` (new columns last), row
filters and `lazy`/`collect` of one of those. A `BaseSchema` stays a subset match.
pyrefly does not read `BaseSchema` classes.

**Dtypes.** A schema's `Column(type=int)` or `x: pl.Int64` declares a dtype, and a frame passed to, returned
from or assigned to an annotated name whose column has a different one is `column-type-mismatch`.
`Column(type=int)` takes any integer width and `type=float` either float width (other types map as pyrefly
maps them: `str` is `String`, `bool` `Boolean`, and so on); a polars dtype takes only itself. A frame's dtypes
come from a literal constructor (`pl.DataFrame({"temp": [1]})` is `Int64`), a polars
`schema=`/`schema_overrides=`, a pandas `read_csv(dtype=)`, or `cast`/`astype`. They are followed through
chains written in place or assigned: row filters and slices, `select`, `rename`, `drop`, `with_columns`, a
polars `join`, a pandas inner `merge`, a vertical `concat` of frames that agree, `group_by(..).agg` keys and
their `min`/`max`/`first`/`last`, `lazy`/`collect`, and pandas `df[[..]]`/`df.loc[..]`. A column computed any
other way has no known dtype. Once a frame may have been written to (a column assignment or in-place method, through
any name bound to it; a pandas frame handed to a function that may change it, or a polars one handed to a
function of the file that edits it in place; or a frame put in a list, tuple, set or dict, which may be
written through later) its dtypes are no longer known, and a function reading a frame it closes over does not
use them either. `w = src` follows the same frame under both names until either is written to, then only the
name written through.

**Known limitations:**
- Cross-file delegate/schema resolution follows `from module import name`, plain `import module` +
  `module.helper(df)` attribute access, and `from module import *` wildcard imports. A dotted import with no
  alias (`import a.b.c`) only binds the first segment (`a`), matching Python's own binding rules, so a
  deeply nested submodule accessed without an alias is not tracked.
- Contract inference is a single top-to-bottom pass over a function body, not full control-flow analysis.
  Deeply nested control flow (nested `try`/`except`, `match`, comprehensions) may under-report a function's
  true requirements.
- A cycle in the delegate graph (mutually- or self-delegating helpers) contributes only each function's own
  direct requirements to the cycle, not the full transitive union — conservative rather than exhaustive.
- The first parameter's transitive delegate chain, resolved at the index level, may still follow a bare
  delegate name to whichever plainly-imported module defines it first.

### See Also

- [`examples/features/inference_example.py`](examples/features/inference_example.py) — single-file walkthrough of all four inference
  scenarios with annotated ✓/✗ comments.
- [`examples/features/multi_file_inference/`](examples/features/multi_file_inference/) — multi-file project checked with
  `typedframes check examples/features/multi_file_inference/`; no `BaseSchema` anywhere. Includes a function
  parameter contract violation caught at the call site (`missing-column`).
- [`examples/features/multi_file_with_schema/`](examples/features/multi_file_with_schema/) — same scenario with `BaseSchema`
  classes; the checker follows schemas across module boundaries via the project index.
- SQL / data-warehouse column inference — the column set is inferred from a query's `SELECT` list instead of
  `usecols=`/`columns=`, including tracing the query back through a single-assignment variable, a `.sql` file, a
  query accessor (`repo.get(query.inference)` with `inference.sql` beside the imported `query`, even when the
  repository's package cannot be read), or the project code that reads the file (constants, loader functions, folder
  scans, query objects, enums and jinja templates, across modules); where a query cannot be followed, the warning
  names the place it stopped,
  and dialect-aware identifier case folding (`sql_dialect` in `pyproject.toml` — see [Project-level
  configuration](docs/api/cli.md#project-level-configuration)):
  [`examples/sql_connectors/snowflake/`](examples/sql_connectors/snowflake/), [`examples/sql_connectors/bigquery/`](examples/sql_connectors/bigquery/),
  [`examples/sql_connectors/athena/`](examples/sql_connectors/athena/), [`examples/sql_connectors/redshift/`](examples/sql_connectors/redshift/),
  [`examples/sql_connectors/databricks/`](examples/sql_connectors/databricks/), [`examples/sql_connectors/pyspark/`](examples/sql_connectors/pyspark/),
  [`examples/sql_connectors/duckdb/`](examples/sql_connectors/duckdb/), [`examples/sql_connectors/connectorx/`](examples/sql_connectors/connectorx/),
  [`examples/sql_connectors/sqlalchemy/`](examples/sql_connectors/sqlalchemy/) (Core `select()` and declarative models, not just raw SQL text),
  [`examples/sql_connectors/feast/`](examples/sql_connectors/feast/) (feature-store retrieval, registered as an *open* schema since
  `entity_df`'s own columns aren't enumerable in general), and
  [`examples/sql_connectors/azure_synapse/`](examples/sql_connectors/azure_synapse/) (Azure's closest analog to Athena, including T-SQL's
  `[bracket-quoted]` identifier convention). A wrapper function that case-folds a connector's result before
  returning it (`.rename(columns=str.lower)`, `df.columns = df.columns.str.lower()`) is traced cross-file
  too — see [docs/usage.md's "Supported column-set transforms"](docs/usage.md#supported-column-set-transforms).

---

## Static Analysis

typedframes provides **two ways** to check your code:

### Option 1: Standalone Checker (Fast)

```shell
# Blazing fast Rust-based checker
typedframes check src/

# Output (ty-style, auto-colored in terminals):
# src/analysis.py:23:8: error[unknown-column] Column 'profit' not in SalesData
# src/pipeline.py:56:8: error[unknown-column] Column 'user_name' not in UserData
# ✗ Found 2 errors in 47 files (0.0s)
```

**Features:**
- Catches column name errors
- Validates schema mismatches between functions
- Validates function parameter contracts across files, including transitively through chains of
  helper functions (`missing-column`)
- Checks both pandas and polars code
- Significantly faster than mypy (see benchmarks below)

**Use this for:**
- Fast feedback during development
- CI/CD pipelines
- Pre-commit hooks

**Configuration:**
```shell
# Check specific files
typedframes check src/pipeline.py

# Check directory (builds cross-file index automatically)
typedframes check src/

# Fail on any error (for CI)
typedframes check src/ --strict

# JSON output
typedframes check src/ --output-format=json

# Check a single file (follows that file's own imports, not the whole project)
typedframes check src/pipeline.py

# Skip the cross-file index entirely (every file in isolation, fastest)
typedframes check src/ --no-index

# Suppress all warnings (untracked-dataframe, dropped-unknown-column)
typedframes check src/ --no-warnings

# Enforce minimum DataFrame schema coverage (see below)
typedframes check src/ --coverage-fail-under=90

# Show which DataFrames lack column info, per file
typedframes check src/ --coverage-detail=term-missing
```

To suppress warnings project-wide, add to `pyproject.toml`:
```toml
[tool.typedframes]
enabled = true
warnings = false
```

### Option 2: Mypy Plugin (Comprehensive)

```shell
# Add to pyproject.toml
[tool.mypy]
plugins = ["typedframes.mypy"]

# Or mypy.ini
[mypy]
plugins = typedframes.mypy

# Run mypy
mypy src/
```

**Features:**
- Full type checking across your codebase
- Catches column errors AND regular type errors
- IDE integration (VSCode, PyCharm)
- Works with existing mypy configuration

**Use this for:**
- Comprehensive type checking
- Integration with existing mypy setup
- IDE error highlighting

### Supported Operations

The checker tracks schema changes through `rename`, `drop`, `assign`, `select`, `pop`,
`insert`, `del`, subscript assignment, `merge`, and `concat`. Row-passthrough operations
like `filter`, `query`, `head`, `sort_values`, and `dropna` are validated without schema
changes. Operations with runtime-dependent output (`join`, `pivot`, `melt`, `groupby`,
`apply`, etc.) are left untracked to avoid false positives.

See the full [Method Matrix](https://typedframes.readthedocs.io/en/latest/method-matrix/)
for the complete list of tracked, passthrough, and untracked operations, plus the error
code reference.

### Pre-commit Hook

```yaml
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: typedframes
        name: typedframes check
        entry: typedframes check . --strict
        language: python
        additional_dependencies: ["typedframes==0.17.0"]
        types_or: [python, jupyter]
        pass_filenames: false
```

`pass_filenames: false` is deliberate: the checker takes a single path and builds its
cross-file index from it, so one run per commit still sees the modules the commit didn't
touch — a per-file invocation would lose that. `--strict` is what makes the hook block
the commit: `typedframes check` exits 0 by default even when it finds real errors. Add
the coverage gate to the same line:

```yaml
        # with coverage gating
        entry: typedframes check . --strict --coverage-fail-under=90
```

This repository also ships a `.pre-commit-hooks.yaml`, so once a tagged release contains
it you can point `repo:` straight at `https://github.com/w-martin/typedframes` with a
`rev:` and drop the boilerplate above. That form needs a Rust toolchain wherever the hook
runs — pre-commit's python installer builds the repository from source rather than
fetching a wheel — so the local hook stays the quicker one to install either way.

### GitHub Actions

```yaml
# .github/workflows/typedframes.yml
name: typedframes
on: [push, pull_request]

jobs:
  typedframes:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      # No tagged release contains action.yml yet. Repin this to that tag once one
      # ships: an unpinned third-party action is a supply-chain risk, and @main is a
      # stopgap rather than a recommendation.
      - uses: w-martin/typedframes@main
        with:
          path: src/
          coverage-fail-under: "90"
```

The action installs the PyPI wheel into a throwaway virtualenv and runs the checker with
`--output-format=github`, so errors arrive as annotations on the pull request diff.

| Input | Default | |
|-------|---------|-|
| `path` | `.` | File or directory to check |
| `version` | `latest` | PyPI version to install, e.g. `"0.17.0"` |
| `strict` | `true` | Fail the step on errors — `typedframes check` exits 0 without it |
| `coverage-fail-under` | *(unset)* | Minimum DataFrame schema coverage, e.g. `"90"` |
| `coverage-detail` | `summary` | Or `term-missing` for the per-file breakdown, `explain` to diagnose a lower-than-expected total |
| `no-warnings` | `false` | Suppress warning-level diagnostics |
| `args` | *(empty)* | Escape hatch for `--no-index`, `--lenient-ingest`, `--no-info` |

### Fixing Untyped DataFrames (`suggest`)

For a DataFrame the checker can't resolve columns for, `typedframes suggest` works out a fix from the columns the rest
of its scope reads: a `usecols=`/`columns=` added to a plain `read_csv` or `read_parquet`, or else a column selection on
the line after the load. It is a dry run that prints diffs. Each site has a two-word name (`quiet-amber`) shown next to it.

```shell
typedframes suggest src/                              # dry run: prints diffs, changes nothing
typedframes suggest src/ --apply                      # write the safe suggestions
typedframes suggest src/ --apply --only quiet-amber   # act on just that site
typedframes suggest src/ --interactive                # ask about each suggestion
typedframes suggest notebooks/ src/                   # several paths, each looked at on its own
```

Edits need a clean git work tree and tracked files, each edited file is re-checked in memory before anything is written,
and the files are written together or not at all. See the
[full guide](docs/usage.md#suggesting-fixes-suggest).

### Reporting a Problem (`report`)

If `check` or `suggest` gets a site wrong and the code can't be shared, `typedframes report quiet-amber src/` prints a
bug-report body with a redacted copy of the code around that site, checked against the checker so it reproduces the same
result. `typedframes report --all src/` does this for every untyped site, grouped by why the checker decided as it did; add `--format compact` for a few lines per group that fit in one screenshot. A frame passed to a call the checker can't follow says what kind of callee it was (a function in this file, an imported function with no summary, a method of another object, ...), and `--outcome untracked` lists the frames used like a DataFrame that the checker doesn't track at all.
Redacted is not anonymous: read it before posting, and don't use it on code you aren't allowed to share. See
[Reporting a problem](docs/usage.md#reporting-a-problem-report), and
[Security and data handling](docs/security.md) for what the tool reads, writes and connects to.

---

## Jupyter Notebooks

The standalone checker reads `.ipynb` files directly — no `nbconvert`, no `jupytext`, no
flag, no conversion step. Notebooks are parsed with
[`ruff_notebook`](https://github.com/astral-sh/ruff/tree/main/crates/ruff_notebook), the
same crate Ruff uses for its own notebook support:

```shell
# Check one notebook
typedframes check analysis.ipynb

# Check a directory — .py and .ipynb files are both picked up, no flag needed
typedframes check notebooks/

# Output — `cell N` is the notebook's Nth cell; line:col are relative to that cell:
# analysis.ipynb:cell 6:2:1: warning[untracked-dataframe] columns unknown at lint time; specify
#   `usecols`/`columns`, or annotate the variable's type
# analysis.ipynb:cell 10:1:1: error[unknown-column] Column 'revenue' does not exist in Orders
#   {amount, customer_id, order_id} (defined at analysis.ipynb cell 2:8)
# ✗ Found 1 error, 2 warnings in 1 file (0.0s)
```

**Features:**
- ✅ Auto-detected — every `.ipynb` under a checked path, alongside `.py` files
- ✅ Diagnostics reported as `cell N:line:col`, mapped back to the cell that produced them
  rather than a line number in the raw notebook JSON — including a same-notebook schema's
  `(defined at ...)` cross-reference
- ✅ Same error codes, severities, and flags as `.py` files: `--strict`,
  `--output-format`, `--no-warnings`, `--lenient-ingest`, coverage thresholds
- ✅ IPython magics and shell escapes parse natively (`%matplotlib inline`, `%%time`,
  `!pip install ...`) — nothing has to be stripped first
- ✅ `# typedframes: ignore` suppresses a diagnostic on a line inside a cell, same as in a
  `.py` file
- ✅ A schema imported from a project `.py` module resolves through the cross-file index,
  so `orders = load_orders()` in a notebook is validated against the schema on
  `load_orders`' return annotation
- ✅ `.ipynb_checkpoints/` is pruned by default, so stale checkpoint copies aren't
  re-reported

**Caveats:**
- ❌ The mypy plugin ([Option 2](#option-2-mypy-plugin-comprehensive)) is `.py`-only —
  mypy reads Python source files, so notebook checking is standalone-checker-only
- ❌ `cell N` counts *every* cell in the notebook, markdown and raw cells included — so
  the number is a cell's position in the notebook, not "the Nth code cell"
- ❌ A notebook is never a *source* of schemas for other files (Python can't import an
  `.ipynb`); a schema defined in a notebook is visible only inside that notebook
- ❌ A notebook that isn't valid notebook JSON, whose kernel isn't Python, or whose code
  doesn't parse is skipped with a message on stderr and the run continues — a skip alone
  never fails the run, `--strict` included
- ❌ Under `--output-format=github`, the annotation's `line`/`col` stay cell-relative and
  the cell number moves into the annotation title, since GitHub annotations address raw
  file lines and an `.ipynb` is JSON rather than source text

### See Also

- [`examples/features/ipynb_example.ipynb`](examples/features/ipynb_example.ipynb) — a
  runnable notebook with one schema, an IPython magic, and three intentional bugs
  (`untracked-dataframe`, `dropped-unknown-column`, `unknown-column`), all caught by
  `typedframes check ipynb_example.ipynb` without running a cell.

---

## DataFrame Schema Coverage Thresholds (Opt-In)

**DataFrame schema coverage** is the fraction of DataFrames `typedframes check` could
resolve column information for — the analogue of the "type coverage" reported by mypy,
pyright, and pyre, and unrelated to test coverage. That number is informational by
default. If you want it enforced — failing the run when too much of your code is
invisible to the checker — enable a threshold:

```toml
[tool.typedframes.coverage]
enabled = true
fail_under = 90.0
```

or as a one-off, without touching config:

```shell
typedframes check src/ --coverage-fail-under=90
```

This is **entirely opt-in** — with no `[tool.typedframes.coverage]` table and no
`--coverage-fail-under`, nothing changes: no threshold, no exit-code difference. Per-path
overrides (e.g. a lower bar for `legacy/**`), a `--coverage-detail=term-missing`
breakdown of exactly which DataFrames cost you coverage (as text or, combined with
`--output-format=json`, as structured JSON), and the full config reference all live in
the
[DataFrame schema coverage thresholds guide](docs/usage.md#dataframe-schema-coverage-thresholds).

Some DataFrames are recognized but never resolve to a concrete column list — a Feast
retrieval whose `entity_df` isn't itself concretely typed, or a bare `-> pd.DataFrame`
return with no attached `Schema`. These do **not** count as covered, and accessing any
column on one is flagged with an `unverifiable-column` warning (once per frame, not once per use) rather
than passed through silently — the checker genuinely doesn't know whether the column exists, so it
says so instead of guessing either way; a warning rather than an error, because not knowing is not the
same as being wrong (it fails the run under `--strict`). Inside a `test_*` function the warning is not raised: the test's own reads are the run-time check. A Feast retrieval whose `entity_df` argument IS a concretely typed
DataFrame is fully resolved instead: Feast's real output is `entity_df`'s own columns
plus the requested features, so both halves get checked normally. See
[Unresolved schemas](docs/usage.md#unresolved-schemas-recognized-but-not-column-checked).

## Static Analysis Performance

Fast feedback reduces development time. The typedframes Rust binary provides near-instant column checking.

**Benchmark results** (median of 5 runs ± one standard deviation, 3 warmup, caches cleared between runs):
*2026-12-12 · Darwin 27.2.0 · arm · CPython 3.15.0 · 64GiB RAM · Great Expectations pinned @ 1.23.2*

| Tool | Version | What it does | typedframes (12 files) | great_expectations (494 files) |
|------|---------|--------------|------------------------|--------------------------------|
| typedframes | 0.17.0 | DataFrame column checker | 20.8 ± 0.3 ms | 132.9 ± 1.8 ms |
| ruff | 0.17.7 | Linter (no type checking) | 26.2 ± 0.6 ms | 199.9 ± 3.3 ms |
| ty | 1.4.0 | Type checker | 44.8 ± 0.9 ms | 121.1 ± 2.9 ms |
| pyrefly | 1.5.3 | Type checker | 110.1 ± 4.8 ms | 255.0 ± 20.2 ms |
| mypy | 2.4.1 | Type checker (no plugin) | 1.91 ± 0.03 s | 3.24 ± 0.07 s |
| mypy + typedframes | 2.4.1 | Type checker + column checker | 1.96 ± 0.07 s | 3.52 ± 0.08 s |
| pyright | 1.1.414 | Type checker | 687.2 ± 45.3 ms | 4.09 ± 0.07 s |

*Run `uv run python benchmarks/benchmark_checkers.py` to reproduce.*

*pyrefly runs with no `pyrefly.toml`, so it uses its `basic` preset. That preset still runs DataFrame inference
but reports no DataFrame errors; those need `preset = "default"` or stricter.*

The typedframes binary resolves column names within a file and, when a project index is present, across files too.
Run `typedframes check src/` to build the index automatically and catch errors like `df = load_users(); df["typo"]`
even when `load_users` is defined in another module. Checking a single file
(`typedframes check src/pipeline.py`) builds a smaller index from that file's own imports instead of walking the whole
project, so it still resolves `load_users` without paying for files it never references. Pass `--no-index` to skip the
index entirely and check each file in isolation. Full type checkers (mypy, pyright, ty, pyrefly) analyze all Python types across
your entire codebase. Use both: the binary for fast iteration, mypy for comprehensive checking.

The standalone checker is built with [`ruff_python_parser`](https://github.com/astral-sh/ruff) for Python AST
parsing.

**Note:** ty (Astral) does not currently support mypy plugins, so use the standalone binary for column checking with ty.

### Index Cache and Parallelism

Files are indexed and checked in parallel, one worker per core (up to 16). Set `TYPEDFRAMES_JOBS=1` to run on a single thread, or
a number to cap the workers.

What the checker learns about each file is also cached on disk and reused for every file whose contents have not
changed, so repeat runs only re-index what you edited. A cached run reports exactly what an uncached run would. The cache
lives in your per-user cache directory by default (`~/Library/Caches/typedframes` on macOS, `~/.cache/typedframes` on
Linux), so nothing is added to your repository.

```shell
typedframes cache path         # where is it?
typedframes cache clear        # delete it
typedframes check src/ --no-cache                        # skip it for one run
typedframes check src/ --cache-dir .typedframes_cache    # keep it in the project instead
typedframes cache gitignore    # add a project-local cache directory to .gitignore
```

To set it permanently, use the `TYPEDFRAMES_CACHE_DIR` environment variable or `pyproject.toml`; a relative path is
relative to the project:

```toml
[tool.typedframes]
cache_dir = ".typedframes_cache"
```

The order of precedence is `--no-cache`, `--cache-dir`, `TYPEDFRAMES_CACHE_DIR`, `cache_dir`, then the default. See
`typedframes cache --help`.

---

## Type Safety With Multiple Backends

typedframes uses **native backend types** to ensure complete type safety:

```python
from typing import Annotated
import pandas as pd
import polars as pl
from typedframes import BaseSchema, Column


class UserData(BaseSchema):
    user_id = Column(type=int)
    email = Column(type=str)


# Pandas pipeline - type checker knows pandas methods
def pandas_analyze(df: Annotated[pd.DataFrame, UserData]) -> Annotated[pd.DataFrame, UserData]:
    return df[df["user_id"] > 100]  # ✓ Pandas syntax


# Polars pipeline - type checker knows polars methods
def polars_analyze(df: Annotated[pl.DataFrame, UserData]) -> Annotated[pl.DataFrame, UserData]:
    return df.filter(pl.col("user_id") > 100)  # ✓ Polars syntax


# Use native types throughout
df_pandas: Annotated[pd.DataFrame, UserData] = pd.read_csv("data.csv")
df_polars: Annotated[pl.DataFrame, UserData] = pl.read_csv("data.csv")

pandas_analyze(df_pandas)  # ✓ OK
polars_analyze(df_polars)  # ✓ OK
```

---

## Advanced Usage

### Merges, Joins, and Filters

Schema-typed DataFrames preserve their type through common operations:

**Pandas:**

```python
from typing import Annotated
import pandas as pd
from typedframes import BaseSchema, Column


class UserSchema(BaseSchema):
    user_id = Column(type=int)
    email = Column(type=str)


class OrderSchema(BaseSchema):
    order_id = Column(type=int)
    user_id = Column(type=int)
    total = Column(type=float)


# Schema preserved through filtering
def get_active_users(df: Annotated[pd.DataFrame, UserSchema]) -> Annotated[pd.DataFrame, UserSchema]:
    return df[df["user_id"] > 100]  # ✓ Validated by checker


# Schema preserved through merges
users: Annotated[pd.DataFrame, UserSchema] = pd.read_csv("users.csv")
orders: Annotated[pd.DataFrame, OrderSchema] = pd.read_csv("orders.csv")
merged = users.merge(orders, on=UserSchema.user_id.s)
```

**Polars:**
```python
from typing import Annotated
import polars as pl


# Schema columns work in filter expressions
def filter_users(df: Annotated[pl.DataFrame, UserSchema]) -> pl.DataFrame:
    return df.filter(pl.col("user_id") > 100)


# Schema columns work in join expressions
def join_data(
    users: Annotated[pl.DataFrame, UserSchema],
    orders: Annotated[pl.DataFrame, OrderSchema],
) -> pl.DataFrame:
    return users.join(
        orders,
        left_on=UserSchema.user_id.s,
        right_on=OrderSchema.user_id.s,
    )


# Schema columns work in select expressions
def select_columns(df: Annotated[pl.DataFrame, UserSchema]) -> pl.DataFrame:
    return df.select([UserSchema.user_id.s, UserSchema.email.s])
```

### Dynamic Column Matching

Perfect for time-series data where column counts change. Regex ColumnSets document which columns belong
to a group and are validated by the static checker. The `.s` property gives you the list of column names
for explicit (non-regex) ColumnSets; for non-regex groups you can also use `.cols()` for polars expressions.

```python
from typing import Annotated
import pandas as pd
from typedframes import BaseSchema, Column, ColumnSet, ColumnGroup


class SensorReadings(BaseSchema):
    timestamp = Column(type=str)
    # Explicit sensor columns — refactor-safe list access via .s
    sensors = ColumnSet(type=float, members=["sensor_1", "sensor_2", "sensor_3"])


df: Annotated[pd.DataFrame, SensorReadings] = pd.read_csv("readings.csv")
df[SensorReadings.sensors.s].mean()  # ✓ Expands to df[["sensor_1", "sensor_2", "sensor_3"]].mean()
```

For logical grouping across multiple ColumnSets:

```python
class TimeSeriesData(BaseSchema):
    timestamp = Column(type=str)
    temperature = ColumnSet(type=float, members=["temp_1", "temp_2", "temp_3"])
    pressure = ColumnSet(type=float, members=["pressure_1", "pressure_2"])

    # Group for convenient access to all sensor columns
    sensors = ColumnGroup(members=[temperature, pressure])


df: Annotated[pd.DataFrame, TimeSeriesData] = pd.read_csv("sensors.csv")
avg_temp = df[TimeSeriesData.temperature.s].mean()
all_readings = df[TimeSeriesData.sensors.s].describe()
```

### Schema Composition

Compose upward — build bigger schemas from smaller ones via inheritance. Type checkers see all columns natively.

```python
from typing import Annotated
import pandas as pd
from typedframes import BaseSchema, Column


# Start with the smallest useful schema
class UserPublic(BaseSchema):
    user_id = Column(type=int)
    email = Column(type=str)
    name = Column(type=str)


# Extend it — never strip down
class UserFull(UserPublic):
    password_hash = Column(type=str)


class Orders(BaseSchema):
    order_id = Column(type=int)
    user_id = Column(type=int)
    total = Column(type=float)


# Combine via multiple inheritance
class UserOrders(UserPublic, Orders):
    """Type checkers see all columns from both parents."""

    ...


# Or use the + operator
UserOrdersDynamic = UserPublic + Orders

users: Annotated[pd.DataFrame, UserPublic] = pd.read_csv("users.csv")
orders: Annotated[pd.DataFrame, Orders] = pd.read_csv("orders.csv")
merged: Annotated[pd.DataFrame, UserOrders] = users.merge(orders, on=UserPublic.user_id.s)
```

Overlapping columns with the same type are allowed (common after merges). Conflicting types raise `SchemaConflictError`.

See [`examples/features/schema_algebra_example.py`](examples/features/schema_algebra_example.py) for a complete walkthrough.

---

## Comparison

### Feature Matrix (Static Analysis Focus)

Comprehensive comparison of pandas/DataFrame typing and validation tools. **typedframes focuses on static analysis**
—catching errors at lint-time before your code runs.

| Feature                         | typedframes            | Pandera     | Great Expectations | strictly_typed_pandas | pandas-stubs | dataenforce | pandas-type-checks | StaticFrame      | narwhals | dataframely      | patito           | pyrefly            |
|---------------------------------|------------------------|-------------|--------------------|-----------------------|--------------|-------------|--------------------|------------------|----------|------------------|------------------|--------------------|
| **Version tested**              | 0.17.0                 | 0.36.0      | 1.25.0             | 0.3.7                 | 3.1.2.261202 | 0.1.2       | 1.1.3              | 5.2.1            | 2.31.0   | 3.1.4            | 0.8.6            | 1.5.3              |
| **Analysis Type**               |
| When errors are caught          | **Static (lint-time)** | Runtime     | Runtime            | Runtime               | Static       | Runtime     | Runtime            | Runtime          | Runtime  | Runtime          | Runtime          | Static             |
| **Static Analysis (our focus)** |
| Mypy plugin                     | ✅ Yes                  | ⚠️ Limited  | ❌ No               | ❌ No                  | ✅ Yes        | ❌ No        | ❌ No               | ⚠️ Basic         | ❌ No     | ❌ No             | ❌ No             | ❌ No               |
| Standalone checker              | ✅ Rust (ms-scale)      | ❌ No        | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ✅ Type checker     |
| Column name checking            | ✅ Yes                  | ⚠️ Limited  | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ⚠️ Polars/Narwhals |
| Column type checking            | ✅ Yes¹                 | ⚠️ Limited  | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ⚠️ Polars/Narwhals |
| Typo suggestions                | ✅ Yes                  | ❌ No        | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ❌ No               |
| Coverage gate (`--coverage-fail-under`)  | ✅ Yes                  | ❌ No        | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ❌ No               |
| **Runtime Validation**          |
| Data validation                 | ❌ No                   | ✅ Excellent | ✅ Excellent        | ✅ typeguard           | ❌ No         | ✅ Yes       | ✅ Yes              | ✅ Yes            | ❌ No     | ✅ Yes            | ✅ Yes            | ❌ No               |
| Value constraints               | ❌ No                   | ✅ Yes       | ✅ Excellent        | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ✅ Yes            | ❌ No     | ✅ Yes            | ✅ Yes            | ❌ No               |
| **Schema Features**             |
| Column grouping                 | ✅ ColumnGroup          | ❌ No        | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ❌ No               |
| Regex column matching           | ✅ Yes                  | ❌ No        | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ❌ No     | ❌ No             | ❌ No             | ❌ No               |
| **Backend Support**             |
| Pandas                          | ✅ Yes                  | ✅ Yes       | ✅ Yes              | ✅ Yes                 | ✅ Yes        | ✅ Yes       | ✅ Yes              | ❌ Own            | ✅ Yes    | ❌ No             | ⚠️ Limited        | ⚠️ Inference only  |
| Polars                          | ✅ Yes                  | ✅ Yes       | ❌ No               | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ Own            | ✅ Yes    | ✅ Yes (only)     | ✅ Yes            | ✅ Yes              |
| DuckDB, cuDF, etc.              | ❌ No                   | ❌ No        | ✅ Spark, SQL       | ❌ No                  | ❌ No         | ❌ No        | ❌ No               | ❌ No             | ✅ Yes    | ❌ No             | ❌ No             | ⚠️ Via Narwhals    |
| **Project Status (Oct 2026)**   |
| Active development              | ✅ Yes                  | ✅ Yes       | ✅ Yes              | ⚠️ Low                | ✅ Yes        | ❌ Inactive  | ⚠️ Low             | ✅ Yes            | ✅ Yes    | ✅ Yes            | ✅ Yes            | ✅ Yes              |

**Legend:** ✅ Full support | ⚠️ Limited/Partial | ❌ Not supported

¹ Where both sides are known: a schema's declared dtypes against a frame built from literals, a
`schema=`/`schema_overrides=`/`dtype=` load or a `cast`/`astype`. A column computed any other way, or a frame
anything may have written to, has no known dtype and is never flagged.

### Tool Descriptions

- **[Pandera](https://pandera.readthedocs.io/)** (v0.34.1): Excellent runtime validation. Static analysis support exists
  but has limitations—column access via `df["column"]` is not validated, and schema mismatches between functions may not
  be caught.

- **[strictly_typed_pandas](https://strictly-typed-pandas.readthedocs.io/)** (v0.3.7): Provides `DataSet[Schema]` type
  hints for runtime validation via typeguard. Despite documentation implying mypy support, there is no mypy plugin —
  column access errors are not caught statically. No standalone checker. No polars support. Pinned to
  `pandas<=2.2.3` and `pandas-stubs<=2.2.3.250308`, so it can't be used with pandas 3.

- **[pandas-stubs](https://github.com/pandas-dev/pandas-stubs)** (v3.0.5.260914): Official pandas type stubs. Provides
  API-level types but no column-level checking.

- **[dataenforce](https://github.com/CedricFR/dataenforce)** (v0.1.2, the only release ever published): Runtime
  validation via decorator. Appears inactive/abandoned. Broken on every currently-supported Python version
  (3.11 through 3.15) due to removal of internal typing APIs (`typing._TypingEmpty`) it depends on — confirmed
  working only as far back as Python 3.9.

- **[pandas-type-checks](https://pypi.org/project/pandas-type-checks/)** (v1.1.3): Runtime validation decorator. No
  static analysis.

- **[StaticFrame](https://github.com/static-frame/static-frame)** (v5.1.1): Alternative immutable DataFrame library.
  Not compatible with pandas/polars — requires a full rewrite to StaticFrame's own API. Column access is still
  string-based; mypy does not catch column name typos. Type safety comes from immutability guarantees, not schema checking.

- **[narwhals](https://narwhals-dev.github.io/narwhals/)** (v2.26.0): Compatibility layer that provides a unified API
  across pandas, polars, DuckDB, cuDF, and more. Solves a different problem—write-once-run-anywhere portability, not
  type safety. See [Why Abstraction Layers Don't Solve Type Safety](#why-abstraction-layers-dont-solve-type-safety)
  below.

- **[Great Expectations](https://greatexpectations.io/)** (v1.23.2): Comprehensive data quality framework. Defines
  "expectations" (assertions) about data values, distributions, and schema properties. Excellent for runtime
  validation, data documentation, and data quality monitoring. No static analysis or column-level type checking in
  code. Supports pandas, Spark, and SQL backends.

- **[dataframely](https://github.com/Quantco/dataframely)** (v3.1.2): Polars-only runtime validation library from Quantco.
  Schemas are defined as classes inheriting `dy.Schema` with typed descriptor fields (`dy.String()`, `dy.Float64()`)
  and `@dy.rule()` decorators for cross-column and group-level constraints. Returns `dy.DataFrame[Schema]` generic
  types that give call-site narrowing to type checkers, but does not validate column subscript access inside function
  bodies, and (as of 3.0) that narrowing doesn't even survive a `.filter()` call — it returns a plain `pl.DataFrame`.
  3.0 also removed the `dy.Series` type entirely; column access now returns a plain `pl.Series`. No lint-time or
  static analysis capability. Supports nullability, string constraints, numeric bounds, cross-column rules, soft
  validation, test data generation, and SQLAlchemy/PyArrow export.

- **[patito](https://github.com/JakobGM/patito)** (v0.8.6): Runtime validation library using a Pydantic-style `patito.Model`
  class. Polars is the primary backend; pandas is supported but works by converting to Polars via PyArrow (an
  undeclared dependency). No static analysis or standalone checker.

### Type Checkers

These are general Python type checkers, used alongside typedframes. mypy, ty and pyright don't validate DataFrame
column names; pyrefly checks Polars and Narwhals columns, as described below:

- **[mypy](https://mypy-lang.org/)** (v2.4.1): The original Python type checker. typedframes provides a mypy plugin for
  column checking. See [performance benchmarks](#static-analysis-performance).

- **[ty](https://github.com/astral-sh/ty)** (v1.4.0, Astral): New Rust-based type checker, faster than mypy on
  large codebases. Does not support mypy plugins—use typedframes standalone checker.

- **[pyrefly](https://pyrefly.org/)** (v1.5.3, Meta): Rust-based type checker from Meta, replacement for Pyre. Has
  [experimental DataFrame checking](https://pyrefly.org/en/docs/dataframes/) for Polars and Narwhals: column names and
  dtypes, through common operations, against its own `Annotated` schema classes. It infers pandas columns but never
  reports an unknown pandas column. Its DataFrame errors need `preset = "default"` or stricter (with no
  `pyrefly.toml` it uses `basic`). It does not read `BaseSchema` classes, so typedframes is what checks pandas code and
  `BaseSchema`-annotated frames.

- **[pyright](https://github.com/microsoft/pyright)** (v1.1.414, Microsoft): Type checker powering Pylance/VSCode. No
  mypy plugin support—use typedframes standalone checker.

### Not Directly Comparable

These tools serve different purposes:

- **[pandas_lint](https://github.com/Jean-EstevezT/pandas_lint)**: Lints pandas code patterns (performance, best
  practices). Does not check column names/types.
- **[pandas-vet](https://github.com/deppen8/pandas-vet)**: Flake8 plugin for pandas best practices. Does not check
  column names/types.

### When to Use What

| Use Case                                             | Recommended Tool                    |
|------------------------------------------------------|-------------------------------------|
| Static column checking (existing pandas/polars)      | **typedframes**                     |
| Runtime data validation                              | Pandera                             |
| Both static + runtime                                | typedframes + `to_pandera_schema()` |
| Cross-library portability (write once, run anywhere) | narwhals                            |
| Polars or Narwhals code that wants dtype-level checks inside a type checker | pyrefly (`preset = "default"`), with typedframes for pandas, SQL loads and the coverage gate |
| Data quality monitoring / pipeline validation        | Great Expectations                  |
| Immutable DataFrames from scratch                    | StaticFrame                         |
| Pandas API type hints only                           | pandas-stubs                        |

---

## Pandera Integration

Pandera schemas you already have are read as they are: a `DataFrameModel` in an annotation or in `Model.validate(df)`,
and a module-level `pa.DataFrameSchema({...})` with literal column keys in `SCHEMA.validate(df)`, give the frame their
columns. A model or schema without `strict=True` (or `"filter"`) accepts columns it does not declare, as in pandera, and
regex columns match by pattern. Validating a frame whose columns are known keeps them (only the declared ones with
`strict="filter"`), and with `strict=True` an undeclared one is `extra-column` (see
[Pandera integration](docs/usage.md#pandera-integration)).

Convert typedframes schemas to [Pandera](https://pandera.readthedocs.io/) schemas for runtime validation. Define your
schema once, get both static and runtime checking.

```shell
pip install typedframes[pandera]
```

```python
from typedframes import BaseSchema, Column
from typedframes.pandera import to_pandera_schema
import pandas as pd


class UserData(BaseSchema):
    user_id = Column(type=int)
    email = Column(type=str)
    age = Column(type=int, nullable=True)


# Convert to pandera schema
pandera_schema = to_pandera_schema(UserData)

# Validate data at runtime
df = pd.read_csv("users.csv")
validated_df = pandera_schema.validate(df)  # Raises SchemaError on failure
```

The conversion maps:

- `Column` type/nullable/alias to `pa.Column` dtype/nullable/name
- `ColumnSet` with explicit members to individual `pa.Column` entries
- `ColumnSet` with regex to `pa.Column(regex=True)`
- `allow_extra_columns` to pandera's `strict` mode

---

## Examples

Runnable versions of everything shown in [Quick Start](#quick-start) and
[Advanced Usage](#advanced-usage) live under [`examples/features/`](examples/features/):

- [`annotated_pandas_example.py`](examples/features/annotated_pandas_example.py) —
  `Annotated[pd.DataFrame, Schema]` with string and `.s` descriptor column access
- [`annotated_polars_example.py`](examples/features/annotated_polars_example.py) —
  the same, with `pl.col()` and `.col` descriptor expressions
- [`typedframes_example.py`](examples/features/typedframes_example.py) — pandas and
  polars side by side against one shared schema
- [`schema_algebra_example.py`](examples/features/schema_algebra_example.py) —
  composing schemas via inheritance and the `+` operator
- [`inference_example.py`](examples/features/inference_example.py) — all four
  column-inference modes with annotated ✓/✗ comments, no `BaseSchema` at all
- [`multi_file_inference/`](examples/features/multi_file_inference/) and
  [`multi_file_with_schema/`](examples/features/multi_file_with_schema/) — the same
  cross-file pipeline checked with and without schemas, see
  [`examples/features/README.md`](examples/features/README.md) for what each one catches
- [`ipynb_example.ipynb`](examples/features/ipynb_example.ipynb) — the same checks in a
  Jupyter notebook, with `cell N:line:col` locations (see [Jupyter
  Notebooks](#jupyter-notebooks))

---

## Philosophy

### Type Safety Over Validation

We believe static analysis catches bugs earlier and cheaper than runtime validation.

**typedframes focuses on:**
- ✅ Catching errors at lint-time
- ✅ Zero runtime overhead
- ✅ Developer experience

**We explicitly don't focus on:**
- ❌ Runtime data validation (use Pandera)
- ❌ Statistical checks (use Pandera)
- ❌ Data quality monitoring (use Great Expectations)

**Important:** An `Annotated[pd.DataFrame, Schema]` type annotation is a *trust assertion*, not a validation step.
It tells the type checker "this DataFrame conforms to this schema" without verifying the actual data. The linter catches
mistakes in your code (wrong column names, schema mismatches between functions), but it cannot verify that a CSV file
contains the expected columns. For runtime validation of external data, use
[`to_pandera_schema()`](#pandera-integration) to convert your typedframes schemas to Pandera schemas.

### Native Backend Types

We use native `Annotated[pd.DataFrame, Schema]` and `Annotated[pl.DataFrame, Schema]` types because pandas and
polars have fundamentally different APIs. By annotating native objects rather than wrapping them in custom classes,
typedframes lets you use each library's full, native API while still getting schema-level type safety.

**Trade-offs we avoid:**
- ❌ Custom wrapper classes (you lose IDE completion for native methods)
- ❌ "Universal DataFrame" abstractions (you lose library-specific features)
- ❌ Lowest-common-denominator APIs

### Why Abstraction Layers Don't Solve Type Safety

Tools like [narwhals](https://narwhals-dev.github.io/narwhals/) solve a different problem: writing portable code that runs on pandas, polars, DuckDB, cuDF, and other backends. This is useful for library authors who want to support multiple backends without maintaining separate codebases.

However, abstraction layers don't provide column-level type safety:

```python
import narwhals as nw


def process(df: nw.DataFrame) -> nw.DataFrame:
    # No static checking - "revenue" typo won't be caught until runtime
    return df.filter(nw.col("revnue") > 100)  # Typo: "revnue" vs "revenue"
```

**The fundamental issue:** Abstraction layers abstract over *which library* you're using, not *what columns* your data has. They can't know at lint-time whether "revenue" is a valid column in your DataFrame.

typedframes solves the orthogonal problem of schema safety:

```python
from typing import Annotated
import polars as pl
from typedframes import BaseSchema, Column


class SalesData(BaseSchema):
    revenue = Column(type=float)


def process(df: Annotated[pl.DataFrame, SalesData]) -> pl.DataFrame:
    return df.filter(pl.col("revnue") > 100)  # ✗ Error at lint-time: 'revnue' not in SalesData
```

**Use narwhals when:** You're writing a library that needs to work with multiple DataFrame backends.

**Use typedframes when:** You want to catch column name/type errors before your code runs.

### Why No Built-in Validation?

Ideally, validation happens at the point of data ingestion rather than in Python application code. If you're validating
DataFrames in Python, consider whether your data pipeline could enforce constraints earlier. Use Pandera for cases where
runtime validation is genuinely necessary.

---

## License

MIT License - see [LICENSE](LICENSE)

---

## FAQ

**Q: Do I need to choose between pandas and polars?**
A: No. Define your schema once, use it with both. Just use `Annotated[pd.DataFrame, Schema]` or `Annotated[pl.DataFrame, Schema]` in your function signatures.

**Q: Does this replace Pandera?**
A: No, it complements it. Use typedframes for static analysis, and `to_pandera_schema()` to convert your schemas to
Pandera for runtime validation. See [Pandera Integration](#pandera-integration).

**Q: Is the standalone checker required?**
A: No. You can use just the mypy plugin, just the standalone checker, or both. They catch the same errors.

**Q: What works without any plugin?**
A: Any type checker (mypy, pyright, ty, pyrefly) understands `Annotated[pd.DataFrame, Schema]` as a plain
`pd.DataFrame` — no plugin or stubs needed for basic type checking. Column *name* validation on these frames (catching
typos like `df["revnue"]` in string-based access) still requires the standalone checker or mypy plugin. pyrefly also
reads its own `Annotated` schema classes (plain classes such as `station: pl.String`) on Polars frames, but sees a
`BaseSchema` annotation as a plain DataFrame like every other type checker.

**Q: What about pyright/pylance users?**
A: The mypy plugin doesn't work with pyright. Use the standalone checker (`typedframes check`) for column name
validation. Schema descriptor access (`df[Schema.column]`) works natively in pyright without any plugin.

**Q: Do I need to write `BaseSchema` classes to get value?**
A: No. The standalone checker works entirely from inference: `usecols=`/`columns=` arguments on read
calls give it enough information to validate column access and propagate that knowledge through method chains
(`rename`, `drop`, `assign`, `select`, …). `BaseSchema` is a progressive enhancement that unlocks cross-file
awareness (schemas travel with function return types across module boundaries) and IDE autocomplete via
descriptors — but the checker catches real column errors from day one without it. See
[`examples/features/multi_file_inference/`](examples/features/multi_file_inference/) for a complete demo with no schema classes.

**Q: Does this work with existing pandas/polars code?**
A: Yes. You can gradually adopt typedframes by adding schemas to new code. Existing code continues to work.
Start by adding `usecols=` to your read calls to get immediate column validation, then add `BaseSchema`
classes incrementally where cross-file tracking or autocomplete is most valuable.

**Q: What if my column name conflicts with a pandas/polars method?**
A: No problem. Since column access uses bracket syntax with schema descriptors (`df[Schema.mean]`), there is no conflict
with DataFrame methods (`df.mean()`). Both work independently.

---

## Credits

Built by developers who believe DataFrame bugs should be caught at lint-time, not in production.

Inspired by the needs of ML/data science teams working with complex data pipelines.

---

**Questions? Issues? Ideas?** [Open an issue](https://github.com/w-martin/typedframes/issues)

**Ready to catch DataFrame bugs before runtime?** `pip install typedframes`
