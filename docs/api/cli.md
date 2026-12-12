# CLI

The `typedframes` command-line interface runs the Rust-based static checker on Python
source files and Jupyter notebooks.

## Basic usage

```shell
# Check a single file
typedframes check pipeline.py

# Check a single Jupyter notebook
typedframes check analysis.ipynb

# Check an entire directory (builds a cross-file project index)
typedframes check src/
```

A directory is walked for both `.py` and `.ipynb` files — notebooks need no flag and no
conversion step. Notebook diagnostics are located as `cell N:line:col` instead of
`line:col`; see [Jupyter notebooks](#jupyter-notebooks) below.

Every other flag is documented below, grouped by what it controls, each with a runnable
example. `typedframes check <path>` alone runs with every default: cross-file index on,
warnings on, text output, no coverage gate.

## Flags reference

### Where to check

- **`path`** (positional, required) — file or directory to check.

  A **directory** is treated as the project root: every `.py` file under it is indexed,
  so a schema defined anywhere in the project resolves anywhere else in it.

  A **single file** is checked against a narrower index built from that file's own
  references: the file, the project-local modules its `import` statements reach
  (followed transitively, up to three hops), and any installed package that closure
  calls in a DataFrame-shaped way. The project root is found by walking up from the file
  to the nearest `pyproject.toml`; with no `pyproject.toml` anywhere above it, imports
  resolve from the directory Python would import the file from (its own, or the one
  above its package's `__init__.py` files), as they do in a directory check. Unrelated project
  files are never opened, which is what keeps a single-file check proportional to the
  file rather than to the project.

- **`--no-index`** — build no index at all; check each file in complete isolation,
  following no imports of any kind. The fastest mode, and the blindest: a schema defined
  in `schemas.py` and used in `pipeline.py` is not followed even when `pipeline.py`
  imports it directly.

  ```shell
  typedframes check src/pipeline.py --no-index
  ```

### What to report

- **`--no-warnings`** — suppress `untracked-dataframe` and `dropped-unknown-column`
  diagnostics. They still count toward DataFrame schema coverage either way — this only
  silences the printed warning, not the underlying "columns unknown" fact.

  ```shell
  typedframes check src/ --no-warnings
  ```

- **`--lenient-ingest`** — downgrade `untracked-dataframe` from a warning to an info-level
  note, for EDA-style code that loads data before knowing its shape on purpose.

  ```shell
  typedframes check src/ --lenient-ingest
  ```

- **`--no-info`** — silence the informational one-line summary (files checked, elapsed
  time, DataFrame schema coverage ratio). A failed `--coverage-fail-under` gate is still
  reported regardless — this flag only silences the *informational* line, never a result.

  ```shell
  typedframes check src/ --no-info
  ```

- **`--strict`** — exit `1` if any errors were found. Without it, `check` still reports
  errors but exits `0` unless something else (a failed coverage gate) demands non-zero.
  Warnings alone never trigger `--strict`; it only judges errors.

  ```shell
  typedframes check src/ --strict
  ```

### How to shape the output

These two flags are independent axes, not two ways to ask for the same thing:
**`--output-format` picks the shape everything prints in; `--coverage-detail` picks how
much coverage detail is in it.** Neither implies a value for the other.

- **`--output-format {text,json,github}`** (default `text`) — the shape of every printed
  result: diagnostics, the coverage summary line, coverage detail, gate failures.

  ```shell
  typedframes check src/ --output-format text    # default — ty/ruff-style, auto-colored on a TTY
  typedframes check src/ --output-format json    # one JSON document to stdout
  typedframes check src/ --output-format github  # GitHub Actions workflow annotations
  ```

- **`--coverage-detail {summary,term-missing}`** (default `summary`) — how much DataFrame
  schema coverage detail to print, independent of `--output-format`. `summary` is the
  existing one-line ratio (the default — an unconfigured project sees exactly what it
  always saw). `term-missing` adds a breakdown of exactly which DataFrames lack column
  info. There is deliberately no `json` value here: JSON-ness is `--output-format`'s job
  alone. Ask for `term-missing` detail under whichever format you're already using, and
  it renders in that shape — a text table under `text`, or the same data nested under a
  `coverage` key under `json`:

  ```shell
  # As a text table
  typedframes check src/ --coverage-detail term-missing

  # The exact same detail, as structured JSON nested under a "coverage" key
  typedframes check src/ --output-format json --coverage-detail term-missing
  ```

  See [DataFrame schema coverage thresholds](../usage.md#reporting-seeing-whats-missing)
  for the full text-table and JSON payload shapes side by side.

### Enforcing coverage

- **`--coverage-fail-under=N`** — exit `1` if fewer than `N`% of DataFrames had
  recognized column info. A total override: applies one threshold to every file and
  ignores `[tool.typedframes.coverage]` entirely, per-path overrides included — handy for
  a one-off CI run without touching project config.

  ```shell
  typedframes check src/ --coverage-fail-under=90
  ```

  For a threshold that persists across runs, or that needs a lower bar for legacy code,
  configure `[tool.typedframes.coverage]` in `pyproject.toml` instead — see
  [DataFrame schema coverage thresholds](../usage.md#dataframe-schema-coverage-thresholds)
  for per-path overrides, which this flag doesn't support.

## Supported file formats

The checker reads column information from load calls for all common formats:

```python
# pandas
pd.read_csv("data.csv", usecols=["a", "b"])
pd.read_parquet("data.parquet", columns=["a", "b"])
pd.read_json("data.json", dtype={"a": int, "b": str})
pd.read_excel("data.xlsx", usecols=["a", "b"])

# polars
pl.read_csv("data.csv", columns=["a", "b"])
pl.read_parquet("data.parquet", columns=["a", "b"])
pl.read_json("data.json", schema={"a": int, "b": str})
```

Any `usecols=` (pandas) or `columns=` / `schema=` (polars) argument teaches the checker
which columns are available, regardless of file format.

## SQL and warehouse column inference

For database/warehouse loads, the checker infers columns from the query's `SELECT`
list instead of a kwarg:

```python
pd.read_sql("SELECT a, b FROM t", conn)
pd.read_sql_query("SELECT a, b FROM t", conn)
pl.read_database("SELECT a, b FROM t", connection)
pl.read_database_uri("SELECT a, b FROM t", uri)
pd.read_gbq("SELECT a, b FROM t", project_id=...)
```

This also traces the query text back through:

- a **single-assignment variable** (`QUERY = "SELECT a, b FROM t"`, used later) — a
  variable assigned more than once anywhere in the file is not resolved, since the
  checker can't know which assignment was in effect at the call site;
- a **`.sql` file** (`Path("query.sql").read_text()`, `open("query.sql").read()`,
  project-root-relative only);
- a **query accessor**: `query.inference`, where `query` is imported from a module whose
  folder holds `inference.sql` (an object that loads each `.sql` file of its folder as an
  attribute), `query.inference.sql`, or a string literal naming a project `.sql` file. Besides a load call like
  `pd.read_sql(query.inference, conn)`, this also works for a call the checker already knows
  returns a frame (a function, a method of `self`, or a method of a parameter's or
  `self.<attr>`'s class, a `Protocol` included, annotated `-> pd.DataFrame`), with the
  reference passed directly or wrapped in one more call (`repo.get(QueryDTO(query.inference))`).
  A method of a class outside the project, such as an installed package's repository, is taken to
  return a frame too when the function uses the result as one: it calls a method only frames have
  (`df.merge(...)`), selects a list of columns, or returns it as `-> pd.DataFrame`. When the result is
  only read by key, it may be a row or a response, so a near miss of a selected column is the
  warning `likely-column-typo` and other keys are accepted. Such a loader may change the case of the
  names, so the query's columns are matched in any case. Handing the result to a parameter,
  constructor field or attribute annotated as a frame shows it is one too.
  Template placeholders in the file (`{{ x }}`, `{% ... %}`, `${x}`, `{x}`, `%(x)s`) are
  neutralised before parsing; a `SELECT` list that itself depends on one is left unresolved;
- **the code that reads the file**, in any module of the project: a constant
  (`MEMBERS_SQL = (Path(__file__).parent / "sql" / "members.sql").read_text()`, or
  `importlib.resources.files("pkg").joinpath(...)`), a loader function given the name
  (`load_sql("members")`, `@cache` or `@lru_cache` or not; another decorator may change what it
  returns, so it is not followed), a folder scan into attributes or a dict
  (`setattr(self, p.stem, p.read_text())` over `glob("*.sql")`, `{p.stem: p.read_text() for p in ...}`,
  a class's or module's `__getattr__`), a query object whose property or method reads its file
  (`Query("members").sql`), an `Enum` whose members name the files (`Query.MEMBERS.text()`), and a
  jinja `Environment(loader=FileSystemLoader(...))` template (`env.get_template("members.sql").render(...)`).
  The value is followed through imports and re-exports, names bound once, functions that return
  it, and fields of objects and classes, to the file it is read from. A name bound differently on
  two branches or in a loop is not followed, nor is one the project also changes somewhere else:
  a module's name set through the module (also by way of `sys.modules` or `globals()`), declared
  `global`, imported by another module and bound again there, or bound again by a comprehension
  or lambda; a table whose items are set or removed, also through a local bound to it; an
  attribute set on the object from outside its class, outside `__init__` or in a subclass's
  `__init__`; and an enum whose members' `_value_` is set. A name bound in a `try` and its
  `except`, a loop or a `match` is followed only when every way through binds it alike, and a
  loader only when every `return` agrees. A name bound again any other way is not followed:
  unpacked into (`[MEMBERS_SQL] = ..`), bound by `:=`, a `for` target, an `except .. as` or a
  `case` capture, a `def`, `class` or `import .. as` of the same name, a star import after it,
  or a `global` or `nonlocal` declaration in a nested function; the same holds for a loader's
  parameter. A module whose paths or templates are set from another module
  (`queries.SQL = ..`, `q.env.loader = ..`) or replaced in the module (`env.loader = ..`), an
  import a later star import may replace, and a load patched with `mock.patch`,
  `patch.object` or `monkeypatch.setattr` are not followed either. Text changed after it is read (`.replace(..)`), a loader
  with a decorator other than `functools.cache` or `lru_cache`, a `.sql` file the module writes,
  and a load whose function the project replaces (`pd.read_sql = ...`) are not followed either. A
  template is left unresolved when what it renders may decide the columns: a `{% ... %}` tag or a
  placeholder joined to a name (`{{ prefix }}_tier`) in a `SELECT` list, a placeholder or tag in a
  SQL comment, a tag other than `if`, `for` and `set` (`extends`, `include`, `import`, `macro`),
  or an `Environment` given options besides its `loader`;
- SQLAlchemy's `text(...)` wrapper, `select(Model.col1, Model.col2, ...)` (Core, against
  a declarative model's columns), and connector-specific shapes like
  `client.query(sql).to_dataframe()` (BigQuery), `spark.sql(sql).toPandas()`
  (PySpark/Databricks), `duckdb.sql(sql).df()`, and the `cursor.execute(sql)` /
  `cursor.fetch_pandas_all()` pattern (Snowflake, Redshift).

An f-string or `.format()`-built query is deliberately **not** resolved — that's the SQL
injection anti-pattern parameterized queries exist to avoid — and falls through to
`untracked-dataframe` like any other unresolvable load, without a separate injection
warning (the checker has no taint analysis to distinguish a safe interpolation from a
real vulnerability).

When the query given to a load cannot be followed to its text, `untracked-dataframe` says where
it stopped: the name, attribute or call it could not get past, with its file and line
(`` `query` is a parameter, or is bound by a loop, `with`, `:=` or unpacking (app/load.py:12) ``). A load
through a repository the checker cannot read, handed `sql=` it cannot follow, is counted and
warned about the same way when its result is used as a frame; when the repository is annotated
`-> pd.DataFrame`, the first column read off the frame is `unverifiable-column`, naming the same
place. `--coverage-detail=explain` lists these under `why columns are unknown:`.

Set `sql_dialect` in `pyproject.toml` to fold identifier case the way a specific engine
does (e.g. Snowflake upper-cases unquoted identifiers, Postgres/Redshift lower-case
them) — see [Project-level configuration](#project-level-configuration). Full examples
for eleven connectors, including Feast and SQLAlchemy, live in the repo's
`examples/sql_connectors/` directory (`snowflake/`, `bigquery/`, `athena/`, `redshift/`,
`databricks/`, `pyspark/`, `duckdb/`, `connectorx/`, `sqlalchemy/`, `feast/`,
`azure_synapse/`).

A wrapper function that queries one of these connectors and then case-folds the
result (e.g. an internal package that queries Snowflake and lower-cases its
genuinely-upper-cased columns before returning) is also traced, cross-file, via
`.rename(columns=str.lower)` / `df.columns = df.columns.str.lower()` (and the
`.upper()` equivalents) — see [usage.md's "Supported column-set
transforms"](../usage.md#supported-column-set-transforms) for exactly what's
recognized and why arbitrary custom transform functions aren't.

## Output format

```
src/pipeline.py:42:8: error[unknown-column] Column 'revenue' not in OrderSchema
src/pipeline.py:57:8: error[reserved-name] Column 'user_id' renamed to 'customer_id', use 'customer_id'
src/pipeline.py:10:1: warning[untracked-dataframe] columns unknown at lint time; specify usecols= or annotate
src/pipeline.py:12:5: error[missing-column] 'customers' passed to contact_label (transforms.py:2) is missing
  column(s) {email} — available: {customer_id, name, region}, required: {email, name}
```

The format matches ty and ruff: `file:line:col: severity[code] message`. Most editors,
CI systems, and LSP clients parse this automatically. Colors are applied when the output
is a terminal (TTY); piping or redirecting strips them.

## Jupyter notebooks

`.ipynb` files are checked directly, with no flag and no conversion step, and a directory
walk picks them up alongside `.py` files. Notebooks are parsed with
[`ruff_notebook`](https://github.com/astral-sh/ruff/tree/main/crates/ruff_notebook), so
IPython magics and shell escapes (`%matplotlib inline`, `%%time`, `!pip install ...`)
parse natively.

Every diagnostic — and any `(defined at ...)` reference to a schema defined in the same
notebook — is located as `cell N:line:col`, where `line`/`col` are relative to that cell:

```
analysis.ipynb:cell 10:1:1: error[unknown-column] Column 'revenue' does not exist in Orders
  {amount, customer_id, order_id} (defined at analysis.ipynb cell 2:8)
```

`cell N` counts every cell in the notebook, markdown and raw cells included, so it is a
cell's position in the file rather than "the Nth code cell". It is also not Jupyter's `In [n]`, which
is an execution count, nor the code-cell ordinal: a notebook that opens with a markdown cell and
an imports cell has its first data cell at `cell 3`. Under `--output-format
github`, `line`/`col` stay cell-relative and the cell number moves into the annotation
title, since GitHub annotations address raw file lines and an `.ipynb` is JSON.

A notebook that isn't valid notebook JSON, whose kernel isn't Python, or whose code
doesn't parse is skipped with a message on stderr; the run continues, and a skip alone
never fails it, `--strict` included. `.ipynb_checkpoints` is pruned by default (see
[Excluding directories](#excluding-directories)).

## Error codes

| Code | Meaning | Default |
|------|---------|---------|
| `unknown-column` | Column not found in schema or inferred set | Always shown |
| `reserved-name` | Column was renamed — use the new name | Always shown |
| `untracked-dataframe` | Bare DataFrame load — no column info for checker | Always shown (use `--lenient-ingest` to downgrade to info) |
| `dropped-unknown-column` | Dropped column doesn't exist in schema | Always shown |
| `missing-column` | Argument's columns don't satisfy the called function's parameter contract | Always shown |
| `assumed-constant` | `self.NAME` was read as a constant on the assumption that no subclass in another file overrides it; declare `NAME: Final = ...` to make that certain | Info; hidden by `--no-info` |

## Project-level configuration

Add to `pyproject.toml` to disable all warnings project-wide:

```toml
[tool.typedframes]
enabled  = true
warnings = false
```

Set `sql_dialect` to fold unquoted SQL identifier case the way a specific engine does
when inferring columns from a `SELECT` list (see [SQL and warehouse column
inference](#sql-and-warehouse-column-inference)). Unset or unrecognized values default
to no folding (columns keep the exact case written in the query).

```toml
[tool.typedframes]
sql_dialect = "snowflake"  # one of: bigquery, snowflake, redshift, databricks,
                           # duckdb, postgres, mysql, hive, spark, mssql
                           # (mssql aliases: sqlserver, synapse, fabric)
```

SQL parsing also accepts T-SQL's `[bracket-quoted]` identifiers (SQL Server, Azure SQL,
Synapse, Fabric Warehouse) alongside standard `"double-quoted"` ones, regardless of
`sql_dialect`.

### Tracing installed (non-project) packages

Only files under the project itself are indexed by default — nothing inside `.venv` or
any other installed-dependency location — *except* an installed package that gets
traced in on demand, by one of two independent routes:

1. **Behavioral discovery** (works for any package, typed or not): your own first-party
   code calls it in a way that looks like a DataFrame source, and the result is used
   like a DataFrame afterward.
2. **`py.typed` trust** (only for packages that declare it — see below): your own code
   calls it through a tracked `self.<attr>` — no usage confirmation needed, since the
   package's own declared return type is authoritative.

Either route indexes that package's source the same way a project-local file is
indexed: its `Annotated[...]`/`BaseSchema` declarations, recognized transform patterns
(rename, drop, case-fold, etc.), and — see [Bare return
types](#bare-pddataframepldataframe-return-types) below — plain `pd.DataFrame`/
`pl.DataFrame` return annotations are all read from it directly.

#### Behavioral discovery: a call whose result is used like a DataFrame

The result of an unrecognized call — a bare function, `module.func(...)`, or
`self.<attr>.<method>(...)` on an instance set up in `__init__` — is later subscripted
or has a pandas/polars method called on it:

```python
# your project's own code — no config needed for this to get traced
from internal_snowflake_pkg import load_orders

orders = load_orders(query)  # unrecognized call...
print(orders["order_id"])  # ...but subscripted like a DataFrame — traced automatically
```

The same applies to a repository/wrapper-class pattern — a very common shape for
internal packages that wrap a database connector — as long as the wrapper's result is
used somewhere:

```python
# your project's own code
from internal_snowflake_pkg import DataRepository


class Pipeline:
    def __init__(self):
        self._data_repository = DataRepository()  # tracked: attr -> class, in __init__

    def run(self):
        df = self._data_repository.get_training(query)  # unrecognized call...
        print(df["feature_a"])  # ...but subscripted like a DataFrame — traced automatically
```

This route works for **any** installed package, regardless of whether it ships type
annotations — it's a fallback that asks "was this actually used like a DataFrame?"
rather than trusting a declared type.

#### `py.typed` trust: no usage confirmation needed

A package that ships a [PEP 561](https://peps.python.org/pep-0561/) `py.typed` marker
is declaring that its own type annotations are meant to be trusted by tooling. When a
tracked `self.<attr>.<method>(...)` call's `<attr>` resolves to a class from a
`py.typed` package, typedframes traces it **immediately** — the package's own return
annotation is read directly, without needing to see the result used like a DataFrame
anywhere first:

```python
# your project's own code — self._data_repository is never subscripted, printed, or
# passed anywhere DataFrame-shaped in this file. Still traced, because
# internal_repo_pkg/py.typed exists.
from internal_repo_pkg import DataRepository


class Pipeline:
    def __init__(self):
        self._data_repository = DataRepository()

    def run(self):
        df = self._data_repository.get(query)
        return df  # never used as a DataFrame here -- doesn't matter
```

Only `self.<attr>.<method>(...)` calls go through this route today (not bare or
`module.func()` calls) — matching the shape most repository/wrapper packages actually
use. A package without `py.typed` isn't penalized for it; it simply falls back to
behavioral discovery, exactly as it always has.

#### Bare `pd.DataFrame`/`pl.DataFrame` return types

Most third-party packages have no reason to know about this project's `Schema`
classes, so their return annotations — `py.typed`-declared or not — are almost always
a bare `pd.DataFrame`/`pl.DataFrame`, never `Annotated[pd.DataFrame, YourSchema]`. A
bare DataFrame return type is still registered as a resolved DataFrame origin, with an
**open schema**: it counts toward [DataFrame schema
coverage](../usage.md#dataframe-schema-coverage-thresholds) (this checker knows it's a
DataFrame), but no specific column is ever flagged as unknown against it (this checker
doesn't know *which* columns), the same treatment a Feast retrieval's unresolvable
columns already get. If the package's real source is available and its function's body
resolves a concrete column set (e.g. a `usecols=`-style load, or a SQL `SELECT` list),
that's used instead — a bare return annotation is the lowest-priority fallback, never a
ceiling on precision.

Auto-discovery only ever considers packages your own code actually imports and calls
this way — it never scans the whole `site-packages` tree, so pandas/polars/numpy/etc.
being installed (and never having a call site of their own left unresolved, since
`pd.read_csv`-style calls are always recognized directly) never triggers tracing into
their own, often enormous, internal source. Auto-discovered candidates are also capped
at 20 packages per project, so a codebase that happens to call many different external
packages in DataFrame-shaped ways can't balloon index-build cost; `trace_external_packages`
entries are never subject to that cap.

Two settings give you explicit control over this:

```toml
[tool.typedframes]
trace_external_packages = ["internal_snowflake_pkg"]      # force-trace, even if auto-discovery wouldn't catch it
excluded_external_packages = ["some_huge_or_untrusted_pkg"] # opt out, even if auto-discovery would have traced it
```

- `trace_external_packages` always wins — a package named there is traced regardless
  of `excluded_external_packages` or the auto-discovery cap. Use it for a package whose
  usage pattern is too indirect for auto-discovery to catch (e.g. passed as a callback
  rather than called directly).
- `excluded_external_packages` only suppresses *auto-discovered* candidates. It has no
  effect on a package also named in `trace_external_packages`.
- The package's install location is auto-detected from the project's own `.venv`
  (`lib/pythonX.Y/site-packages` on Unix, `Lib/site-packages` on Windows) — there is no
  path override in this version, and no other virtualenv-manager layout is searched.
- Only the resolved packages' own directories are walked — never the whole
  `site-packages` tree.
- **Editable installs are not supported in this version.** A package installed via
  `pip install -e` (or `uv`'s equivalent) resolves through a `.pth`/`direct_url.json`
  redirect rather than living directly under `site-packages`, and isn't found by the
  current auto-detection. Install the package normally (a real, non-editable install)
  for it to be traced. This applies to `py.typed` detection too: the marker file is
  looked for at `<site-packages>/<package>/py.typed`, so an editable install's `py.typed`
  isn't found any more than its source is.
- A `py.typed` package is still subject to the same 20-package auto-discovery cap and
  `excluded_external_packages` opt-out as any other auto-discovered candidate — the
  only thing `py.typed` changes is that behavioral confirmation (a subscript or
  pandas/polars method call on the result) isn't required first, for the
  `self.<attr>.<method>(...)` shape specifically.
- Indexing an external package means trusting its source enough to run static analysis
  over it. Auto-discovery only ever adds packages your own project's code demonstrably
  calls in a DataFrame-shaped way, never anything installed but unused this way — but
  if you want a hard guarantee that nothing outside the project is ever indexed without
  an explicit name, list the specific packages to keep out in
  `excluded_external_packages`. There is no single setting to disable auto-discovery
  project-wide in this version; exclusion is by exact package name.

### Excluding directories

The following are pruned by default — no config needed:

```
.bzr  .claude  .direnv  .eggs  .git  .git-rewrite  .hg  .ipynb_checkpoints
.mypy_cache  .nox  .pants.d  .pytest_cache  .pytype  .ruff_cache  .svn  .tox
.venv  .vscode  .idea  __pycache__  _build  buck-out  build  dist
node_modules  site-packages  target  venv
```

`target` is a Rust/maturin project's build output, which can hold thousands of directories.

`exclude` **replaces this default list entirely** — matching by bare directory name,
not a path/glob pattern:

```toml
[tool.typedframes]
exclude = [".claude", "legacy"]
```

This mirrors ruff's own `exclude` (there's no separate `extend-exclude`-style option
here): once `exclude` is set, only the names you list are pruned, so re-list `.venv`
(or anything else from the default set you still want ignored) alongside your own
additions, or it'll be walked. An explicit `exclude = []` is a deliberate way to prune
nothing at all.

Applies both when checking a directory directly (`typedframes check .`) and to the
cross-file project index — a single `exclude` value controls both.

---

::: typedframes.cli.main
