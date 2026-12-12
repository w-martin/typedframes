# Usage Guide

## Installation

```shell
pip install typedframes
```

For pandas or polars support, install the relevant extra:

```shell
pip install typedframes[pandas]   # includes pandas
pip install typedframes[polars]   # includes polars
```

## Step 1 — Run the checker on existing code

No schema classes required. If your code already uses `usecols=` or `columns=` on read
calls, the checker can validate downstream column access immediately:

```shell
typedframes check src/
```

```python
import pandas as pd

orders = pd.read_csv("orders.csv", usecols=["order_id", "amount", "status"])
print(orders["amount"])  # ✓ OK
print(orders["revenue"])  # ✗ unknown-column — 'revenue' not in inferred set
```

Output uses `file:line:col: severity[code] message` format, matching ty and ruff:

```
src/pipeline.py:42:8: error[unknown-column] Column 'revenue' not in inferred set
```

The checker infers `{order_id, amount, status}` from `usecols=` and propagates that set
through `.rename()`, `.drop()`, `.assign()`, and `.select()` chains.

**Any file format works.** `read_parquet`, `read_json`, `read_excel`, and `read_feather`
are all recognized — just pass `columns=` / `usecols=` to supply column names:

```python
df = pd.read_parquet("orders.parquet", columns=["order_id", "amount"])
pl_df = pl.read_parquet("orders.parquet", columns=["order_id", "amount"])
```

**Anything the checker can work out without running your code works as well as a
literal.** A column list, a dict, a column name or a SQL string held in a variable, or
built from other constants, is evaluated before checking:

```python
BASE = ["order_id", "amount"]
COLS = BASE + [f"m{i}" for i in range(3)]
df = pd.read_csv("orders.csv", usecols=COLS)  # {order_id, amount, m0, m1, m2}

data = {"order_id": [1, 2], "amount": [9.5, 3.0]}
frame = pd.DataFrame(data)  # {order_id, amount}

KEEP = ["order_id"]
slim = frame[KEEP]  # narrows to {order_id}
RENAMES = {"amount": "total"}
renamed = frame.rename(columns=RENAMES)  # {order_id, total}

TABLE = "orders"
orders = pd.read_sql(f"SELECT order_id, amount FROM {TABLE}", conn)
```

Evaluated: string, number, boolean, `None`, list, tuple, set and dict literals (with
`*`/`**` spreads); f-strings, `str.format`, `+` and `*`, set and dict operators,
`and`/`or`/`not`, comparisons and `a if c else b`; indexing and slicing; `len`, `list`,
`tuple`, `set`, `dict` (and `frozendict`), `sorted`, `reversed`, `range`, `zip`, `enumerate`, `min`, `max`,
`sum`, `str`, `int`, `bool`, `any`, `all`; the common string methods (`join`, `split`,
`replace`, `strip`, `lower`, `upper`, `title`, `startswith`, ...) and `dict.keys()`,
`.values()`, `.items()`, `.get()`; and list, set and dict comprehensions over anything
that is itself evaluable, including the PEP 798 unpacking forms (`[*g for g in groups]`,
`{**m for m in maps}`). Scopes are respected: a name bound once inside a function
resolves there, and a module-level constant is visible inside functions unless a function
rebinds it.

Your own simple functions, class attributes and imports from other project files are
followed too:

```python
# config.py
BASE = ["order_id", "amount"]


def metric_cols(prefix, n=2):
    return [f"{prefix}{i}" for i in range(n)] + BASE


class Cols:
    KEEP = ["order_id"]


# job.py
from config import BASE, metric_cols
import config

a = pd.read_csv("a.csv", usecols=metric_cols("m"))  # {m0, m1, order_id, amount}
b = pd.read_csv("b.csv", usecols=config.BASE)  # {order_id, amount}
c = pd.read_csv("c.csv", usecols=config.Cols.KEEP)  # {order_id}
```

A function is evaluated only if its body is plain assignments and one `return` (no loops,
branches, `global`, decorators or `*args`), every call in it evaluates, and the arguments
are themselves evaluable. A class attribute (`Cols.KEEP`) is read when the class has at
most one base class, also defined in the same file, no decorator other than
`dataclasses.dataclass` (without `slots=True`), no `metaclass`, and the attribute is assigned
once and never set, deleted or mutated. String enum members (`Col.HR`, `Col.HR.value`) are read
the same way, and `Col.NOPE` is an error when the enum has no such member. An instance of a
`frozen=True` dataclass built with no arguments (`N = Names()`) gives its field defaults
(`N.dow`), unless the class defines `__init__`, `__post_init__`, `__new__` or attribute hooks.
Across files, a module's constants, functions, classes and enums are read as above:
`from config import X`, `import config [as c]`, `from pkg import config`, relative imports and
names a package's `__init__.py` re-exports are all resolved, and `lazy import` / `lazy from` are
read like their eager forms. Relative imports
also bring in schemas, functions and helper summaries from the file they name, as absolute ones do.
A function from another file can only read that file's own constants and functions, never
the importing file's names. A list, dict or set that another checked file may change
(`COLS.append("b")` after importing it, or `cfg.COLS = ...`) is not read across files, and
nor is any constant another file assigns through the module (`cfg.NAME = "b"`).

**Never evaluated:** anything that depends on IO, randomness, time, the environment or
runtime values (`open`, `json.load`, `os.environ`, `sys.argv`, `random`, `datetime.now`,
`input`), function parameters, a loop variable over something unknown, or a call to a
function the checker doesn't know. A set is never turned into an ordered sequence
(`list(some_set)`), because Python's order for it varies between runs.

**When a name stops being followed.** The name has to be bound exactly once in its scope,
to a plain `x = ...` or an annotation that is just a builtin type (`COLS: list[str] =
[...]`; `df: Annotated[pd.DataFrame, S] = None` is a DataFrame, not a constant). It stops
being followed if anything could change it: `COLS.append(...)`, `COLS[0] = ...`,
`COLS += ...`, an alias (`other = COLS`), passing it to a function the checker doesn't
know, returning it, or storing it in a container or attribute. Reading it is fine:
`len(COLS)`, `"a" in COLS`, iterating, indexing, `usecols=COLS`, and passing it to any
DataFrame method (`select`, `drop`, `rename`, `merge`, `groupby`, ...) or to `pd.` /
`pl.` functions. A string, number or tuple of them can't be changed at all, so it can be
used any way. A name is also not followed if the file calls `globals()`, `vars()`,
`exec`, `eval` or `locals()`, or has `from module import *`.

**Jupyter notebooks are checked too.** `typedframes check src/` picks up `.ipynb` files
alongside `.py` files with no flag and no conversion step, reporting each diagnostic as
`analysis.ipynb:cell 10:1:1: ...` — see [Jupyter notebooks](api/cli.md#jupyter-notebooks).

## Step 2 — Add a schema class

Define a `BaseSchema` class when you want cross-file awareness and IDE autocomplete:

```python
from typing import Annotated
import pandas as pd
from typedframes import BaseSchema, Column


class OrderSchema(BaseSchema):
    order_id = Column(type=int)
    amount = Column(type=float)
    status = Column(type=str)


def load_orders(path: str) -> Annotated[pd.DataFrame, OrderSchema]:
    return pd.read_csv(path, usecols=["order_id", "amount", "status"])
```

Now every file that calls `load_orders()` has its column access validated against
`OrderSchema` — even without any annotation in the calling file.

## Step 3 — Use with pandas

Annotate variables with `Annotated[pd.DataFrame, Schema]` and access columns as strings:

```python
from typing import Annotated
import pandas as pd
from typedframes import BaseSchema, Column


class UserSchema(BaseSchema):
    user_id = Column(type=int)
    email = Column(type=str)
    region = Column(type=str)


df: Annotated[pd.DataFrame, UserSchema] = pd.read_csv("users.csv")
print(df["user_id"])  # ✓ validated by checker
print(df["username"])  # ✗ unknown-column: 'username' not in UserSchema

# Refactor-safe access via .s descriptor (returns the column name as str)
print(df[UserSchema.user_id.s])
df.groupby(UserSchema.region.s).agg({"amount": "sum"})
```

### Method chains

The checker tracks schema through method chains:

```python
# rename — checker updates the column set
renamed = df.rename(columns={"region": "country"})
print(renamed["country"])  # ✓ OK — renamed
print(renamed["region"])  # ✗ unknown-column — renamed to 'country'

# drop — checker removes the column
slim = df.drop(columns=["region"])
print(slim["user_id"])  # ✓ OK
print(slim["region"])  # ✗ unknown-column — was dropped

# assign — checker adds the new column
enriched = df.assign(domain=df["email"].str.split("@").str[1])
print(enriched["domain"])  # ✓ OK — newly added
```

### Merges, concatenation and derived names

`a.merge(b, on="k")` follows pandas' suffix rules: a non-key column both frames carry comes out as
`<c>_x` / `<c>_y` (or the pair given as `suffixes=`), so a read of the bare name, or of a name that
only an unused `suffixes=` would have produced, is an `unknown-column`. With no `on=` every shared
column is the key. `pd.concat([a, b, c])` unions every operand; when one of them is a frame the
checker cannot see, the result is no longer followed (rather than being treated as unresolved).

A frame derived under a new name keeps its columns the way a reassignment does: `b = a.copy()`,
`a[["x"]].copy()`, `a.astype(int)`, `a.drop_duplicates("x")`, `a.groupby("k").tail(1)`,
`a.loc[mask]`, `a[a["x"] > 0].copy()`, `a.iloc[:2]`, `a.set_index("k")` and
`a.sort_values("k").reset_index(drop=True)`. `df.groupby(k).agg(out=("col", "fn"))`,
`df.groupby(k)["v"].agg(["mean", "sum"])`, `df.groupby(k)["v"].sum().to_frame()` and
`df.pivot_table(index=…, values=…)` give a result whose columns are the outputs, and the group
keys or pivot index are the index until `reset_index()` (`reset_index(name="n")` names a per-group
Series).

Frames held in a dict literal and read back only through literal keys (`frames["train"]["x"]`) are
followed like named frames; any other use of the dict (`.items()`, a computed key, a store) leaves
them alone. `a, b = load()` takes the columns of each frame a function of the same file returns as
a tuple.

`df.query("...")` and `df.eval("...")` strings are read as column names: a bare name the frame
lacks is an `unknown-column`. `@locals`, attributes, function names and string literals are skipped;
`eval("c = a + b")` adds `c` to the result.

Column names passed as arguments are checked on a frame with a known column list: a list selection
anywhere (`print(df[["a", "b"]])`), the sources of a named aggregation, the arguments of
`pivot_table`/`pivot`/`melt`, and the columns an `assign(...)`, `pipe(...)` or row-wise `apply(...,
axis=1)` lambda reads off its parameter.

### Frames known only by name

A frame with no column list can still be checked for what it certainly *lost*. After
`items.drop(columns=["created_at"], inplace=True)`, `items = items.rename(columns={"old": "new"})` or
`both = pd.get_dummies(df, columns=["category"])`, a read of `created_at`, `old` or `category` on that
frame is an `unknown-column` error, whatever else the frame holds; an assignment, `assign` or `insert`
of the name brings it back. Only edits that run on every path count, and a frame that is rebuilt or
handed to a function the checker cannot see into starts over. See the
[method matrix](method-matrix.md#frames-known-only-by-name-open-frames).

A frame stored on `self` (`self.df = pd.read_csv(...)`, or a frame parameter, constructor or chain
on another such attribute) is checked like a local inside each method. At a method's entry its
columns are unknown, since another method or the caller may have changed them, so only edits made
earlier in the same method count; a call that can reach `self` (`self.refresh()`, `helper(self)`)
starts it over. `suggest` never narrows a load stored on `self`, and withholds a load whose frame
later reads a name that a rename or drop on it took away.

A frame held in a field annotated as a frame (`pd.DataFrame`, with or without a schema) has the
columns the project stores there:

```python
@dataclass(frozen=True)
class Members:
    frame: Annotated[pd.DataFrame, MemberSchema]


def load(repo) -> Members:
    return Members(frame=repo.get(QueryDto(sql=queries.members.sql)))


def fit(members: Members) -> None:
    members.frame["spnd"]  # unknown-column: not selected by members.sql
```

Every place in the project that stores into the field counts, notebooks included: a constructor
argument, by keyword or position (through `__init__` when it copies a parameter to the field),
including through an alias of the class, a dotted path to it, an import inside a function,
`cls(...)` and a subclass; `obj.frame = ...`, `setattr(obj, "frame", ...)` and
`dataclasses.replace(obj, frame=...)`; and `obj.frame["c"] = ...`, which adds `c`, also through a
local bound to `obj.frame` or `getattr(obj, "frame")`. When each stored frame is a query result
whose SQL the checker follows, or a frame literal (`pd.DataFrame({"member_id": [1]})`, in a test
say), the field has the union of their columns, and reading another is `unknown-column`. A field
read through a parameter annotated `"Members"`, or with `Members` imported under
`if TYPE_CHECKING:`, counts the same. Anything else leaves the field to its annotation:
- a store that is not such a result: `pd.read_parquet(...)`, a frame made from a query result
  such as `pd.merge(..)`, one changed in place by `insert`, `pop`, `update` or `inplace=True`, a
  query handed through a function of the project, `Members(**kwargs)`, or a load whose function
  is not one imported from outside the project (`read_sql = lambda ..`, a parameter named
  `read_sql`, a project module's `db.read_sql`) or whose query a local or parameter of the same
  name may hide (`def load(MEMBERS_SQL): ..`);
- a frame from the field, or one stored there, handed to a function or method of the project
  that changes it in place, stores it or hands it on to one that does, or to a call outside the
  project not known only to read it (`len`, `print`, `isinstance` and frame methods such as
  `head` or `sum` are, unless given `**options`, which may hold `inplace=True`);
- any other use of an attribute of the field's name, on any object, that may change or replace
  what it holds: returned, kept in another object or container, taken back out of one
  (`(m.frame,)[0]`, `sorted([m.frame])[0]`, `flag and m.frame`), bound by `:=` or a `case`
  pattern, a method called on it that is not known only to read, a part of it changed
  (`m.frame.columns.values[0] = ..`), a method that changes it taken off it without being called
  there (`ins = m.frame.insert`, `partial(m.frame.rename, ..)`, `map(m.frame.insert, ..)`),
  `getattr` with a computed name or handed on
  (`reduce(getattr, ..)`), `setattr`, `attrgetter` naming it, `vars` (other than of
  `parse_args()`), `__dict__`, an attribute fetched another way (`inspect.getmembers`,
  `inspect.getattr_static`, `__getattribute__`, `__getstate__`, `__reduce_ex__`), `exec`, `eval`,
  `sys.modules`, unpickling (`pickle`, `joblib`, `pd.read_pickle`, `yaml.unsafe_load`), a copy
  with changes (`copy.replace`, `__replace__`, `attrs.evolve`, pydantic's `model_copy`), or a
  frame accessor the project registers; through `self`, only uses in the class, a class it derives
  from or one deriving from it count;
- the field changed through what it hands out (`m.frame.groupby("k").obj`, `g.obj` after
  `g = m.frame.groupby("k")`, `m.frame._df`), or given a callable that may change it
  (`m.frame.where(lambda d: d.insert(..))`, `m.frame.where(add)` for a function `add` of the module
  that changes its parameter); a metaclass's `__instancecheck__` or `__subclasscheck__`, which
  `isinstance` hands the field;
- the field handed to a function of the project that reaches the parameter other than by plain
  edits (another name, a container, a loop, a nested function or lambda, what it hands out,
  `*args` or `**kwargs`), or that has a decorator other than `staticmethod`, `classmethod`,
  `abstractmethod`, `override` and `property`; what the field hands out bound to a name and
  selected or styled again (`h = g[["v"]]`, `t = s.format(..)`) is followed like `g`;
- a class whose own code may change its fields: a decorator other than the standard library's
  `@dataclass` (one the project defines, rebinds or patches counts as other), class
  keywords, a dunder method other than plain ones (`__setattr__`, `__post_init__`), a property
  setter, a function bound in its body, a method that runs a constructor
  (`super().__init__(..)`), more than one base class, a base class the checker cannot read, an
  attribute set on the class from outside (`MemberFrame.tag = ..`), or a class deriving from it
  made inside a function, by `type(..)` or with `MethodType`;
- the stored frame kept elsewhere too: given for two fields of one constructor call, or, where
  `__init__` copies a parameter to the field, that parameter also bound to a local, kept in
  another attribute or a container, or handed to a call there (`frame.pipe(..)` included);
- a field read through a parameter of a function with a decorator other than `staticmethod`,
  `classmethod`, `property` and its `setter`/`getter`/`deleter`, `cached_property`, `cache`,
  `lru_cache`, `wraps`, `overload`, `override`, `final` or `abstractmethod` (`@validate_call` or
  `@app.post(..)` may build or swap what it is given), through a parameter annotated with a
  `Protocol`, which any class with the field matches, or through `self.<attr>` when the project
  sets `<attr>` other than once in `__init__` (another method, `setattr`, or a second assignment);
- the class named in a field annotation of a class a library may build from data: one with a
  base class (a pydantic model, say), or any class in a module that imports pydantic, dacite,
  cattrs, msgspec, mashumaro, dataclasses_json or a similar library;
- a default for the field, in the class body or as the constructor's parameter's default;
- a store into an object annotated as `object`, a `TypeVar` or a `Protocol`, which may be the
  field's class;
- the class constructed under a name the checker cannot follow to it (`Members = MemberFrame` in
  another module), or by a star import;
- the class referred to other than by calling it: `partial(Members, ...)`, kept in a list, dict
  or class attribute (`model = MemberFrame`), bound to a name inside a function, given as a
  default, picked by `:=`, `if`/`else` or `or`, reached through `__mro__` or another dunder, a
  `type[MemberFrame]` parameter, a `TypeVar` bound to it, its name as a string (`getattr(model,
  "MemberFrame")`, `pydoc.locate(..)`), or an attribute of what the checker cannot follow
  (`sys.modules[..].MemberFrame`);
- a stored value the checker cannot pin to one binding (a parameter of a lambda, a name an
  `except` or `case` also binds, a local also used another way, one a nested function or lambda
  refers to, or one handed to a function that changes an item of its `*args` or `**kwargs`, or to
  a method a subclass overrides to change it), or positions past a field the
  generated constructor leaves out (`field(init=False)`, `InitVar`, `KW_ONLY`, `kw_only=True`);
- a check of one file or of a folder below the project root, or a project whose notebooks or
  modules cannot be read (a module not in UTF-8), which holds Python the checker does not read
  (`.pyw`, `.pyx`, `.pxd`, `.ipy`, a script without an extension that starts `#!..python`, or a
  Quarto or R Markdown document with a Python chunk), or which excludes a folder holding code (a configured
  exclude, or one named like an environment, such as `venv` or `node_modules`, inside a
  package), where stores elsewhere are unseen.

With a schema, a column
the schema does not name is then accepted and a near miss is the warning `likely-column-typo`; in a
project whose SQL the checker follows, the first undeclared column read is `unverifiable-column`,
naming the store it could not follow. Without a schema, nothing on the field is checked.

The field may be annotated in the class body, as a property's return type, or through `__init__`
(`self.frame = frame`, with `frame` an annotated parameter). The object must be a parameter annotated
with the class, a local built by calling it, or an attribute of `self` holding one; an object returned
by a function is not followed.

A read of a column on a frame known only by name ahead of the only statement that gives the frame that column
(`df["blend"] = df["prior"] * 2` and then `df["prior"] = ...`) raises the warning
`column-read-before-assignment`. It cannot be an error, since the data may already carry the column;
a statement that reads the column it writes (`df["x"] = df["x"].fillna(0)`) is taken as proof it did.
The same warning covers a column read before `df = df.merge(right, on=...)` (or a polars `join`)
brings it in as a non-key column of a known `right`: had `df` held it already, the merge would have
suffixed both copies. A `suffixes=` argument turns this off. It also covers a column read before
`df = df.with_columns(...alias("c"))` or `df = df.assign(c=...)` gives it, unless that call reads `c`.

An edit made inside a loop or branch (`df = df.drop(columns=["c"])`) holds for the rest of that
block; after it, only what every path removed is certain. `x.drop(columns=[...])` and
`x.rename(columns={...})` mark `x` as a frame whatever produced it, as does a call to a method that
the class of `self.<attr>` (a `Protocol` included) declares to return a bare frame.

A column read once on such a frame and named nowhere else in the file (string literals, including
the words of SQL text, identifiers, keyword names, and constants and enums of imported project
modules) raises the warning `likely-column-typo` when it is one edit (two, for names of five or
more characters) from exactly one name that is mentioned. Names that differ only in a short
prefix or suffix word (`o_precip`/`d_precip`), or two names each read once and each other's
nearest match, are left alone.

A function that returns a chain of literal edits of its first parameter (`return frame.assign(p=1)`,
`frame.with_columns(p_final=…)`, `frame.drop(columns=[…])`) gives its caller `frame`'s columns with
those edits applied, whatever the return annotation says; a helper whose result cannot be derived
leaves the caller's frame unresolved (reported once, as a warning, when a column is read from it).

A frame's columns are also unknown from the statement that may change them other than by an edit
naming the frame: through an object it hands out that refers back to it (`df.groupby("k").obj`,
`df.style.data`, `g.obj` after `g = df.groupby("k")`), a private attribute (`df._mgr`), a
callable given to it that may change what it is given (`df.where(lambda d: d.insert(..))`,
`df[lambda d: d.pop("k")]`, `df.where(add)` for a function `add` that changes its parameter,
`f(df)` after `f = lambda d: d.insert(..)`, `df.pipe(g)` for any `g` but a lambda that only
reads), or a call of a helper that reaches its parameter other than by plain edits: through
another name, a container, a loop, a nested function or lambda, or what the parameter hands out.
A helper with a decorator other than `staticmethod`, `classmethod`, `abstractmethod` and
`override` may change the frame it is given in ways its body does not show (`cache` and
`lru_cache` take no frame). The same holds for a frame handed to any function, method or class
of the project at any position or keyword that changes, keeps or hands on that parameter
(`tag(1, df)`, `inner(x=df)`, `T.tag(df)`, `o.tag(df)`, `h.tag(df)` for a module `h` imported
with `from app import h`, `T(df)` for a class that keeps it, `def tag(*frames)`), or that gets the
frame in a container (`tag(*[df])`, `bump((df, 1))` for a `bump` that loops over what it is given),
from a comprehension (`[tag(d) for d in [df]]`) or together with a callable of the project that
may change it (`map(tag, [df])`, `Thread(target=tag, args=(df,))`, `partial(tag, df)`). A callee is
found through relative and dotted imports (`from . import helpers`, `app.helpers.tag`), imports inside
a function, every branch of a `try`/`except ImportError` import, a call through the class
(`B.run(B(), df)`), and, when nothing else names it, any function or method of the project of that
name; a class attribute or module name bound to a lambda or another function (`tag =
staticmethod(lambda d: ..)`, `tag = _tag`, `tag = wrap(tag)`) may change anything it is given. A
function outside the project is taken not to change what it is given. A name bound to a call that
may give the frame back as itself (`e = ident(df)` for `def ident(x): return x`, a method or imported
function that returns its parameter, a lambda `lambda d: d`, `typing.cast(T, df)`,
`df.pandera.add_schema(S)` or `S.validate(df, inplace=True)`) is the same frame, so an edit through it
leaves `df`'s columns unknown, as does an edit of the call itself (`ident(df)["c"] = ..`); so do the
other spellings of another name for the frame (`e: T = df`, `e = f = df`, `(e := df)`, `e, n = df, 1`,
`e = df if c else other`). A frame stored on an object or in a container (`box.d = df`, `self.df =
df`, `xs["a"] = df`, `SimpleNamespace(d=df)`) is unknown after a statement that uses that object or
may run code of the project (a call, a property, `with`, an operator), unless the container is one the
function made itself and is only looped over, measured or added to. A frame handed to a setter or
operator of the project that may change what it is given (`k.p = df` with a `__setattr__`, a
descriptor's `__set__` or a property setter; `k += df`; `K()[df]`), a frame method given `**kwargs`
(`df.rename(**kw)`, which may be in place) and a call of the frame's own dunders (`df.__init__(..)`)
leave its columns unknown too. So do code the function defines itself that mentions the frame (a
nested function once called, a decorated one or a class body at once, a lambda kept in a list
that is looped over); a call of something the checker cannot place, which may be any code of the
project (a local or global name that is neither imported nor a builtin, `self.fn(df)` or `h.fn(df)`
for an attribute that is no method, `make()(df)`, `HOOKS[0](df)`, `tag.__call__(df)`); another
spelling of a changing method (`getattr(df, "insert")(..)`, `type(df).__setitem__(df, ..)`,
`pd.DataFrame.insert(df, ..)`, `df.insert(*args)`, an in-place method inside a comprehension or
another call); a name that may hold the frame (`[e, n] = df, 1`, `*r, e = 1, 2, df`, `[df][0]`,
`next(iter([df]))`, `for e in reversed([df])`, `with nullcontext(df) as e`, `match df: case e:`,
`locals()["e"]`); a call result that may be the frame and is kept other than under a plain name
(`pick(df).insert(..)`, `tag(pick(df))`, `box.d = pick(df)`); a frame put where other code reaches
it (a `global` name, `q.put(df)`, `heapq.heappush(h, df)`, a context variable); and a frame in a
container or `*args` handed to a helper that edits anything in place or hands part of a parameter
on. A tuple key (`df["A", "1"]`) is one label, of columns that may be a
MultiIndex, so it selects no list of columns and its result is not followed as a frame. A name bound to a grouping or styler (`g =
df.groupby("k")[["v"]]`, `h = g[["v"]]`, `t = df.style.format(..)`) is not a frame, so
`g.ngroups` is not read as a column, and a change through it reaches the frame; once such a
name is stored on another object (`box.g = g`), any later call that may run other code leaves
the frame's columns unknown. `df.reset_index(inplace=True)` adds the index as columns the checker
does not know, so the frame's columns are unknown from there unless `drop=True`.

`df.pandera` is not read as a column: pandera registers the accessor once anything in the
process imports it, which another module or a dependency may have done.

Two coverage notes. The summary counts a frame where it is created; frames derived from a tracked
one that the checker later stopped following are reported beside it (`3 derived frames lost their
columns later`) and listed by `--coverage-detail=explain`. A `ClassVar`-annotated column constant
still gets the `assumed-constant` note: `ClassVar` does not stop a subclass rebinding it, and `Final`
does while satisfying ruff's `RUF012`, so `typedframes suggest` rewrites `ClassVar[T]` to `Final[T]`
and removes the `ClassVar` import when nothing else uses it. SQL text is not parsed for column
reads; a `cursor.fetchall()` frame has columns when it is built with a literal `schema=[…]`.

### Supported column-set transforms

Beyond `rename`/`drop`/`assign`/`select` above, the checker recognizes a fixed,
enumerated set of AST shapes that transform an *already-known* column set. Two are a
case-fold of every column — useful for connectors like Snowflake that genuinely
upper-case unquoted identifiers, when a wrapper function normalizes the case back
before returning:

```python
# .rename(columns=str.lower) / .rename(columns=str.upper) — a callable, not a dict
lowered = df.rename(columns=str.lower)
print(lowered["order_id"])  # ✓ OK — folded
print(lowered["ORDER_ID"])  # ✗ unknown-column — that was the pre-fold spelling

# df.columns = df.columns.str.lower() / .str.upper() — attribute-assignment form
df.columns = df.columns.str.lower()
print(df["order_id"])  # ✓ OK
```

This propagates cross-file the same way any other inferred return schema does: a
helper function that queries a SQL connector and then case-folds the result before
`return`ing it gets its post-fold schema followed at every call site, with no
annotation required. If that helper lives in a genuinely separate, installed package
(a company-internal Snowflake wrapper, say) rather than your own project's source
tree, it's traced automatically as soon as your own code calls it and uses the result
like a DataFrame — see
[Tracing installed (non-project) packages](api/cli.md#tracing-installed-non-project-packages)
for exactly what triggers this and how to force-include or exclude a specific package.

**Only these specific shapes are recognized — not arbitrary transform functions.**
`df.rename(columns=my_company_pkg.normalize_columns)` or any other custom
function/lambda is invisible to the checker: the base schema passes through
*unchanged* (neither folded nor flagged as an error), the same as any other
unrecognized `rename()` argument. This isn't a gap that's merely unimplemented yet —
a static checker can't generally evaluate what an arbitrary Python function does to a
list of strings (that's undecidable in general, per Rice's theorem: the function
could do anything, including data-dependent logic) without actually running it. Only
a finite, explicitly-coded set of well-known patterns can ever be recognized this way;
if your organization's internal SQL wrapper does something not on this list, annotate
its return type explicitly (`Annotated[pd.DataFrame, YourSchema]`) instead of relying
on inference.

## Step 4 — Use with polars

The checker validates both subscript access and `pl.col()` references:

```python
from typing import Annotated
import polars as pl
from typedframes import BaseSchema, Column


class EventSchema(BaseSchema):
    event_id = Column(type=int)
    user_id = Column(type=int)
    timestamp = Column(type=str)


df: Annotated[pl.DataFrame, EventSchema] = pl.read_csv("events.csv")

# Subscript access — validated
print(df["event_id"])  # ✓ OK
print(df["typo"])  # ✗ unknown-column

# pl.col() references — also validated
df.select(pl.col("event_id"))  # ✓ OK
df.filter(pl.col("typo").is_not_null())  # ✗ unknown-column

# Descriptor .col access — refactor-safe polars expressions
df.filter(EventSchema.user_id.col > 100)
df.select(EventSchema.event_id.col, EventSchema.user_id.col)
```

## Step 5 — Schema composition

Build merged schemas for joins using inheritance or the `+` operator:

```python
from typedframes import BaseSchema, Column, combine_schemas


class OrderSchema(BaseSchema):
    order_id = Column(type=int)
    amount = Column(type=float)


class CustomerSchema(BaseSchema):
    customer_id = Column(type=int)
    name = Column(type=str)


# Multiple inheritance
class ReportSchema(OrderSchema, CustomerSchema):
    region = Column(type=str)


# Or use the + operator
ReportSchema = OrderSchema + CustomerSchema
```

Use `.s` for the merge key:

```python
merged: Annotated[pd.DataFrame, ReportSchema] = orders.merge(
    customers, left_on=OrderSchema.order_id.s, right_on=CustomerSchema.customer_id.s
)
```

## Function parameter contracts (missing-column)

Beyond validating column access at the point it happens, the checker infers a *contract*
for any function's first parameter: every column the function needs, drawn either from
what its body accesses or from a schema annotation on the parameter itself. Calling that
function with a DataFrame that doesn't satisfy the contract is caught at the **call
site** — across files, and through chains of helper functions.

### Inferred from the function body

```python
# transforms.py
def contact_label(customers):
    return customers["name"] + customers["email"]
```

```python
# pipeline.py
from loaders import load_customers
from transforms import contact_label

customers = load_customers(path)  # inferred columns: {customer_id, name, region}
contact_label(customers)
```

```
pipeline.py:5:1: error[missing-column] 'customers' passed to contact_label
  (transforms.py:2) is missing column(s) {email} — available: {customer_id, name,
  region}, required: {email, name}
```

Column-list slices count too — `df[["a", "b"]]` requires both `a` and `b` on the caller.

### Declared via a schema annotation

Annotate the parameter and the schema's full column list becomes the contract, taking
priority over body-scanning. This is more precise: it catches every column the function
needs, not just the ones its body happens to subscript directly.

```python
from typing import Annotated
import pandas as pd


def contact_label(customers: Annotated[pd.DataFrame, CustomerSchema]):
    print(customers["name"])
    # 'email' is declared on CustomerSchema but never subscripted here directly —
    # it's still part of the contract, and accessing it inside the function is
    # also validated against CustomerSchema like any other schema-annotated variable.
```

### Transitive through delegate calls

The first parameter's contract comes from the whole body only when every statement in
it runs on each call (simple statements, a `return` last): a read behind an `if`, a loop,
a conditional expression or `and`/`or` (`if "a" in df.columns: return df["a"]`) is no
requirement.

If a function only forwards its own parameter to other functions, the checker follows
the chain and unions their requirements — even when no single function in the chain
touches every required column itself:

```python
def preprocess(df):
    x = df["a"]
    return df


def enrich(df):
    y = df["b"]
    return df


def finalize(df):
    z = df["c"]
    return df


def transform(df):
    step1 = preprocess(df)
    step2 = enrich(step1)
    step3 = finalize(step2)
    return step3
```

`transform` itself never subscripts `df` — but the checker resolves its contract to
`{a, b, c}`, the union of everything `preprocess`, `enrich`, and `finalize` need, so a
caller supplying only `{a, b}` is still flagged at the `transform(df)` call site, even
though `c` is only ever referenced two calls deep, inside `finalize`.

### Every parameter, positional or keyword

Other parameters get a contract from the columns the body reads off them on every path
before anything could add them: reads after an `if`, loop or early `return`, or after the
frame is written to, rebound or handed to another function, are not counted. Arguments
are bound to parameters the way Python binds them, so keywords and later positions are
checked:

```python
import pandas as pd


def combine(left, right):
    return left["a"] + right["b"]


x = pd.read_csv("x.csv", usecols=["a"])
y = pd.read_csv("y.csv", usecols=["c"])
combine(x, right=y)
```

```
main.py:10:1: error[missing-column] 'y' passed to combine (main.py:4) as 'right' is
  missing column(s) {b} — available: {c}, required: {b}
```

A parameter passed straight on to another helper (`return combine(first, right=second)`)
takes on that helper's requirement, one level deep, across files too.

A call is checked only when its callee is a single known function: one defined in the
file, imported with `from module import name`, `module.helper(...)` through a plain
import, `self.helper(...)` (resolved through the class and its bases; silent if a
subclass in another file overrides the method, one in the same file overrides it
with a different requirement, or an instance attribute such as `self.helper = ...`
shadows it), or a method
called on a parameter annotated with a `typing.Protocol`, when every class in the project
defining that method requires the same columns. A name bound to two functions, a call
with `*args`/`**kwargs`, an argument that doesn't bind, a decorated, `async` or generator
function, and a frame whose columns are unknown all produce nothing.

## Ingestion warnings and exploration mode (untracked-dataframe)

By default, a bare DataFrame load (no `usecols=` / `columns=` / schema annotation)
produces a warning-level `untracked-dataframe` diagnostic — the checker has no column
information for it, and says so.

For EDA workflows where you load the full dataset first and don't want that noise yet,
downgrade it to a quiet info-level note instead:

```shell
typedframes check src/ --lenient-ingest
```

Suppress all warnings project-wide via `pyproject.toml`:

```toml
[tool.typedframes]
warnings = false
```

## DataFrame schema coverage thresholds

Every `check` run ends with a DataFrame schema coverage line:

```
ℹ 12/20 DataFrames had column info (60%) — DataFrame schema coverage, not a pass/fail result
```

**DataFrame schema coverage** is the fraction of DataFrames the checker could resolve
column information for. It is this project's analogue of the "type coverage" reported by
mypy, pyright, and pyre, and has nothing to do with test coverage — worth stating plainly,
because the vocabulary below (`fail_under`, `term-missing`) is borrowed from pytest-cov
and coverage.py.

It measures how much the checker could *see*, not how correct your code is: a low ratio
means most DataFrames arrived without resolvable column information, so there was little
to validate. It is informational by default.

To enforce it — failing CI when too much of the codebase is opaque to the checker —
turn on a threshold. Enforcement is **entirely opt-in**: with no
`[tool.typedframes.coverage]` table and no `--coverage-fail-under`, no threshold is evaluated
and the exit code is exactly what it was before.

### Unresolved schemas: recognized, but not column-checked

Not every recognized DataFrame carries a column list the checker can validate against.
Two kinds of origin are recognized but never resolve to a concrete column list:

- a **Feast retrieval** (`store.get_historical_features(...).to_df()`) whose `entity_df`
  argument isn't itself resolved to a concrete schema. Feast's real output is `entity_df`'s
  own columns plus the requested feature columns — when `entity_df` IS a concretely typed
  DataFrame at the call site, both halves are derivable and the result is fully typed and
  checked normally, no exception. It's only unresolved when `entity_df` itself can't be
  pinned down (an untyped parameter, an unresolved upstream call, ...);
- a **bare `-> pd.DataFrame` / `-> pl.DataFrame` return** with no attached `Schema` — the
  usual shape of an internal `py.typed` client library, reached through a plain call or
  through `self._client.get_data(...)`. There's nothing to derive here at all;
- a frame or parameter **annotated with a schema the checker can't find** —
  `Annotated[pd.DataFrame, Rows]` where `Rows` is neither defined in the file nor imported from
  a module the checker can follow. It raises an `unresolved-schema` warning (a failure under
  `--strict`), and the summary line reports it apart from the typed frames:
  `4/6 DataFrames had column info (67%), 2 annotated with an unresolved schema`. Imports inside
  an `if TYPE_CHECKING:` block are followed like any other, so the usual
  annotation-only-import layout resolves. A parameter annotated this way gets the warning but
  is not a frame the checker counts, so it does not change the coverage numbers. A file
  checked on its own cannot follow every import, so check the whole project to resolve them.

These do **not** count as covered, and the first column accessed on one — at the origin or at
any point downstream (a return, a reassignment, a `merge`/`concat`) — is flagged
`unverifiable-column` rather than passed through silently. The flag is raised once per frame, not
once per use, and carries the fix; writing a column into the frame is not a read and raises nothing. The checker genuinely doesn't
know whether the column exists, so it says exactly that instead of guessing either way. It is a
*warning*, like `unresolved-schema` (the same situation: recognised, but nothing to check against):
not knowing is not the same as being wrong, so correct code that calls a helper annotated
`-> pd.DataFrame` is not reported as an error. `--strict` still fails the run on one (as it does
on an `unresolved-schema`), and the coverage gate (`--coverage-fail-under`) measures how many such
frames there are. The message names
the line the frame came from:

```
src/pipeline.py:8:7: warning[unverifiable-column] Column 'conv_rate' cannot be verified: the frame from line 5 has no known column list (the checker could not derive it there); fix: give the frame its columns where it is created (`usecols=`/`columns=`, or a schema annotation; `typedframes suggest` proposes it) and every column use on it is checked. Reported once per frame.
```

A frame that merely *loses* tracking is not unresolved. `pd.concat([a, b])` with a frame the checker
cannot see, a reshaping call it does not model: the name stops being checked, and
`--coverage-detail=explain` lists the statement under `tracking ended` as `untracked`.

Recovering coverage means giving the origin real column information: annotating the
variable (`df: Annotated[pd.DataFrame, MySchema] = ...`), giving the library function a
`-> Annotated[pd.DataFrame, MySchema]` return type in place of the bare `-> pd.DataFrame`,
or — for Feast — making sure `entity_df` itself resolves to a concrete schema.

### One-off enforcement

```shell
typedframes check src/ --coverage-fail-under=90
```

Exits `1` if under 90% of DataFrames had column info. `--coverage-fail-under` is a **total
override**: one threshold for every file, ignoring the config table entirely (per-path
overrides included), so `--coverage-fail-under=100` really does mean 100% everywhere and can't
be quietly capped by a legacy exemption in config.

### Project configuration

Every supported key, shown at its default value:

```toml
[tool.typedframes.coverage]
# Master switch. Coverage enforcement is off unless this is true, so adding this
# table without setting it changes nothing.
enabled = false

# Minimum percentage of DataFrames that must have recognized column/schema info
# before `typedframes check` exits 1. Only consulted when `enabled = true`.
# Applies to every file not captured by a glob in [overrides] below.
fail_under = 100.0

# How much coverage detail to print after each check. One of:
#   "summary"      one line (the default, unchanged from before this feature)
#   "term-missing" per-file table plus the DataFrame sites lacking column info
# There's no "json" value here -- that's --output-format's job, not this key's.
# Pair detail = "term-missing" with --output-format=json (or [tool.typedframes]
# in general with an --output-format=json run) to get the exact same detail as
# structured JSON, nested under a "coverage" key, instead of the text table. See
# "Reporting: seeing what's missing" below for both forms side by side.
# Independent of `enabled` — a detailed report is useful without a gate, and
# vice versa. Overridden by `--coverage-detail`.
detail = "summary"

[tool.typedframes.coverage.overrides]
# Per-path glob overrides of `fail_under`, for holding legacy code to a lower bar
# than new code. Each glob is graded on its own files as a separate group, so a
# lenient legacy bucket can't drag down (or rescue) the rest of the project.
# Paths are matched project-relative: `**` spans any number of directories,
# `*` and `?` stay within one path segment.
# When several globs match one file the most specific wins — longest literal
# prefix before the first `*` or `?`. Files matching no glob use `fail_under`.
# "legacy/**" = 50.0
# "src/new_module/**" = 100.0
```

The same settings work in a standalone `typedframes.toml` at the project root, with the
`[tool.typedframes]` prefix dropped — the way `ruff.toml` drops `[tool.ruff]`:

```toml
# typedframes.toml
[coverage]
enabled = false
fail_under = 100.0
detail = "summary"

[coverage.overrides]
# "legacy/**" = 50.0
```

If both files exist, `typedframes.toml` wins **entirely**. The two are never merged, so
exactly one file always explains the whole configuration.

Config is read from the directory you point `check` at, and only that directory — there
is no walking up the ancestor chain, matching how `exclude` treats that path as the
project root. Checking a single file (`typedframes check src/pipeline.py`) therefore
picks up no coverage config file; use `--coverage-fail-under` there. (Single-file
*indexing* is separate and does walk up to the nearest `pyproject.toml`, since it needs
a root to resolve the file's imports against; with none, imports resolve from the
directory Python would import the file from: its own, or the one above its package.)

### A worked example

```toml
[tool.typedframes.coverage]
enabled = true
fail_under = 90.0

[tool.typedframes.coverage.overrides]
"legacy/**" = 40.0
```

With 8/10 DataFrames resolved under `legacy/` and 5/8 elsewhere:

```
✗ DataFrame schema coverage 62.5% is below the required 90.0% (5/8 DataFrames had column info)
```

`legacy/` passes on its own terms (80% against its 40% bar) and is not reported; the
rest of the project misses the 90% bar and fails the run. Each group is graded
independently, which is the point of the overrides — the legacy exemption never
silently improves the number the rest of your code is held to.

### Reporting: seeing what's missing

The default one-line DataFrame schema coverage summary gives a ratio but nothing to act
on. `--coverage-detail` controls how much more detail gets printed, and it takes three
values — `summary` (the default, one line, byte-for-byte what you already saw above),
`term-missing` (a per-file table naming the DataFrames that cost you coverage), and
`explain` (every DataFrame-shaped call found in a file, whether or not it was actually
counted — see [Diagnosing a lower-than-expected total: explain](#diagnosing-a-lower-than-expected-total-explain) below).

There's no `json` value on `--coverage-detail`. That's deliberate: **`--coverage-detail`
picks how much to show, `--output-format` picks the shape it's shown in** — they're two
independent axes, not two competing "give me JSON" flags. Ask for `term-missing` detail
under whichever `--output-format` you're already using, and the checker renders it in
that same shape: a text table under the default `text` format, or nested, structured JSON
under `--output-format=json`. The two examples below are the same underlying data in
each of those two shapes — pick whichever your CI setup consumes.

#### As a text table

Named after `coverage report -m` — `term-missing` here is the same idea as `pytest-cov`'s
`--cov-report=term-missing`:

```shell
typedframes check src/ --coverage-detail=term-missing
```

```
Name           Typed  Total   Cover   Missing
-----------------------------------------------
legacy/old.py      0      2      0%   old_one:2, old_two:3
src/new.py         1      2     50%   bad:3
src/feast.py       0      1      0%   df:4
-----------------------------------------------
TOTAL              1      5     20%
```

Each `Missing` entry is `variable:line`: the assignment where the checker recognized a
DataFrame origin but couldn't resolve its columns to a concrete list — including one
resolved only to an unresolved schema (see
[Unresolved schemas](#unresolved-schemas-recognized-but-not-column-checked)), like
`src/feast.py`'s `df` above. These are exactly the origins counted in the denominator but
not the numerator, so the listing always reconciles with the table — the count of missing
entries equals `Total - Typed` for every row.

That reconciliation is why the sites are tracked by the checker itself rather than
derived from `untracked-dataframe` warnings, which would not add up: some warnings are
retracted once a call site resolves the columns cross-file, and `warnings = false`
suppresses them entirely, while coverage is counted regardless.

Files with no recognized DataFrames are omitted from the table — a `0/0` row says
nothing about coverage and would only bury the rows that matter.

#### As structured JSON

Add `--output-format=json` to the exact same `--coverage-detail=term-missing` flag, and
you get the same information as a machine-readable document instead of a text table,
nested under a `coverage` key so stdout stays a single valid JSON document (never two
concatenated blobs):

```shell
typedframes check src/ --output-format=json --coverage-detail=term-missing
```

Shape of the payload, with the `errors` list elided for brevity:

```json
{
  "errors": [],
  "stats": {
    "dataframes_total": 3,
    "dataframes_typed": 2
  },
  "coverage": {
    "dataframes_total": 3,
    "dataframes_typed": 2,
    "percent": 66.66666666666667,
    "files": [
      {
        "file": "load.py",
        "dataframes_total": 3,
        "dataframes_typed": 2,
        "percent": 66.66666666666667,
        "missing": [{ "var": "sales", "line": 3, "col": 1 }]
      }
    ]
  }
}
```

`percent` is coverage over every DataFrame resolved to a concrete column list — the
number the gate uses, and the one the summary line prints.

Percentages in the JSON report are left unrounded — a consumer deciding whether a gate
passed needs the real ratio and can round for display itself. A file with no DataFrames
reports `null` rather than a fabricated percentage.

With `--coverage-detail=summary` (the default) and `--output-format=json`, the `coverage`
key is absent entirely and the JSON payload is exactly what it was before this feature
existed — asking for `term-missing` detail is what turns the key on, regardless of format.

`detail` is independent of `enabled`: you can get a detailed report with no threshold, or
a threshold with only the one-line summary. The CLI flag wins over the config key, so a
one-off `--coverage-detail=term-missing` needs no config edit.

#### Diagnosing a lower-than-expected total: `explain`

`term-missing` only ever shows DataFrames the checker already recognized as an origin —
it can't tell you about ones it never counted at all. If `dataframes_total` looks lower
than the number of `pd.DataFrame`/`pd.read_csv`/etc. calls you know are in your codebase,
`--coverage-detail=explain` is the diagnostic for that: it scans each file for every
`<module>.<load function>(...)`-shaped call — regardless of where it appears — and
reports each one as counted or not, and why:

```shell
typedframes check src/ --coverage-detail=explain
```

```
src/train.py
  12:5   pd.read_csv    COUNTED, typed (schema: inferred column set {order_id, amount} (defined at line 12))
  30:9   pd.DataFrame   COUNTED, untracked -- no static column info
  41:13  pd.DataFrame   NOT COUNTED — a `return` value, not assigned to a variable first
```

The checker recognizes a load call as an origin when it is the direct value of a plain
`x = ...` / `x: T = ...` assignment. A `return pd.read_csv(...)` / `return pl.read_parquet(...)`
is treated as if written `result = pd.read_csv(...)`; `return result`: it is counted, gets the
`untracked-dataframe` warning when its columns are unknown, and `suggest` considers it (a returned
frame is usually withheld, since callers can read any column). Not lifted: `DataFrame(...)`
constructors, functions with more than one `return`, and functions whose return annotation already
names a schema. Those, a call argument (`train(pd.DataFrame(...))`) and a list/dict element
(`frames.append(pd.read_csv(...))`) are not counted in `dataframes_total` at all. `explain` is what surfaces
that gap so you can see exactly which lines it applies to, rather than guessing from the
ratio alone.

When a tracked DataFrame stops carrying a known column set partway through a file,
`explain` also lists the statement responsible, under `tracking ended:`. `unresolved`
means the name still holds a DataFrame but its columns are no longer known (`df =
clean(df)` where `clean` reshapes its input, `df.some_op(inplace=True)`, `df.columns =
new_names`); `untracked` means the name no longer holds that frame, or the checker can
make no claim about it (a Series result, `del df`, `for df in ...`, `with ... as df`):

```
src/train.py
  12:5   pd.read_csv    COUNTED, typed (schema: inferred column set {order_id, amount} (defined at line 12))
  tracking ended:
    18:1   df               unresolved -- `.agg()` is not modelled, so the columns are unknown from here
    27:1   df               untracked -- reassigned to a Series or scalar via `.sum()`
```

For a DataFrame the checker recognized but could not resolve columns for,
`explain` also shows how the rest of its function (or module) uses it, under
`columns used downstream:`. Each named column that is read is listed; any other use is
labelled by whether it touches every column (`[touches every column]`, e.g.
`.to_dict()`, `.merge()`, `.head()`), touches none (`[touches no columns]`, e.g.
`.shape`, `.dtypes`), or isn't classified (no tag, e.g. passing the frame to a function).
A use inside an `if`/`for`/`while`/`with`/`try` is marked `(conditional)`:

```
src/train.py
  30:9   pd.DataFrame   COUNTED, untracked -- no static column info
  columns used downstream:
    30:1   df               'amount'
    30:1   df               'region' (conditional)
    30:1   df               `.to_dict()` [touches every column]
    30:1   df               passed to `clean()`
```

For a load whose SQL could not be followed to its text, `explain` says where the trace stopped,
under `why columns are unknown:`. A load through a repository the checker cannot read is listed
here though it is no `<module>.<load function>(...)` call:

```
src/load.py
  12:10  pd.read_sql      COUNTED, untracked -- no static column info
  why columns are unknown:
    12:5   df               SQL not followed: `query` is a parameter, or is bound by a loop, `with`, `:=` or unpacking (src/load.py:12)
```

Only a frame assigned at the top level of its function or module is scanned, and the
scan reads that one scope: a use inside a nested function, class, lambda or generator
expression is reported as a single unclassified use ("also mentioned inside a nested
function, class, lambda or generator expression") rather than followed. A list, set or dict
comprehension runs where it is written, so its uses are followed like the rest of the scope and
marked `(conditional)`.

`--output-format=json` nests the same information under `coverage.files[].calls[]`
(and `coverage.files[].tracking_ended[]`, `coverage.files[].columns_used[]`,
`coverage.files[].untracked_reasons[]`), each entry
carrying `counted`/`typed`/`schema` booleans and strings instead of prose:

```shell
typedframes check src/ --output-format=json --coverage-detail=explain
```

```json
{
  "coverage": {
    "files": [
      {
        "file": "train.py",
        "calls": [
          {
            "line": 12,
            "col": 5,
            "label": "pd.read_csv",
            "counted": true,
            "typed": true,
            "schema": "inferred column set {order_id, amount} (defined at line 12)",
            "context": "the direct value of a plain `x = ...` / `x: T = ...` assignment"
          }
        ]
      }
    ]
  }
}
```

### Behaviour notes

- **Separate from `--strict`.** `--strict` fails on errors (correctness); a coverage
  threshold fails on missing column information (completeness). They measure different
  things, and enabling one never implies the other.
- **Exit code `1`** on a failed threshold, the same code `--strict` uses for errors.
  (`2` stays reserved for usage errors, including an out-of-range `--coverage-fail-under`.)
- **Empty groups pass.** A group with no recognized DataFrames is 0/0 — nothing to
  measure, not a failure — matching how the summary line already reports an empty run.
- **Unresolved schemas never count toward the gate.** A DataFrame the checker recognizes
  but can't resolve to a concrete column list (see
  [Unresolved schemas](#unresolved-schemas-recognized-but-not-column-checked)) is treated
  the same as any other unresolved origin — there is no separate, more lenient reading.
- **`--no-info` doesn't hide failures.** That flag silences the informational coverage
  line; a failed gate is a result, so it is still reported.
- **Machine-readable output stays clean.** With `--output-format=json` the failure
  message goes to stderr so stdout remains a single valid JSON document; with
  `--output-format=github` it becomes a workflow error annotation.
- **Unusable config is reported, not ignored.** A malformed file or an out-of-range
  value warns on stderr and falls back to the default, on the grounds that a threshold
  you believe is enforced but isn't is worse than a noisy run.
- Percentages in failure messages are shown to one decimal place rather than rounded to
  a whole number, so a 99.6% run against `fail_under = 100.0` doesn't read as
  "100.0% is below the required 100.0%".

## Suggesting fixes (`suggest`)

For a DataFrame the checker can't resolve columns for, `typedframes suggest` works out
a fix from how the rest of its scope uses it, and shows it as a diff:

```shell
typedframes suggest src/
```

```
quiet-amber  /repo/etl.py:5:5  sales  columns ["amount", "region"]  [review]
  only 'amount', 'region' are read later (lines 6, 8)
  note: 'region' is only read conditionally (line 8); if the data lacks it, the selection would now fail

--- a/etl.py
+++ b/etl.py
@@ -2,7 +2,7 @@
 
 
 def revenue():
-    sales = pd.read_parquet("sales.parquet")
+    sales = pd.read_parquet("sales.parquet", columns=["amount", "region"])
     total = sales["amount"].sum()
     if total > 0:
         print(sales["region"])

Not suggested:
  tempo-cherry  /repo/etl.py:12:5  raw  can't see everything done with it: passed to `clean()`, an imported function the checker has no summary of (line 14)
  solid-triton  /repo/etl.py:18:5  d  can't see everything done with it: `.groupby()` (line 19)

1 suggestion (0 safe, 1 review), 2 withheld, in 1 file. Dry run: no files were changed.
```

A reason lists each use that blocks narrowing, up to four, then `, and N more`. A frame that is
written to column by column (`items["a"] = ...`, `items["b"] = ...`) is one site, withheld once under
the reason of the statement that made it.

When a fix adds `from typing import Final`, it goes where an import sorter (ruff's `I001`) puts it:
among the standard-library imports, ordered by module, or in a group of its own ahead of the
third-party imports when the file has no standard-library import. Before writing a file, the re-check
confirms that an ordered import block is still ordered, and withholds the file's suggestions if not.
A numeric class constant read through `self` (a smoothing factor, a threshold) raises no
`assumed-constant` notice and gets no `Final` suggestion: a subclass rebinding it changes no column
name, which is what the notice is about.

Each site has a two-word name (`quiet-amber`). It is derived from the file's path (relative to the
project root), the site's own statement and a count of identical statements earlier in the same file,
so it doesn't change when other code moves around it or when comments and spacing change. It does
change if the statement or the file's path changes, if an identical statement is added above it, and
once `--apply` has edited the statement (the name then no longer exists). The name also appears in
`--coverage-detail=explain`. Locations are full paths, as in
`check`'s output; diff headers are relative to the working
directory. The path defaults to the current directory.

By default `suggest` is a dry run: it prints diffs and never edits a file. It takes the same
project index as `check`, so it agrees with `check` about which DataFrames are untyped;
`--no-index` turns that off.

**Applying.** `--apply` writes every `safe` suggestion; `-i`/`--interactive` shows each one
(including `review` ones) and asks `y`/`n`/`a` (this and all remaining)/`q` (quit, change
nothing).

```shell
typedframes suggest src/ --apply
typedframes suggest src/ --interactive
typedframes suggest notebooks/ src/          # several paths, each on its own
```

`--only NAME` (repeatable) limits any of these to the named site. With `--apply` it applies that
site even if it is `review`-tier, since naming it is the choice; its notes are printed first. A name
that matches nothing exits 2; a name that still matches several sites lists them, and narrowing the
path to one file picks one; naming a site that has no suggestion exits 1 and says why. After editing
under the clean-tree guard, `suggest` prints how to review (`git diff`) and undo (`git restore`).

```shell
typedframes suggest src/ --apply --only quiet-amber
```

Edits are written only if they are safe to undo and verified first:

- the git work tree must have no uncommitted changes to tracked files (`--allow-dirty` skips
  this, and is needed outside a git repository);
- each file's edited source is parsed and re-checked in memory before anything is written; a
  file whose edit would not parse or would add errors is skipped, with the reason;
- accepted files are written together or not at all: a failed write restores every file, and a
  file that changed on disk since it was analysed is left alone;
- applying twice changes nothing the second time.

**What it suggests.** For an untyped frame, the columns the rest of its scope reads, added where
the frame is loaded. On a plain `read_csv` or `read_parquet` call that is a `usecols=` (pandas
`read_csv`) or `columns=` keyword, so the other columns are never read at all; this is only done
when the call's other options are harmless ones such as `sep` or `encoding` (a `parse_dates`, `names`
or `dtype` option could name a column outside the list; a pandas `dtype=` mapping never defines a frame's columns). Any other load gets a column selection on its
own line right after it: `df = df[["a", "b"]]` for pandas, `df = df.select("a", "b")` for polars. Either
way the checker then knows the frame's exact columns, so later typos are caught. A column the scope
assigns itself (`df["total"] = ...`) is not listed, since it isn't in the source data.

The origin can be anywhere in a function, a method, or a module-level `if`/`with`/`try`/`match`
block; what runs after it in the enclosing blocks is scanned too, including `except` and
`finally` handlers. An origin inside a loop is withheld (the frame can be read on a later
pass before it is reassigned).

*Which library.* The selection is spelled differently for pandas and polars, so the library
is taken from, in order: the variable's own annotation; the producing method (`.to_df()`,
`.fetch_pandas_all()`, `.toPandas()` mean pandas, `.pl()` polars); the module or imported
name the expression starts from (`import pandas as p`, `from polars import read_parquet`;
connectorx's `return_type=`); the return annotation of a function it calls, in this file or
another (`def load() -> pl.DataFrame`). Anything else is withheld.

*Helpers.* Passing the frame to a function is not an unknown use when that function's use of
the parameter is known: every use is a read of a named column, or a further call that is.
Those columns are counted. Returning the frame, calling a method on it that may use every
column, storing it, or recursion all leave the call unknown. This works for functions of the
same file, for methods called as `self.method(df)` (when the name is defined by one class in the
file and the method is not decorated), and for functions imported from other project files
(summaries are stored in the index); `module.func(df)` calls are not followed yet.

*Returned frames.* Returning the frame is also not an unknown use when the function is a
project function whose every call is an `x = name(...)` assignment, in functions, methods or
module code outside loops, where `x` is only used to read named columns. The checker then takes
the union of those reads as what the frame needs. Calls match by bare name, so a call to an
unrelated function of the same name only adds columns. A single call that does anything else
with the result (returns it, passes it on, iterates it, calls a method that may use every column),
a function that is passed around as a value or decorated, or a function nothing in the project calls
leaves it withheld, and the reason says which (`returned, nothing in the scanned project calls the
function`). This needs the whole-project index: suggesting for a single file, or with
`--no-index`, never sees callers. A frame returned inside a tuple (`return df, label`) is
withheld as `returned in a tuple`, since callers unpack it. Callers outside the project (tests excluded from the scan,
notebooks, other repositories) and dynamic calls can't be seen, so these suggestions are `review`.

Narrowing is only safe when every use of the frame is visible and is a read of a named
column, so a site is **withheld** (and listed under `Not suggested:` with the reason) when:

- the frame is passed to a function that can't be followed (the reason says what kind of callee it
  is: a function in this file, an imported function the checker has no summary of, a function of an
  imported module, a method of another object, or a name the file never defines or imports),
  returned (see above), stored in an attribute or
  container, iterated over, or used through anything other than `df["col"]` / `df[["a", "b"]]`,
  including methods like `.groupby(some_variable)` or `.drop(labels)`, which can
  use columns by string argument or use every column (`len(df)`, `.index` and `.empty` are
  fine, provided `len` is really the builtin). A new frame made with a method that takes no
  column argument (`df.copy()`, `df.head(5)`, `df.sort_index()`) or by
  `assign`/`with_columns` with readable output names is followed: its column reads count as
  reads of the original. So are `df.groupby("k")["col"]`, `df.groupby("k").agg(out=("col", "fn"))`
  (the keys and the aggregated columns are read), `df.rename(columns={"old": "new"})` (`old` is read;
  `new` is the frame's own), `df.drop(columns=[...])`, and the row operations
  `drop_duplicates(subset=…)`, `dropna(subset=…)`, `sort_values(…)` and polars
  `unique`/`drop_nulls`/`sort` (their key columns are read), all with literal arguments. A row filter
  keeps every column and is followed too: `df[mask]`, `df.loc[mask]` or a row slice (`df[:10]`), where
  the mask is built from the frame's own columns (`df["a"] > 0`, `~df["a"].isin(keep)`,
  `df["a"].notna() & df["b"].str.startswith("x")`; the mask's columns are read), and so is
  `.reset_index(drop=True)`. `df.loc[mask, "b"]`, `df.loc[:, ["b", "c"]]` and `df[mask]["b"]` read
  the mask's columns and the selected ones. Without a
  literal `subset=`, `drop_duplicates()`, `duplicated()`, `dropna()` and polars `unique()`/
  `drop_nulls()` compare every column, so narrowing would change which rows survive: the site is
  withheld. A bare
  `df.groupby("k").sum()` reads every column and still withholds the site;
- `.columns`, `.shape`, `.dtypes` or `.size` feeds other code (`n = df.shape[1]`), since narrowing
  changes their value. Printed or shown on their own (`print(df.shape)`, a bare `df.head()`) they
  only ask for review, and the suggestion says the output will show the selected columns;
- the frame is used inside a test function (`test_*`), which should see the whole frame;
- a nested function, class, lambda or generator expression also mentions the frame (a list, set or
  dict comprehension is followed like the rest of the scope);
- the name, or a name it was assigned to, is declared `global` or `nonlocal`, or
  `eval`/`exec`/`locals`/`globals`/`vars` is called after the load;
- the load isn't recognisably pandas or polars (a frame built from another local, such as
  `out = df.rename(...)` or `out = df[mask]`, takes that local's library when every earlier assignment
  to it agrees; a method called on a local or parameter is read
  from its return annotation only when the local is built as `svc = Class(...)`, or the parameter
  is annotated `Class`, the name is never rebound (by assignment, `:=`, `for`, `with`, `except`,
  `match`, `import`, `global` or `nonlocal`), and the class in this file annotates the method
  `-> pd.DataFrame` or `-> pl.DataFrame` without being `async`, decorated (other than
  `@staticmethod`/`@classmethod`) or overridden differently by a subclass), the assignment shares a line with other code,
  it is a class attribute, or it is already followed by a column selection.

**`safe` and `review`.** A suggestion is `safe` when nothing about it depends on code
the scan can't see. It is `review` when it is probably right but a person should look:
a column that is only read under a condition (the selection fails if the data lacks it), a frame
that is printed with `print()`/`display()` (the output will show only the selected columns), a
pandas frame that later has columns assigned into it (older pandas can raise
`SettingWithCopyWarning` on a selection), a module-level variable (another module may
import it and read other columns), a read inside a `self.method()` (a subclass in another file could
override it), or a returned frame narrowed to what its callers read (callers outside the project can't
be seen). Each reason is printed as a `note:`.

Only `.py` files are covered; passing a notebook is an error.

## Reporting a problem (`report`)

If `check` or `suggest` gets a site wrong and the code can't be shared, `typedframes report` builds
an issue body from the site's two-word name (the one `suggest` prints next to it):

```shell
typedframes report quiet-amber src/
```

To report every untyped site at once, use `--all` with a path instead of a name:

```shell
typedframes report --all src/
```

Given a path without `--all` (`typedframes report src`), `report` finds no site of that name and
points to `report --all src`.

Sites the checker decided about for the same reason are grouped, each group showing its sites by name
and the smallest example. `--outcome suggested|withheld` keeps one kind of decision, `--outcome untracked`
lists instead the frames used like a DataFrame (a column read, or a pandas or polars method) that
come from a call the checker doesn't treat as a DataFrame source, so they are in no other report;
it can include a call that merely shares a method name with pandas or polars, and leaves out a
plain `Class(...)` construction. `--outcome` needs `--all`, and a name from that list works with
`typedframes report NAME` too. `--format json`
prints the groups as JSON, `--format compact` prints a few lines per group so the report fits in a
phone screenshot, and `--output-dir DIR` writes one bug-report body per group instead of
printing.

It prints Markdown with the typedframes, Python and OS versions, what the checker decided about the
site (names and numbers masked), and a redacted copy of the code around it. **Redacted is not
anonymous**: read the whole body before posting it, and don't use it on code you aren't allowed to
share. The body starts with a reminder to do so.

*Replaced:* variables become `v1`, `v2`, functions `f1` (a test function keeps its prefix, `test_f1`,
since that is what makes it a test), classes `C1`, attributes `a1`, and string literals `c1`, `c2`;
every number except 0 and 1 becomes a placeholder; comments and docstrings are dropped; imports other
than pandas, polars, numpy, typing and typedframes are renamed (`from m1 import f2`) and kept only for
the names the code uses. In what the checker decided, a list of masked column names is shown as their
count ("only 3 columns are read later"), and code is masked name by name under the same rules
(`` `v6.merge()` `` becomes `` `_.merge()` ``).

*Kept as written:* the names Python itself defines, `pd`, `pl` and `np`, and the public names of the
numpy, pandas and polars versions installed when the list was generated (`rust/crates/domain/src/library_names.txt`,
regenerated with `inv names`). A library name stays only after a dot (`np.percentile`, `.groupby`) or as
a call keyword (`.fillna(value=...)`); a bare name stays only if a kept import brought it in
(`from pandas import DataFrame`). Names you define (`def`, `class`) and bare variables are always
renamed, even when they share a name with the library, so a variable called `value` or `schema`, a
function called `rows` or a class called `Config` is renamed. An attribute or keyword of yours that happens to be a public library name, for
example `.count` or `label=`, is kept. Option strings such as
`how="left"` are kept when they are the value of an option keyword, and so is the structure of the
code: its branches, the order of operations and the number of columns. Structure alone can say
something about what the code does.

The snippet starts from the enclosing function or class member, the same-file functions it calls,
and, for a call to a function imported from another file whose return type the project index knew, a
signature-only stand-in. When the stand-ins change the decision (a frame passed into such a function,
which the stand-in makes a function of this file), the snippet is built again with the renamed imports
instead. It is then cut down to the code the decision rests on: statements and
parameters whose removal leaves the site classified the same way are dropped, and imports are
dropped only when nothing left uses them. Before printing it, `report` runs the checker on the
snippet and prints it only if the site is classified exactly as the original was (apart from how
many further uses a reason lists); otherwise the report says so and gives no code. It does the same
when the code that decides the verdict is still over 150 lines, or contains anything the redactor
doesn't recognise. `report` only prints: it makes no network connection, and the only thing it writes is the index
cache, which `--no-cache` skips. A name shared by identical statements in several files lists them; narrow the path to one
file. Notebooks aren't covered.

## Index cache and parallelism

Files are indexed and checked in parallel, one worker per core (up to 16). Set `TYPEDFRAMES_JOBS=1` to run on a single thread, or
a number to cap the workers.

The checker allocates a lot of small objects, so it uses jemalloc (mimalloc on Windows, the platform allocator on targets
jemalloc does not build for), the same split ruff uses. jemalloc is built with few arenas and no lingering free memory
(`narenas:4,dirty_decay_ms:0,muzzy_decay_ms:0`), which keeps peak memory about 11 MB lower than jemalloc's defaults at the
same speed. Peak memory on a 494-file project is about 36 MB.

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

## Call-site argument tracing (Feast `features=`)

Some functions take their column-determining argument as a *parameter* rather than a
literal — a Feast retrieval wrapper's `features: list[str]`, say — so nothing about the
function's own body can resolve it. typedframes traces a **literal** argument from each
call site back through the parameter, resolving and validating that call independently:

```python
# feast_helpers.py
def load_feature(store, entity_df, feature_names: list[str]):
    df = store.get_historical_features(entity_df=entity_df, features=feature_names).to_df()
    print(df["conv_rate"])  # valid for SOME callers, not others -- see below
```

```python
# pipeline.py
from feast_helpers import load_feature

load_feature(store, entity_df, ["driver_stats:conv_rate"])  # ✓ OK -- resolved cleanly here
load_feature(store, entity_df, ["driver_stats:acc_rate"])  # ✗ unknown-column, reported HERE
```

Both calls run the exact same `print(df["conv_rate"])` line inside `load_feature` — but
each call site is checked **independently**, using whatever literal *that* caller
passed. The diagnostic for the second call is attributed to the call site itself
(`pipeline.py`, not `feast_helpers.py`), which is what makes this possible without one
caller's outcome interfering with another's: `load_feature`'s own body is a single,
caller-independent AST location, so it can only ever be validated once — the
per-caller variation lives entirely in *which literal each call site actually passed*.

A call site passing a non-literal (a variable, a dynamically-built list) doesn't fall
back to a generic warning inside `load_feature` either — it gets its **own**
`untracked-dataframe` warning, attributed to that call site:

```python
dynamic_names = compute_features_somehow()
load_feature(store, entity_df, dynamic_names)  # ⚠ untracked-dataframe, reported HERE
```

The function itself is exactly as resolvable as any other call-site-governed
function — the ambiguity genuinely originates at whichever call site couldn't produce
a literal, not inside a callee whose own shape is perfectly fine in the abstract. The
callee's own generic line is only ever left in place as the sole diagnostic when *no*
call site anywhere in the project is ever traced back to it at all (e.g. the function
is only reached through fully dynamic dispatch) — there the checker still keeps saying
"columns unknown" rather than silently reporting nothing, since there's nowhere else
to put it.

The literal doesn't have to be written out at the call site itself, either:

```python
def get_conv_rate_features():  # zero-arg, returns the literal directly
    return ["driver_stats:conv_rate"]


def get_conv_rate_features_via():  # zero-arg, just forwards to the one above
    return get_conv_rate_features()


load_feature(store, entity_df, get_conv_rate_features_via())  # ✓ OK -- resolved through 2 hops
```

A call site can pass a call to a helper instead of a literal, and that helper's own
`return` is followed — through as many further hops as needed — until a literal is
found (or a cycle, or any other shape this checker declines to guess at, is hit;
recursion is protected against, the same way the existing `requires`/delegate-graph
resolution already guards against a self-referential contract). This isn't limited to
zero-arg forwarding, either — a **literal argument** passed to the helper is
substituted for the helper's own parameter and carried into its return expression:

```python
def get_features(prefix: str):  # takes a real argument
    return [f"{prefix}:conv_rate"]  # builds its return value with an f-string


load_feature(store, entity_df, get_features("driver_stats"))  # ✓ OK -- "driver_stats"
#    substituted for
#    `prefix`, f-string
#    evaluated with it
```

The literal has to actually reach the helper as a literal, though — a call site
passing a *variable* (even one that happens to hold the same string at runtime, like a
value read from an environment variable or config) gives the tracer nothing to
substitute, and the chain stops being traceable there. Only a single positional
argument's worth of substitution is supported per hop (no keyword arguments, no
`*args`/defaults/arity mismatches), the helper's return expression has to be its
*first* `return` (an f-string, a plain string, a list literal built from those, or
another traceable call), and an f-string's interpolations have to be a bare parameter
name with no conversion (`!r`) or format spec (`:>10`). Anything outside that shape —
computing the return value with real logic, multiple statements' worth of
transformation, a helper that takes more than the literal argument itself — isn't
followed, matching this checker's general preference for explicit-shape recognition
over attempting to evaluate arbitrary code.

Deliberately narrow scope otherwise, matching every other heuristic in this checker:
only Feast's chained form (`store.get_historical_features(..., features=<param>).to_df()`)
as a direct statement in the function's own top-level body is recognized, and only call
sites reachable at module level (or nested in `if`/`for`/`while`/`with`, not buried
inside another function) are traced. SQL-text-argument governance (a parameter feeding
`pd.read_sql(<param>, conn)`) isn't covered by this yet.

## SQL and warehouse column inference

Loads from a database or warehouse infer columns from the query's `SELECT` list rather
than a `usecols=`/`columns=` kwarg:

```python
df = pd.read_sql("SELECT order_id, amount FROM orders", conn)
print(df["order_id"])  # OK
print(df["revenue"])  # unknown-column: not in {order_id, amount}
```

The query text is also traced back through a variable assigned exactly once
(`QUERY = "SELECT ..."`, used later — a variable assigned more than once anywhere in
the file is left unresolved, since the checker can't know which assignment was in
effect at the call site) and through a `.sql` file
(`Path("query.sql").read_text()`, project-root-relative only), and through a query accessor:
`query.inference`, where `query` is imported from a module whose folder holds `inference.sql`.
More generally, the query is followed through the project code that reads it: constants, loader
functions, folder scans, query objects, enums and jinja templates, across imports, functions and
object fields (see [`docs/api/cli.md`](api/cli.md#sql-and-warehouse-column-inference)).
That also works when the reference is handed to a call already known to return a frame, such as
an injected repository's `repo.get(query.inference)` declared `-> pd.DataFrame`, and to a method of
a class the checker cannot read (see
[`docs/api/cli.md`](api/cli.md#sql-and-warehouse-column-inference)); template
placeholders (`{{ x }}`, `{% ... %}`, `${x}`, `{x}`, `%(x)s`) are neutralised before parsing, and a
`SELECT` list that depends on one, or a template whose rendering may change its columns (a tag in
the list, a placeholder in a comment, `{% extends %}`), is left unresolved. SQLAlchemy's `text(...)`
and Core `select(Model.col1, Model.col2, ...)` (against a declarative model's columns)
are both recognized too, as are several connector-specific shapes — see
[`docs/api/cli.md`](api/cli.md#sql-and-warehouse-column-inference) for the full list.

An f-string or otherwise dynamically-built query is deliberately left unresolved — the
checker has no taint analysis to tell a safe interpolation from a real SQL-injection
risk, so it falls through to `untracked-dataframe` rather than guessing (or warning
about something it can't actually verify). The warning says where the trace stopped:
`` `query` is a parameter, or is bound by a loop, `with`, `:=` or unpacking (app/load.py:12) ``.

Set the target engine's identifier case-folding behavior via `sql_dialect` in
`pyproject.toml` — e.g. Snowflake genuinely upper-cases unquoted identifiers, so
`SELECT order_id FROM orders` really does return a column named `ORDER_ID`, and
`df["order_id"]` against it is a real bug worth catching, not a false positive to
suppress:

```toml
[tool.typedframes]
sql_dialect = "snowflake"
```

Full worked examples for eleven connectors — Snowflake, BigQuery, Athena, Redshift,
Databricks, PySpark, DuckDB, connectorx, SQLAlchemy, Feast, and Azure Synapse/Fabric —
live under `examples/sql_connectors/` in the repo.

## Pandera integration

A pandera `DataFrameModel` works as a schema wherever typedframes reads one: in an annotation
(`DataFrame[Members]`) and in `Members.validate(df)`, whose result has the model's columns. So
does a `pa.DataFrameSchema({"member_id": pa.Column(str), ...})` assigned at module level with
literal column keys, through `MEMBERS.validate(df)`, in its own file or imported from another.

As in pandera, only `strict=True` or `strict="filter"` (in the model's `Config`, inherited from a
base model, or passed to `DataFrameSchema`) rules out columns the schema doesn't declare: reading
one is then an `unknown-column` error. Otherwise the frame may hold other columns, so reading one is
allowed, and a near miss of a declared name raises the warning `likely-column-typo`. A field's
`alias=` is its column's name, and with `regex=True` any column the pattern matches is declared.

When `df`'s columns are known (from a query's `SELECT` list, say), `Members.validate(df)` keeps
them: the result has `df`'s columns, or with `strict="filter"` only those the model declares, and
the model's declared columns, which `add_missing_columns` may add. With `strict=True`, a column of
`df` the model does not declare is `extra-column`, as pandera rejects the frame.

`suggest` counts a validation as reading the schema's
columns; its suggestion is `review`, since a `strict=True` schema would no longer see the extra
columns it rejects.

Convert a `BaseSchema` to a Pandera schema for runtime value validation:

```python
from typedframes.pandera import to_pandera_schema

pandera_schema = to_pandera_schema(OrderSchema)
validated_df = pandera_schema.validate(pd.read_csv("orders.csv"))
```

typedframes catches **column errors at lint time**; Pandera validates **data values at
runtime**. Use them together for complete coverage.
