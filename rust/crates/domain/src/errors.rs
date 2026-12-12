//! Diagnostic types, per-file coverage stats, and inline suppression handling.
//!
//! Lines containing `# typedframes: ignore` suppress all diagnostics on that line;
//! `# typedframes: ignore[code1, code2]` suppresses only the listed codes. See
//! [`is_line_ignored_in`], which is applied as a post-processing filter after all
//! diagnostics have been collected.

use serde::{Deserialize, Serialize};

// ──────────────────────────────────────────────────────────────────────────────
// Diagnostic codes
// ──────────────────────────────────────────────────────────────────────────────

pub(crate) const CODE_UNKNOWN_COLUMN: &str = "unknown-column";
pub(crate) const CODE_RESERVED_NAME: &str = "reserved-name";
pub(crate) const CODE_UNTRACKED_DATAFRAME: &str = "untracked-dataframe";
pub(crate) const CODE_ASSUMED_CONSTANT: &str = "assumed-constant";
pub(crate) const CODE_DROPPED_UNKNOWN_COLUMN: &str = "dropped-unknown-column";
pub(crate) const CODE_MISSING_COLUMN: &str = "missing-column";
// A recognized DataFrame with no resolvable column list (unresolved entity_df in
// a Feast retrieval, a bare `-> pd.DataFrame` return with no attached Schema).
// Unlike CODE_UNKNOWN_COLUMN, there's no schema to check against, so access is
// unverifiable rather than definitely wrong. Raised at every access site, since
// the unresolved state propagates through returns, reassignment, and merge/concat.
pub(crate) const CODE_UNVERIFIABLE_COLUMN: &str = "unverifiable-column";
// A frame annotated with a schema the checker could not resolve to a class with columns, so
// nothing on it is checked. Counted apart from typed frames instead of passing as 100%.
pub(crate) const CODE_UNRESOLVED_SCHEMA: &str = "unresolved-schema";
// A column read on a frame whose other columns are unknown, before the only statement that
// gives the frame that column. A warning: the data may already carry it.
pub(crate) const CODE_READ_BEFORE_ASSIGNMENT: &str = "column-read-before-assignment";
// A column read once on a frame whose columns are unknown, named nowhere else in the file,
// and one slip away from exactly one name the code does mention. A warning: it is a guess.
pub(crate) const CODE_LIKELY_TYPO: &str = "likely-column-typo";
// polars raises on two outputs of one call with the same name; named as pyrefly names it.
pub(crate) const CODE_DUPLICATE_COLUMN: &str = "duplicate-column";
// A literal constructor polars' strict inference rejects, and (with dtypes) a frame whose known
// column dtype differs from the one a schema declares. Named as pyrefly names it.
pub(crate) const CODE_COLUMN_TYPE_MISMATCH: &str = "column-type-mismatch";
// A frame matched exactly against a schema in pyrefly's own form (no trailing `...`) that has a
// column the schema does not declare, or the declared columns in another order.
pub(crate) const CODE_EXTRA_COLUMN: &str = "extra-column";
// Literal list columns of different lengths in one polars constructor.
pub(crate) const CODE_COLUMN_LENGTH_MISMATCH: &str = "column-length-mismatch";
pub(crate) const CODE_COLUMN_ORDER_MISMATCH: &str = "column-order-mismatch";
pub(crate) const CODE_MISSING_ATTRIBUTE: &str = "missing-attribute";

/// Whether the source line at `line` (1-indexed) of `lines` carries a
/// `# typedframes: ignore` or `# typedframes: ignore[code]` comment.
pub(crate) fn is_line_ignored_in(lines: &[&str], line: usize, code: &str) -> bool {
    if line == 0 || line > lines.len() {
        return false;
    }
    let line_text = lines[line - 1];
    let marker = "# typedframes: ignore";
    if let Some(pos) = line_text.find(marker) {
        let after = &line_text[pos + marker.len()..];
        // Bare ignore — suppress everything on this line
        if after.trim_start().is_empty() || after.starts_with(char::is_whitespace) {
            return true;
        }
        // Code-specific ignore: # typedframes: ignore[code1, code2]
        if after.starts_with('[') {
            if let Some(end) = after.find(']') {
                let codes: Vec<&str> = after[1..end].split(',').map(str::trim).collect();
                return codes.contains(&code);
            }
        }
    }
    false
}

/// Coverage stats for a single checked file: how many DataFrame origins the
/// linter recognized (`dataframes_total`) and how many of those resolved to a
/// known column set (`dataframes_typed`). This is informational — a low ratio
/// means the check had little to validate, not that the file has fewer
/// problems. See [`crate::linter::Linter`] for exactly what is counted.
///
/// An origin with no resolvable column list (see `CODE_UNVERIFIABLE_COLUMN`) does
/// NOT count toward `dataframes_typed` — it falls into `untyped_sites` like any
/// other unresolved DataFrame.
#[derive(Debug, Serialize, Default)]
pub struct FileStats {
    pub dataframes_total: usize,
    pub dataframes_typed: usize,
    /// Frames annotated with a schema that did not resolve; a subset of the untyped ones.
    pub dataframes_unresolved: usize,
    pub untyped_sites: Vec<UntypedSite>,
    pub typed_sites: Vec<TypedSite>,
    /// Every `<load module>.<load function>(...)`-shaped call found anywhere in the
    /// file by an unconditional, position-independent scan (see
    /// `linter::LoadCallSiteCollector`) -- populated regardless of whether the site
    /// was actually recognized as an origin by the targeted (`Assign`/`AnnAssign`-only)
    /// counting logic. Powers `--coverage-detail=explain`: cross-referencing this list
    /// against `typed_sites`/`untyped_sites` by line is what tells a reader whether a
    /// given call was counted at all, not just whether it was typed.
    pub all_dataframe_calls: Vec<DataFrameCallSite>,
    /// Every place a tracked frame stopped carrying its column set -- see [`LegEvent`].
    pub leg_events: Vec<LegEvent>,
    /// Downstream column usage observed for an `untyped_sites` entry -- see
    /// [`UntypedSiteUsage`]. One entry per site that had SOME usage to report; a site
    /// this pass didn't attempt (its origin is nested inside control flow) or found
    /// nothing downstream for has none here at all.
    pub untyped_site_usage: Vec<UntypedSiteUsage>,
}

/// One DataFrame origin the linter recognized but could not resolve columns for.
///
/// The exact counterpart of `dataframes_total - dataframes_typed`: every origin
/// that bumps the denominator without bumping the numerator records a site here,
/// so `--coverage-detail=term-missing` can point at the specific assignments that
/// cost coverage rather than only reporting a ratio. Deliberately NOT derived from
/// `untracked-dataframe` diagnostics, which don't reconcile: some are retracted
/// once a call site resolves the columns cross-file (see the retraction logic in
/// `check_file`), and `[tool.typedframes] warnings = false` suppresses them
/// entirely, while coverage is counted regardless.
///
/// Line and column are 1-indexed, matching [`LintError`].
#[derive(Debug, Serialize)]
pub struct UntypedSite {
    pub line: usize,
    pub col: usize,
    /// The assigned variable name where one was available, else a generic stand-in.
    pub var: String,
    /// A stable two-word name for the site (see `phrase`); empty until assigned.
    pub phrase: String,
    /// Why the site's columns are unknown, where the checker can say.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Downstream usage the checker observed for one [`UntypedSite`] -- what a schema for
/// it would need to cover, going by how the rest of its own scope actually uses it.
/// See `column_usage`'s module doc comment for the top-level-of-scope-only scope
/// limit this is subject to, and `column_consuming_methods` for how an `OtherUse`'s
/// `consumes` verdict is decided. Line and column match the `UntypedSite` this
/// belongs to, matched by callers via that pair rather than nested inside
/// `UntypedSite` itself, since most sites have no usage to report at all.
#[derive(Debug, Serialize)]
pub struct UntypedSiteUsage {
    pub line: usize,
    pub col: usize,
    pub var: String,
    pub accesses: Vec<crate::column_usage::ColumnAccess>,
    pub other_uses: Vec<crate::column_usage::OtherUse>,
}

/// A recognized DataFrame origin that DID resolve to a concrete column set --
/// the `dataframes_typed` counterpart of [`UntypedSite`]. Line and column are
/// 1-indexed, matching [`LintError`].
#[derive(Debug, Serialize)]
pub struct TypedSite {
    pub line: usize,
    pub col: usize,
    /// The assigned variable name where one was available, else a generic stand-in.
    pub var: String,
    /// A human-readable rendering of the resolved schema, from
    /// `Linter::schema_display`: the schema's class name and column set for a named
    /// `BaseSchema`, or `inferred column set {...}` (plus an origin, where known)
    /// for one inferred from `usecols=`/a dict literal/etc.
    pub schema: String,
}

/// A statement after which a tracked DataFrame no longer has a column set the checker
/// can vouch for. Powers `--coverage-detail=explain`'s "tracking ended" listing, so a
/// run can say exactly which line lost a frame and why.
///
/// `outcome` is `"unresolved"` (the frame is still a DataFrame, but its columns are
/// unknown from here) or `"untracked"` (the name no longer holds that frame, or the
/// checker can make no claim about it). Line and column are 1-indexed, matching
/// [`LintError`].
#[derive(Debug, Serialize)]
pub struct LegEvent {
    pub line: usize,
    pub col: usize,
    pub var: String,
    pub outcome: String,
    pub reason: String,
}

/// One `<load module>.<load function>(...)`-shaped call site found anywhere in a
/// file by [`crate::linter::LoadCallSiteCollector`]'s unconditional scan -- see
/// [`FileStats::all_dataframe_calls`]. Line and column are 1-indexed and point at
/// the call expression itself (e.g. the `pd` in `pd.DataFrame(...)`), NOT at an
/// enclosing assignment statement the way [`UntypedSite`]/[`TypedSite`] do -- the two
/// coordinate systems are cross-referenced by LINE only (see
/// `--coverage-detail=explain` in the CLI), not by column.
#[derive(Debug, Serialize)]
pub struct DataFrameCallSite {
    pub line: usize,
    pub col: usize,
    /// E.g. `"pd.DataFrame"`, `"pl.read_csv"`.
    pub label: String,
    /// Human-readable description of the syntactic position this call was found in
    /// (direct assignment, return value, call argument, collection element, ...) --
    /// see `linter::CallContext::describe`.
    pub context: String,
}

/// The JSON payload returned by the `check_file` entry point: the diagnostics plus
/// coverage stats.
#[derive(Debug, Serialize)]
pub struct CheckFileResult {
    pub errors: Vec<LintError>,
    pub stats: FileStats,
}

/// A single diagnostic produced by the linter.
///
/// Serialises to JSON for the Python API and to the text/GitHub formats in the CLI.
/// Line and column numbers are 1-indexed to match editor conventions and the output
/// of `ruff_source_file::SourceCode::line_column` via `OneIndexed::get()`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LintError {
    /// 1-indexed source line.
    pub line: usize,
    /// 1-indexed source column.
    pub col: usize,
    /// Diagnostic code, e.g. `"unknown-column"`.  See the `CODE_*` constants.
    pub code: String,
    /// Human-readable description, optionally including a typo suggestion.
    pub message: String,
    /// `"error"` or `"warning"`.
    pub severity: String,
}
