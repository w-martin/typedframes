# Instructions

## Package Structure

- Import pattern: `from typedframes import BaseSchema, Column`, then annotate native
  DataFrames with `Annotated[pd.DataFrame, Schema]` / `Annotated[pl.DataFrame, Schema]`

## Code Style
- Custom exceptions with descriptive messages

## Lint Ignore Policy
- Never add ignore rules without user approval
- Never skip bandit rules
- Exceptions must be general patterns, not case-by-case

## Commands

- `uv run inv build` - Build Rust checker in `rust/` (if source changed)
- `uv run inv test` - Tests with coverage (auto-builds)
- `uv run inv lint` - All linters
- `uv run inv all` - Full check suite
- In `tasks.py`, don't prefix commands with `uv run` — invoke already runs inside the uv environment

## Git Policy

- Never run git commands (commit, stash, push, checkout, etc.) without explicit user request

## Documentation Policy
- Never add future work, roadmap items, or collaboration suggestions without user approval
- Never add "Contributing" sections or invitations for external contributions
- Check with user before suggesting any planned features or improvements
- After changing what typedframes can do (a new or removed check, diagnostic, CLI flag, backend or
  inference source), update README.md in the same change, so it describes shipped behaviour only
- After changing the comparison or a competitor tool (a version bump in `uv.lock`, a new tool, or a
  change in what a tool checks), update the README's Comparison section (feature matrix, tool
  descriptions, type checkers, "When to Use What") and re-run
  `uv run python benchmarks/benchmark_checkers.py --update-readme` in the same change; verify each
  competitor claim by running the tool, not from memory
