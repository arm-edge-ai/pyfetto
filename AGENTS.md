# pyfetto

Agent-facing guidance. This file extends `README.md` and the tooling manifests — it does not restate them. If a pointer below is stale, fix the source file rather than duplicating its content here.

## Canonical sources

- `README.md` — prerequisites, installation, library/CLI usage, graph gallery, plugin overview.
- `README.md` [Scope and contributions](README.md#scope-and-contributions) — repository-wide contribution boundaries.
- `README.md` [Plugins](README.md#plugins) — plugin installation and runtime contract.
- `template.ipynb` — canonical end-to-end walkthrough (device config, queries, graphs, CLI).
- `tests/README.md` — testing guide, flags, visual regression, integration/Docker setup.
- `pyproject.toml` — pinned Python version, dependencies, lint/type config.
- `.env.example` — optional environment variables (trace processor, visual diff, OpenAI).

## Repo layout (non-obvious bits only)

- `pyfetto/perfetto_parser/` — query builders, trace-processing logic, complex analysis, CLI registry.
- `pyfetto/graphs/` — plotting and styling; must stay separate from trace-processing code.
- `plugins/` — ignored local installation directory; implementations are maintained separately. The core repo must still work when this directory is absent. See the plugin contract and testing guide for discovery paths.
- `conftest.py` — pytest flags and shared wiring; consult before adding new test markers.

## Code conventions

- British English for prose, comments, docstrings, and user-facing text.
- Comments explain rationale or non-obvious logic only. Do not narrate the next line.
- Use explicit unit suffixes in new internal names and DataFrame columns: `*_ns`, `*_khz`, `*_w`, `*_uws`.
- Keep native units through the internal pipeline; convert to display units only at the graph/output boundary, unless a function documents otherwise.
- Prefer `dur_*` for duration values and columns. Do not introduce `duration_*` aliases solely for call-site readability.
- Prefer named arguments for non-trivial calls; give explicit defaults to optional parameters.
- Prefer returning a single `DataFrame` for new analysis surfaces over `dict[str, DataFrame]` unless there is a strong reason.
- Do not rename established public APIs opportunistically. Only do so when the task explicitly covers the migration and its ripple effects.
- Follow the surrounding module's style (pandas-heavy vs numpy-optimised). Do not mix styles inside one code path.

## Architectural invariants

- Query SQL lives in `query_bank.py` as module-level strings or typed query-builder functions.
- Complex analysis functions are exposed to the CLI via `@cli_function` in `cli_registry.py`.
- Graph functions receive prepared DataFrames; do not mix query logic into plotting code.

## Testing guidance

See [`tests/README.md`](tests/README.md) for the unit/integration/visual/diff taxonomy, the `--run-diff` two-pass workflow, and the `monkeypatch`-based mocking pattern.

- Before running integration tests that use the CLI backend, set `TRACE_PROCESSOR_SHELL` for your local environment. `conftest.py` calls `load_dotenv()`, so adding the var to `.env` is enough — no shell export needed (see `.env.example`).
- After completing a change set, run both integration paths locally: `uv run pytest --run-integration` and `uv run pytest --run-integration --backend api`.
- For worktree-based merge request validation, generate the `main` visual baseline in the baseline worktree with `uv run pytest --run-visual`, then run `uv run pytest --run-diff` in the feature-branch worktree. Fresh worktrees need symlinks back to the source repo for `.env`, `.venv`, and `tests/traces/`; `tests/graph_output/` must be **shared** between baseline and feature worktrees (symlink the feature worktree's `tests/graph_output` to the baseline's), so `--run-diff` finds `tests/graph_output/main/` from the feature side.
- If you change test flags, graph outputs, or setup assumptions, update [`tests/README.md`](tests/README.md) to match.

## CI notes

Use the local commands in [`tests/README.md`](tests/README.md) as the test contract. Optional test overlays must preserve the same flags, parameterised cases and CLI/API backend coverage.
