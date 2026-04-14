# pyfetto

Agent-facing guidance. This file extends `README.md` and the tooling manifests — it does not restate them. If a pointer below is stale, fix the source file rather than duplicating its content here.

## Canonical sources

- `README.md` — prerequisites, installation, library/CLI usage, graph gallery, plugin overview.
- `template.ipynb` — canonical end-to-end walkthrough (device config, queries, graphs, CLI).
- `tests/README.md` — testing guide, flags, visual regression, integration/Docker setup.
- `pyproject.toml` — pinned Python version, dependencies, lint/type config.
- `Jenkinsfile` — canonical CI stages and command lines.
- `.env.example` — required environment variables (Artifactory, visual diff, OpenAI).

## Specs

- Specs do not live in this repo. Look in `~/src/obsidian/projects/specs/` for `pyfetto-*.md` matching the branch or ticket before starting work.
- Do not create spec files inside this repo.

## Repo layout (non-obvious bits only)

- `pyfetto/perfetto_parser/` — query builders, trace-processing logic, complex analysis, CLI registry.
- `pyfetto/graphs/` — plotting and styling; must stay separate from trace-processing code.
- `plugins/` — optional, runtime-discovered. The core repo must still work when this directory is absent. Plugin tests auto-discover from `plugins/*/tests/`.
- `conftest.py` — pytest flags and shared wiring; consult before adding new test markers.

## Code conventions

- British English for prose, comments, docstrings, and user-facing text.
- Comments explain rationale or non-obvious logic only. Do not narrate the next line.
- Use explicit unit suffixes in new internal names and DataFrame columns: `*_ns`, `*_khz`, `*_w`, `*_uws`.
- Keep native units through the internal pipeline; convert to display units only at the graph/output boundary, unless a function documents otherwise.
- Prefer `dur_*` for internal duration values and columns. Use `duration_*` for public API names where it improves call-site readability.
- Prefer named arguments for non-trivial calls; give explicit defaults to optional parameters.
- Prefer returning a single `DataFrame` for new analysis surfaces over `dict[str, DataFrame]` unless there is a strong reason.
- Do not rename established public APIs opportunistically. Only do so when the task explicitly covers the migration and its ripple effects.
- Follow the surrounding module's style (pandas-heavy vs numpy-optimised). Do not mix styles inside one code path.

## Architectural invariants

- Query SQL lives in `query_bank.py` as module-level strings or typed query-builder functions.
- Complex analysis functions are exposed to the CLI via `@cli_function` in `cli_registry.py`.
- Graph functions receive prepared DataFrames; do not mix query logic into plotting code.

## Testing guidance

- Prefer unit tests with synthetic DataFrames and `monkeypatch` over trace-backed tests.
- Use integration tests only when behaviour genuinely depends on real traces or `trace_processor`.
- Visual test PNGs under `tests/graph_output/` are generated artefacts; do not commit them.
- `--run-diff` is the visual regression workflow; it builds on `--run-visual` and compares the current branch against `main`.
- If you change test flags, graph outputs, or setup assumptions, update `tests/README.md` and `Jenkinsfile` together.

## CI notes

- CI runs `setup-env.sh`, linting, visual regression, and integration tests for both CLI and API backends.
- The visual regression stage creates a temporary `main` worktree at `/tmp/pyfetto-baseline` for baseline images.
