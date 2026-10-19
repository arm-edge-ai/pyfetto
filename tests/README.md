# Testing

This guide assumes you've completed the development setup in the main [README.md](../README.md).

## Quick Start: Local Unit Tests

Run unit tests with synthetic data (fast, no external dependencies):

```bash
# Run all unit tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_update_cluster_map.py

# Run with coverage report
uv run pytest --cov=pyfetto --cov-report=html
```

Unit tests use mocked data and run in seconds. Pre-commit runs the core-only
selection below; the ordinary command also includes installed optional tests.

### Core-only checks

Run the same checks as pre-commit, then build the package:

```bash
uv run --locked pre-commit run --all-files
uv build
uv run --locked pytest --core-only --no-plugins tests/test_distribution_contents.py --distribution-dir dist -q
```

To run just the core test selection:

```bash
uv run --locked pytest --core-only --no-plugins
```

`--core-only` excludes optional test overlays and installed plugins, including
runtime plugin discovery during CLI tests. It disables dotenv
loading for the test run and ignores `PYFETTO_PLUGINS_PATH`. Explicit synthetic
plugin directories still exercise the actual plugin loader. Tests requiring
installed plugins use `@pytest.mark.requires_plugins` and are skipped in this
mode. Selecting an optional extension path with `--core-only` is an error.

Plugin contract tests use synthetic packages, not installed implementations, and
run in core-only mode too. Fresh subprocesses isolate caches, module state and CLI
registration. The core suite also checks Git's index: no entries may be tracked
at or beneath `plugins/`, including documentation, force-added implementations,
Git links and symlinks. Ignored local installations do not fail. Run it alone with:

```bash
uv run --locked pytest --core-only --no-plugins tests/test_repository_content.py
```

Existing per-commit and CI core-test commands run this check without a separate
entrypoint. It does not replace repository-wide semantic scope review.

This is a reproducible test selection, not a security sandbox: arbitrary test
code and third-party pytest plugins are still executable. A public CI runner
must separately isolate untrusted code and must not contain credentials or
private data. No runner configuration is defined by these local commands.

Integration, visual and diff tests retain their existing opt-in flags. Core-only
does not replace the full test run; omit it to include installed extensions.
The pre-commit Ruff hooks operate on tracked Python files, excluding optional
extension directories, and can fix formatting/lint findings. Re-run after fixes;
CI should fail if running the hooks changes tracked files.

### Distribution checks

Release archives contain the package and build metadata, not the repository's
test suite or optional test overlays. Run contributor tests from a Git checkout;
the source distribution is intended for building/installing the package.

After `uv build`, the command above validates the wheel and source archive,
rejects unexpected payloads, unsafe paths and links, and installs the wheel into
a fresh temporary environment using `uv`. The checks also verify that the licence
and README metadata match the checkout. Installation uses `--no-deps --no-index`;
the isolated import/version check is a packaging smoke test, not a replacement
for functional or dependency compatibility tests. Existing environments are not
modified. The directory must contain exactly one Pyfetto wheel and source archive
to avoid validating an ambiguous mixture of releases. For a fresh output location:

```bash
distribution_dir=$(mktemp -d)
uv build --out-dir "$distribution_dir"
uv run --locked pytest --core-only --no-plugins tests/test_distribution_contents.py --distribution-dir "$distribution_dir" -q
```

The built-archive checks are opt-in via `--distribution-dir`; ordinary unit
tests and per-commit hooks do not build or install packages. Their small synthetic
archive regressions run normally. CI runs the same explicit post-build command.

## Integration Tests

Integration tests require real Perfetto trace files and `trace_processor_shell`.

### Running Locally

Place the required trace files and golden fixtures in `tests/traces/`, then set
`TRACE_PROCESSOR_SHELL` to your trace processor binary (see `.env.example`).
Trace files are not distributed with this repository.
Use the descriptive fixture filenames referenced by the tests, such as
`cpu-throughput.pftrace`, and retain their matching golden fixtures. Renaming a
trace does not require regenerating golden fixtures when its contents are unchanged.

```bash
uv run pytest --run-integration
uv run pytest --run-integration --backend api
```

Integration tests are skipped by default. The `--run-integration` flag enables them.
Use the trace processor version against which your fixtures were generated;
different processor versions can produce different query results.

`--backend api` redirects the shared default-query fallback, so existing and newly
imported `run_query` aliases in core modules and plugins use the Python API too.
Explicitly supplied trace processors are preserved. During these tests, a direct
lookup of `query_runner.run_query_using_cli_subprocess` also follows that fallback.
Tests deliberately comparing both backends retain direct imports of the CLI and
API functions before fixture setup, as `test_backend_parity.py` does. The fixture
restores normal dispatch afterwards; production query APIs are unchanged.

### Optional Backend Timings

The informational timing benchmark requires both opt-in flags below, plus the
same trace files and processor binary as integration tests. It times every
static query on both CLI and API regardless of `--backend`; run it once, not
once per backend. Ordinary integration runs skip it. The separate assertion-bearing
backend parity tests remain part of normal integration coverage.

```bash
uv run pytest tests/test_backend_benchmark.py --run-integration --run-benchmark -s
```

### Running with Docker

Run the commands below from an ordinary Git clone with its `.git` directory
inside the checkout. Repository-content checks require the Git index. The built
image excludes Git metadata and is not a standalone test checkout. A linked
worktree's `.git` file points to administrative files elsewhere, outside the
normal `/app` mount; use a disposable ordinary clone for container testing.

Provision `tests/traces/` on the host first. Compose mounts the checkout read-write
at `/app`, making files inside it available to tests. Docker does not download
test data or require storage credentials. Host symlinks pointing outside the
checkout do not make their targets available inside the container: use a
disposable checkout containing the required files, or explicitly mount their
resolved targets at the corresponding container paths.

The image includes Git for branch-aware graph comparisons and repository-based
tests. It keeps its virtual environment at `/opt/pyfetto-venv`, outside the
source mount, so container dependency updates do not use the host's `.venv`.
The build installs locked dependencies first, then the complete project.
Runtime commands also check the lockfile; resolve dependency changes locally
and rebuild the image when its dependencies change.

The image installs Perfetto trace processor 52.0 during the build and verifies
the downloaded binary's SHA-256 before making it executable. The processor
installer selects binaries for Linux `amd64`, `arm64` and `armhf`, and rejects
other architectures; this does not establish whole-image support on each one.
There is no processor download on first use. Keep your trace fixtures compatible
with this version; upgrading the pinned URLs, checksums and fixture expectations
is a separate reviewed change.

```bash
docker compose run --build test-unit
docker compose run --build test-integration
docker compose run --build test-integration uv run --locked pytest --run-integration --backend api
```

## Automation and Optional Test Overlays

Core automation uses the shared pre-commit checks and direct package build:

```bash
uv run --locked pre-commit run --all-files
uv build
uv run --locked pytest --core-only --no-plugins tests/test_distribution_contents.py --distribution-dir dist -q
```

An optional checkout under `.ci/` can supply additional tests in `.ci/tests/`.
When present, these tests are included in the normal pytest invocation alongside
plugin tests. `--core-only` suppresses both kinds of extension and their recursive
collection; plain `uv run pytest` preserves the assembled run. Without the
overlay, core tests work as usual. Test data
provisioning and environment-specific pipeline definitions are maintained with
the corresponding automation, not in the package.

Visual baseline generation and comparison remain available through
`--run-visual` and `--run-diff`, as documented below.

Opt-in selection uses pytest markers, including module, class and parameter
marks. A test name, parameter ID or directory name that happens to match a
marker (such as `visual`) does not make an unmarked test opt-in.

---

## Writing Tests

### Unit vs Integration Tests

| Type | Data Source | When to Run |
|------|-------------|-------------|
| Unit | Synthetic DataFrames (fake data) | Always (fast, local + CI) |
| Integration | Real Perfetto trace files | On-demand with `--run-integration` |
| Visual | Pickle fixtures + matplotlib rendering | On-demand with `--run-visual` |
| Diff | Visual output + OpenAI vision | On-demand with `--run-diff` |

**Prefer unit tests.** Mock `run_query()` to avoid needing trace files.
All SQL queries are defined in `query_bank.py` as module-level strings (simple queries)
or typed functions (parameterized queries), giving full LSP/Pylance support.

### Writing Parametrized Tests

Use `@pytest.mark.parametrize` to test multiple scenarios in one function:

```python
import pytest
import pandas as pd

@pytest.mark.parametrize(
    ("test_name", "cluster_map", "present_cpus", "expected"),
    (
        (
            "filter_by_cpus_subset",
            {"little": [0, 1, 2, 3], "big": [4, 5]},
            [0, 1, 4],
            {"little": [0, 1], "big": [4]},
        ),
        (
            "empty_cpus_returns_empty",
            {"little": [0, 1]},
            [],
            {},
        ),
    ),
)
def test_update_cluster_map(test_name, cluster_map, present_cpus, expected):
    result = update_cluster_map(cluster_map, present_cpus=present_cpus)
    assert dict(result) == expected
```

The `test_name` parameter makes pytest output readable:
```
test_update_cluster_map[filter_by_cpus_subset] PASSED
test_update_cluster_map[empty_cpus_returns_empty] PASSED
```

### Mocking External Dependencies

Use `monkeypatch` to avoid needing trace files in unit tests:

```python
import pyfetto.perfetto_parser.query_bank as qb

def test_get_power_rails(monkeypatch):
    # Mock run_query to return data based on the SQL string
    def mock_run_query(trace_filename, query_sql, trace_processor=None):
        if query_sql == qb.counter_track_names:
            return pd.DataFrame({"name": ["power.rails.cpu"]})
        if query_sql == qb.energy_rail_by_name(rail_name="power.rails.cpu"):
            return pd.DataFrame([
                {"ts": 1_000_000_000, "name": "power.rails.cpu", "value": 0},
                {"ts": 2_000_000_000, "name": "power.rails.cpu", "value": 1_000_000},
            ])
        raise ValueError(f"Unexpected query: {query_sql}")

    monkeypatch.setattr(
        "pyfetto.perfetto_parser.power.run_query",
        mock_run_query,
    )

    result = get_power_rails("dummy.pftrace")
    # 1_000_000 uWs over 1s = 1.0 W
    assert result["power.rails.cpu"].iloc[0] == pytest.approx(1.0)
```

### Marking Integration Tests

```python
# Mark entire file
pytestmark = pytest.mark.integration

# Or mark individual test
@pytest.mark.integration
def test_with_real_trace():
    result = get_device_build("tests/traces/yes-sysinfo.pftrace")
    assert "samsung" in result
```

### Shared Test Utilities

See `tests/fixtures.py` for reusable factories like `make_cpufreq_khz_timeline()` and `DummyClusterMap`.

---

## Plugin Tests

Full-suite commands such as `uv run pytest` discover tests in immediate plugin
packages' `tests/` directories. A non-empty `PYFETTO_PLUGINS_PATH` selects a separate
installation; otherwise the local `plugins/` directory is used. An absent or
empty directory contributes no tests. See the
[installation contract](../README.md#plugin-installation-and-discovery).
This is configured in the root `conftest.py`.

Selecting a specific file, test node or plugin directory does not automatically
add other optional tests. Explicit plugin paths still collect their requested
cases, including parameterisations. This only narrows test collection; runtime
plugin loading is unchanged. Use `--core-only` when core tests must also run
without installed runtime plugins.

```bash
# Run all tests including plugin tests
uv run pytest

# Skip plugin tests
uv run pytest --no-plugins

# Run only the core checks, without optional test overlays or plugin discovery
uv run pytest --core-only --no-plugins

# Run only plugin tests
uv run --locked pytest --import-mode=importlib -c pyproject.toml conftest.py "${PYFETTO_PLUGINS_PATH:-plugins}"
```

Run these commands from the core checkout. In the plugin-only command,
`-c pyproject.toml conftest.py` loads the core test configuration, flags and shared
fixtures even when the plugins live in a separate checkout. It does not select
core tests or optional CI tests. `--import-mode=importlib` prevents a plugin's
own root conftest from sharing the core conftest's module name during explicit
collection. This flag is local to the focused command, not a global test setting.
The final argument selects the configured
plugin directory, defaulting to `plugins/` when the variable is unset or empty.

During full-suite runs, an absent selected plugin directory contributes no plugin
tests; core tests work without it. The explicit plugin-only command requires the
selected directory to exist.

Core discovery and CLI contract tests create synthetic registration packages and
run without installed plugins. Separately opt-in visual plugin smoke tests and
external plugin-owned tests still exercise an actual installation when selected.

## Visual Graph Tests

Visual tests render all graph types with different parameter variations and save
PNGs to `tests/graph_output/<branch>/`. This makes it easy to visually compare
graph output across branches.

The synthetic graph argument, column, range and figure checks in
`tests/test_graphs.py` run in the ordinary unit suite, including pre-commit.
The saved-PNG gallery and its optional plugin-discovery check carry the `visual`
marker and require `--run-visual`; their existing parameter variations and
fixture requirements are unchanged.

Each core gallery case renders into a fresh pytest temporary directory. It
declares its expected PNG filenames, checks that all and only those images were
created and can be decoded, then copies them to the usual branch gallery. A
failed or skipped render leaves the previous gallery untouched; old images
cannot satisfy the current case. Temporary outputs remain available for diagnosis.

The local gallery intentionally retains images from unselected or previously
run cases. It is not proof that a complete current run succeeded, and the
optional diff workflow below is unchanged. Use a fresh `--graph-output-dir`
when a whole-run inventory is needed. Optional plugin galleries manage their
own output checks.

### Running Visual Tests

```bash
# Run visual tests (outputs to tests/graph_output/<current-branch>/)
uv run pytest --run-visual tests/test_graphs.py -v

# Custom output directory
uv run pytest --run-visual --graph-output-dir /tmp/graphs tests/test_graphs.py -v
```

### A/B Comparison Workflow

The output directory is namespaced by git branch, so you can generate on both
branches and compare automatically:

```bash
# 1. Generate baseline on main (one-time)
git checkout main
uv run pytest --run-visual

# 2. On feature branch: generate PNGs + compare against baseline
git checkout my-feature-branch
uv run pytest --run-diff
```

`--run-diff` implies `--run-visual`, so it generates branch PNGs and compares
them in one step. Use the same `--graph-output-dir` value for baseline generation
and comparison when overriding the default. Under that root, baseline images
live in `main/` and candidate images in `<branch>/`. Generated difference images
for changed pairs live in `diffs/`.
Both rendering and comparison honour the option; the default remains
`tests/graph_output`.

It uses a two-pass approach:

- **Pass 1**: `matplotlib.testing.compare.compare_images()` finds which PNGs changed
- **Pass 2**: Changed images are sent to OpenAI vision with the `git diff` to determine
  whether visual differences are explained by the code changes

The default reviewer is `gpt-6-astra`, using high reasoning effort and original
image detail to preserve small labels and dense plots. Its completion limit is
25,000 tokens, covering reasoning and the final verdict; actual usage depends on
the comparison. Truncated or otherwise incomplete responses fail the review,
even if their partial text contains an explained verdict.

Set `OPENAI_MODEL` in the environment or `.env` to override the default. The
standalone `tests/visual_diff.py --openai-model` option takes precedence over
that variable. CI should omit a model override to use the repository default,
or explicitly set `OPENAI_MODEL=gpt-6-astra`. Existing overrides still apply.
Other GPT-5/GPT-6 and o3/o4 models use the same reasoning/output allowance with
high image detail and their default reasoning effort. Legacy models retain
their 500-token output limit. Confirm that your API provider supports the
selected model and image detail level.

Requires `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env` (see `.env.example`).
Tests are skipped if the API key is not set.
Custom endpoints use normal TLS certificate and hostname verification. If an
endpoint uses a private certificate authority, set `SSL_CERT_FILE` to a trusted
PEM CA bundle; an invalid bundle fails rather than disabling verification.

### Adding a New Graph Test

1. If your graph needs data not already in a pickle, add a generator to
   `tests/regenerate_pickles.py` and run it:
   ```bash
   uv run python tests/regenerate_pickles.py
   ```

2. Add a parametrised gallery test to `tests/test_graphs.py` and mark it
   `visual` so PNG generation stays opt-in:
   ```python
   @pytest.mark.visual
   @pytest.mark.parametrize(
       ("test_id", "kwargs"),
       [
           ("defaults", {}),
           ("darkmode", {"darkmode": True}),
       ],
   )
   def test_my_new_graph(graph_output_dir, tmp_path, test_id, kwargs):
       from tests.graph_output import validated_graph_output

       data = _load_pickle("my-data.pickle")
       filename = f"my_graph__{test_id}.png"
       with validated_graph_output(
           destination=graph_output_dir / "my_graph",
           staging_dir=tmp_path / "rendered",
           expected_names=[filename],
       ) as subdir:
           create_my_graph(
               data, savefig_path=str(subdir / filename), **kwargs
           )
   ```

   For a case that produces several images, declare every expected filename.

3. Run `uv run pytest --run-visual tests/test_graphs.py -v` to verify.

## Directory Structure

```
conftest.py              # Core/extension selection, opt-in test flags and shared fixtures
tests/
    fixtures.py          # make_cpufreq_khz_timeline(), DummyClusterMap, etc.
    regenerate_pickles.py # Regenerate golden pickle fixtures
    traces/              # Trace files + pickle fixtures (gitignored)
    graph_output/        # Visual test PNG output (gitignored, namespaced by branch)
    visual_diff.py       # Visual regression comparison script (two-pass: deterministic + AI)
    test_*.py            # Test files
    test_graphs.py       # Visual graph rendering tests
    test_visual_regression.py  # Visual diff tests (--run-diff)
    test_visual_diff.py  # Unit tests for visual_diff.py
plugins/
    */tests/             # Plugin-specific tests (auto-discovered)
```

---

## Adding New Trace Files

Provision the fixture in `tests/traces/` using your chosen data source and
reference that path in the integration test. Keep fixture retrieval in your
automation or optional overlay. Do not commit traces or golden pickle files.
