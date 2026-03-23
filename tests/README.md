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

Unit tests use mocked data and run in seconds. These are the tests that run in pre-commit hooks.

## Integration Tests

Integration tests require real Perfetto trace files and `trace_processor_shell`.

### Running Locally

1. Set your Artifactory credentials (see `.env.example`).

2. Download the trace files:
   ```bash
   uv run python tests/download-traces.py
   ```

3. Run integration tests:
   ```bash
   uv run pytest --run-integration
   ```

Integration tests are skipped by default. The `--run-integration` flag enables them.

### Running with Docker

Docker handles trace downloads and dependencies automatically.

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your Artifactory credentials:
   ```
   ARTIFACTORY_API_KEY=your-api-key
   ARTIFACTORY_USER=your-username
   ```

3. Run tests:
   ```bash
   # Run unit tests in Docker
   docker compose run test-unit

   # Run integration tests in Docker (downloads traces automatically)
   docker compose run test-integration
   ```

## CI Pipeline

The Jenkinsfile runs the following stages automatically on push:

1. **Setup** - Environment setup via setup-env.sh
2. **Lint** - ruff check and format validation
3. **Visual Regression** - Generates main baseline via worktree, runs visual tests on branch, compares with `visual_diff.py` (skipped on main)
4. **Test (CLI backend)** - Downloads traces and runs integration tests with CLI backend
5. **Test (API backend)** - Runs integration tests with Python API backend

See [Jenkinsfile](../Jenkinsfile) for the exact commands used in CI.

---

## Writing Tests

### Unit vs Integration Tests

| Type | Data Source | When to Run |
|------|-------------|-------------|
| Unit | Synthetic DataFrames (fake data) | Always (fast, local + CI) |
| Integration | Real Perfetto trace files | On-demand with `--run-integration` |
| Visual | Pickle fixtures + matplotlib rendering | On-demand with `--run-visual` |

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

See `tests/fixtures.py` for reusable factories like `make_cpufreq_timeline()` and `DummyClusterMap`.

---

## Plugin Tests

When the `plugins/` directory is present, pytest auto-discovers and runs tests from `plugins/*/tests/`. This is configured in the root `conftest.py`.

```bash
# Run all tests including plugin tests
uv run pytest

# Skip plugin tests
uv run pytest --no-plugins

# Run only plugin tests
uv run pytest plugins/
```

If `plugins/` is not present, plugin tests are skipped automatically -- core tests pass without the plugins directory.

Some tests in `tests/test_cli.py` exercise plugin discovery and registration using the real `plugins/` directory. These are marked with `@has_plugins` and skip when the directory is absent.

## Visual Graph Tests

Visual tests render all graph types with different parameter variations and save
PNGs to `tests/graph_output/<branch>/`. This makes it easy to visually compare
graph output across branches.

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
# 1. Generate baseline on main
git checkout main
uv run pytest --run-visual tests/test_graphs.py

# 2. Generate comparison on feature branch
git checkout my-feature-branch
uv run pytest --run-visual tests/test_graphs.py

# 3. Compare (deterministic only, no API key needed)
uv run python tests/visual_diff.py \
    --baseline-dir tests/graph_output/main \
    --branch-dir tests/graph_output/my-feature-branch \
    --no-ai

# 4. Compare (with AI review -- reads OPENAI_API_KEY from .env)
uv run python tests/visual_diff.py \
    --baseline-dir tests/graph_output/main \
    --branch-dir tests/graph_output/my-feature-branch
```

The `visual_diff.py` script uses a two-pass approach:
- **Pass 1**: `matplotlib.testing.compare.compare_images()` finds which PNGs changed
- **Pass 2**: Changed images are sent to OpenAI vision with the `git diff` to determine
  whether visual differences are explained by the code changes

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env` (see `.env.example`).
Use `--no-ai` for strict mode without an API key (any pixel diff = failure).

### Adding a New Graph Test

1. If your graph needs data not already in a pickle, add a generator to
   `tests/regenerate_pickles.py` and run it:
   ```bash
   uv run python tests/regenerate_pickles.py
   ```

2. Add a parametrized test function to `tests/test_graphs.py`:
   ```python
   @pytest.mark.parametrize(
       ("test_id", "kwargs"),
       [
           ("defaults", {}),
           ("darkmode", {"darkmode": True}),
       ],
   )
   def test_my_new_graph(graph_output_dir, test_id, kwargs):
       subdir = graph_output_dir / "my_graph"
       subdir.mkdir(exist_ok=True)

       data = _load_pickle("my-data.pickle")
       savefig_path = str(subdir / f"my_graph__{test_id}.png")

       create_my_graph(data, savefig_path=savefig_path, **kwargs)

       assert Path(savefig_path).exists()
   ```

3. Run `uv run pytest --run-visual tests/test_graphs.py -v` to verify.

## Directory Structure

```
conftest.py              # --run-integration, --run-visual, --no-plugins flags, shared fixtures
tests/
    fixtures.py          # make_cpufreq_timeline(), DummyClusterMap, etc.
    download-traces.py   # Downloads traces from Artifactory
    regenerate_pickles.py # Regenerate golden pickle fixtures
    traces/              # Trace files + pickle fixtures (gitignored except .gitkeep)
    graph_output/        # Visual test PNG output (gitignored, namespaced by branch)
    visual_diff.py       # Visual regression comparison script (two-pass: deterministic + AI)
    test_*.py            # Test files
    test_graphs.py       # Visual graph rendering tests
    test_visual_diff.py  # Unit tests for visual_diff.py
plugins/
    */tests/             # Plugin-specific tests (auto-discovered)
```

---

## Adding New Trace Files

1. Upload trace to Artifactory
2. Add filename to `tests/download-traces.py`:
   ```python
   TRACE_FILES = [
       "no-sysinfo.pftrace",
       "yes-sysinfo.pftrace",
       "your-new-trace.pftrace",  # Add here
   ]
   ```
3. Reference in test: `tests/traces/your-new-trace.pftrace`
