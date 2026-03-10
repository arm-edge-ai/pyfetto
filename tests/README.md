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

```bash
# Run integration tests (requires trace files in tests/traces/)
uv run pytest --run-integration

# Run only integration tests
uv run pytest --run-integration -m integration

# Run all tests (unit + integration)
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
3. **Test** - Downloads traces and runs all tests including integration tests

See [Jenkinsfile](../Jenkinsfile) for the exact commands used in CI.

---

## Writing Tests

### Unit vs Integration Tests

| Type | Data Source | When to Run |
|------|-------------|-------------|
| Unit | Synthetic DataFrames (fake data) | Always (fast, local + CI) |
| Integration | Real Perfetto trace files | On-demand with `--run-integration` |

**Prefer unit tests.** Mock `run_query()` or `run_query_with_args()` to avoid needing trace files.
All SQL queries are centralised in `databank_of_queries.py` and accessed by name.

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
def test_get_power_rails(monkeypatch):
    # Mock run_query to return counter track names
    def mock_run_query(trace_filename, query_name, trace_processor=None):
        if query_name == "counter_track_names":
            return pd.DataFrame({"name": ["power.rails.cpu"]})
        raise ValueError(f"Unexpected query: {query_name}")

    # Mock run_query_with_args to return per-rail energy data
    def mock_run_query_with_args(trace_filename, query_name, trace_processor=None, **kwargs):
        if query_name == "energy_rail_by_name":
            return pd.DataFrame([
                {"ts": 1_000_000_000, "name": kwargs["rail_name"], "value": 0},
                {"ts": 2_000_000_000, "name": kwargs["rail_name"], "value": 1_000_000},
            ])
        raise ValueError(f"Unexpected query: {query_name}")

    monkeypatch.setattr(
        "pyfetto.perfetto_parser.complex.run_query",
        mock_run_query,
    )
    monkeypatch.setattr(
        "pyfetto.perfetto_parser.complex.run_query_with_args",
        mock_run_query_with_args,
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

## Directory Structure

```
conftest.py              # --run-integration, --no-plugins flags, shared fixtures
tests/
    fixtures.py          # make_cpufreq_timeline(), DummyClusterMap, etc.
    download-traces.py   # Downloads traces from Artifactory
    traces/              # Trace files (gitignored except .gitkeep)
    test_*.py            # Test files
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
