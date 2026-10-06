# pyfetto

Device-neutral toolkit for parsing, analysing and visualising Perfetto traces.

## Scope and contributions

Pyfetto supports Perfetto traces from any device that produces them. Available
analyses depend on the data recorded in each trace; this does not imply that every
metric works on every device, or that every device has been tested.

Non-Perfetto parser implementations and workload-specific implementations are
outside this repository's scope. Contributions introducing either will be
rejected, regardless of where they are placed: library, CLI, scripts, notebooks,
examples, tests or other tracked directories.

Non-Perfetto parsers belong in external plugins following the
[plugin contract](plugins/README.md). Workload-specific analysis and orchestration
belong in external projects that compose Pyfetto's reusable APIs.

| Acceptable reusable capability | Out-of-scope implementation |
|---|---|
| Caller-supplied process, thread, slice or time filters | Hard-coded application identities or workload phase names |
| Metrics derived from trace events and documented inputs | Benchmark-specific scoring, phase interpretation or reporting |
| Device configuration read from traces or supplied by callers | Workload/device combinations embedded as special cases |
| Synthetic fixtures exercising generic behaviour | Workload recipes disguised as tests, notebooks or examples |

A named fixture or illustrative filter is not automatically workload-specific.
Review the behaviour: parameterising one name does not generalise an algorithm
that still embeds one workload's assumptions. Platform-specific Perfetto events
are in scope when their data requirements are documented.

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) package manager
- Perfetto [trace_processor](https://perfetto.dev/docs/analysis/trace-processor)

## Installation

Clone the repository:

```bash
git clone https://github.com/arm-edge-ai/pyfetto.git
cd pyfetto
```

Install dependencies:

```bash
uv sync --locked --group dev
```

Set up pre-commit hooks:

```bash
uv run pre-commit install
```

The hooks run Ruff and the core-only unit suite on each commit. To run the same
checks manually, use `uv run --locked pre-commit run --all-files`. See the
[testing guide](tests/README.md#core-only-checks) for core-only, optional extension
and integration test commands.

Release archives contain the installable package, not the contributor test suite.
Use this Git checkout for testing and see the
[distribution checks](tests/README.md#distribution-checks) for validating built archives.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution and validation checklist.

### Dependency management

`pyproject.toml` defines the dependency ranges published with Pyfetto. `uv.lock`
records the exact resolution used for development and automated checks; keep it
committed and in sync with `pyproject.toml`. Normal setup uses `--locked` so stale
lockfiles fail instead of changing implicitly.

Use `uv add <package>` for runtime dependencies or
`uv add --group dev <package>` for development tools. After an intentional
dependency update, run `uv lock --check` and the relevant
[contribution checks](CONTRIBUTING.md#validation). Do not edit `uv.lock` by hand.

## Interactive walkthrough

Start with [`template.ipynb`](template.ipynb) for the full walkthrough. Run
`uv sync --locked --group dev` before opening it so the project virtual environment has
the notebook dependencies.

### Jupyter Lab

Launch the notebook from the repository root:

```bash
uv run jupyter lab template.ipynb
```

This runs Jupyter Lab from the project `.venv`, which contains pyfetto and its
dependencies.

### VS Code

1. Open `template.ipynb`.
2. Click **Select Kernel**.
3. Choose **Python Environments**.
4. Select the Python interpreter under the repository's `.venv` directory.

VS Code should remember the selected kernel for the workspace.

## Usage

Pyfetto requires a `trace_processor_shell` binary. Point to it with the `$TRACE_PROCESSOR_SHELL` environment variable. More info [here](https://perfetto.dev/docs/quickstart/trace-analysis).

If you have difficulties setting up `trace_processor` in your system env, you can set it in your Python script:

```python
import os
os.environ["TRACE_PROCESSOR_SHELL"] = "/path/to/your/trace_processor"
```

[Information on how to record a perfetto trace](https://perfetto.dev/docs/quickstart/android-tracing)

### As a library

After installation, `pyfetto` is available as a Python package with two subpackages:

- `pyfetto.perfetto_parser` -- trace processing (queries, complex analysis, frametimeline, etc.)
- `pyfetto.graphs` -- visualisation (charts, graphs, comparison plots)

See [`template.ipynb`](template.ipynb) for the full walkthrough covering device configuration, queries, graph helpers and export patterns. Many analyses return pandas DataFrames; consult each function's signature for its return type. Graph helpers render or save figures.

#### Minimal example

```python
from pyfetto.perfetto_parser import complex, frametimeline, device_config
from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto import graphs

perfetto_trace = "path/to/trace.perfetto-trace"

# Auto-detect device configuration from trace
cluster_map = device_config.get_cluster_map(perfetto_trace)
frequency_ranges_mhz = device_config.get_freq_ranges_mhz(perfetto_trace)

# Run a query
df = run_query(perfetto_trace, qb.pid_tgid_map)

# Generate a graph
thread_summary = complex.get_thread_time_and_cluster_residency_bounded(
    perfetto_trace, cluster_map, perc_threshold=0
)
graphs.create_thread_summary_graph(
    thread_summary, cluster_map, num_threads=30, savepath="output_dir"
)
```

#### CPU utilisation timelines

The per-core and per-thread timeline analysis results can be passed directly
to the existing graph helpers. The per-core analysis obtains CPU cluster data
from the trace and creates one subplot per cluster. The per-thread analysis
aggregates each thread across CPUs, so it produces a single all-CPU chart.

```python
from pyfetto import graphs
from pyfetto.perfetto_parser import complex

perfetto_trace = "path/to/trace.perfetto-trace"

per_core_utilisation = complex.get_cpu_utilisation_timeline_per_core_bounded(
    perfetto_trace,
    window_ms=1000,
)
graphs.create_cpu_util_timeline_per_core_graph(
    per_core_utilisation,
    savepath="output_dir",
    hide_plot=True,
)

per_thread_utilisation = complex.get_cpu_utilisation_timeline_per_thread_bounded(
    perfetto_trace,
    window_ms=1000,
)
graphs.create_cpu_util_timeline_per_thread_graph(
    per_thread_utilisation,
    num_threads=10,
    savepath="output_dir",
    hide_plot=True,
)
```

#### Graph gallery

Screenshots below show a few outputs (thread residency, OPP residency, concurrency, etc.). The notebook documents the function that produces each chart, when to use it, and the relevant parameters.

<img src="images/concurrency_charts.png" width="900px"/>

<img src="images/thread_summary.png" width="350px"/> <img src="images/thread_freq_residency.png" width="400px"/>

<img src="images/OPP_res_per_cpu.png" width="400px"/> <img src="images/OPP_res_per_cluster.png" width="400px"/>

### As a CLI

After installation, the `pyfetto` command is available. The template notebook includes a hands-on CLI walkthrough; the snippets below serve as a quick reference:

```bash
# List available queries and their arguments
pyfetto list

# Run a query and print CSV to stdout
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map

# Write output to a file
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map -o workload_runtime.csv

# Pass arguments to a parameterized query
pyfetto query -i my_perfetto_trace.perfetto-trace -q thread_cpu_runtime_ns_bounded -a start_ns=10000,end_ns=40000

# Output as confluence table
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map -c
```

#### Running analysis functions

The `analyze` command exposes complex analysis functions that combine multiple queries and transformations:

```bash
# List available analysis functions and their arguments
pyfetto list

# Run a simple analysis function
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_present_cpus

# Pass arguments (key=value pairs)
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_thread_activity_bounded -a ts_start_ns=100000,ts_end_ns=500000

# Functions that need a cluster_map auto-resolve it from the trace
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_cluster_parallelism_bounded -a ts_start_ns=0,ts_end_ns=999999999

# Override auto-resolved cluster_map with a JSON file
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f calculate_power_activity_per_cpu --cluster-map-json cluster_map.json

# Write output to a file
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_energy_rails -o energy.json
```

Output format is automatic: functions returning DataFrames produce CSV, functions returning dicts produce JSON.

#### Exposing new functions to the CLI

To make a new analysis function available via `pyfetto analyze`, decorate it with `@cli_function`:

```python
from pyfetto.perfetto_parser.cli_registry import cli_function

@cli_function
def my_analysis(trace_filename: str, ts_start: int = 0, ts_end: int = 0) -> pd.DataFrame:
    ...
```

Parameters named `trace_filename` and `trace_processor` are filled automatically by the CLI. Parameters typed as `pd.DataFrame` with a `None` default are treated as internal caching inputs and hidden. A parameter named `cluster_map` is auto-resolved from the trace unless the user provides `--cluster-map-json`. See `cli_registry.py` for full details.

## Plugins

Pyfetto discovers separately installed, trusted Python plugins at runtime. This
repository ships only [plugin documentation](plugins/README.md), not plugin
implementations. That contract covers installation, discovery, library and CLI
exports, data interfaces and compatibility. Existing local installations remain
supported; new installations should use a separate checkout and
`PYFETTO_PLUGINS_PATH`, rather than cloning over the documentation directory.

## Testing

See [tests/README.md](tests/README.md) for the full testing guide, including integration tests, Docker, plugin tests, and how to write new tests.

## Example perfetto config

The recording configuration that used to live here has moved into the trace-capture section of [`template.ipynb`](template.ipynb) so it can evolve alongside the walkthrough. Open the notebook to grab the latest Perfetto config tailored for pyfetto analyses.

## License

BSD-3-Clause. Copyright ARM Ltd.
