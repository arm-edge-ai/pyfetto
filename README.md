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
[plugin contract](#plugins). Workload-specific analysis and orchestration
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

These examples show measured trace data with neutral workload and thread labels. They use different traces, so measurements and thread labels should not be compared between examples. The CPU and cluster frequency charts are two views of the same trace. The notebook documents the function that produces each chart, when to use it, and the relevant parameters.

**Cluster concurrency**

<img src="images/concurrency_charts.png" alt="Percentage of time with each number of active cores in a cluster" width="688px"/>

**Thread execution time**

<img src="images/thread_summary.png" alt="Thread execution time split by CPU cluster" width="900px"/>

**Thread frequency residency**

The 12 busiest threads by CPU time, with time at each observed frequency split by cluster.

<img src="images/thread_freq_residency.png" alt="Frequency residency of the 12 busiest threads, split by CPU cluster" width="900px"/>

**CPU frequency and idle residency**

<img src="images/OPP_res_per_cpu.png" alt="Per-CPU frequency residency, idle states and unknown-frequency coverage" width="900px"/>

**Cluster frequency and idle residency**

<img src="images/OPP_res_per_cluster.png" alt="Frequency residency, idle states and unknown-frequency coverage aggregated by cluster" width="900px"/>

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
repository does not bundle plugin implementations, native-format decoders or
workload recipes. To implement your own parser, create a package such as
`plugins/example_adapter/` and follow the registration and data contracts below.
Keep that implementation in its own project, not in a core contribution.

### Plugin installation and discovery

`plugins/` is an ignored local installation directory. No README, placeholder or
implementation is tracked there. Git does not preserve empty directories, so a
fresh checkout will not contain it until you create it or clone plugins into it.

From your Pyfetto checkout, clone an existing plugin repository directly into it:

```sh
git clone <plugin-repository-url> plugins
```

Alternatively, start your own parser package:

```sh
mkdir -p plugins/example_adapter
```

Add an `__init__.py` containing the [registration](#plugin-registration) below.
Plugin packages must be immediate children of the installation directory:

```text
pyfetto/
  plugins/
    example_adapter/
      __init__.py
      cli.py             # optional
      tests/             # plugin-owned tests
```

Install plugin dependencies into the environment that runs Pyfetto, following
the plugin's own instructions. Do not force-add plugin files to this repository.

A separate checkout is also supported. Set an absolute path to the directory
whose immediate children are plugin packages, not to an individual package:

```sh
export PYFETTO_PLUGINS_PATH="$HOME/src/example-plugins"
uv run pyfetto list
```

`discover_plugins(plugins_dir=None)` resolves a non-empty `PYFETTO_PLUGINS_PATH`
first, then the explicit argument, then `plugins/` beside the source package.
The environment overrides even an explicit argument. Only immediate child
directories with `__init__.py` are loaded, in sorted directory-name order.
Absent, empty and documentation-only directories yield no plugins.

Default discovery is cached after scanning an existing directory. Changing the
environment afterwards does not invalidate that cache: restart the process to
switch installations. Explicit-directory calls rescan without replacing the
default cache, but still honour the environment. They are not isolated imports:
packages execute again and can retain imported submodules or other state.
Discovery adds the directory to `sys.path` and imports packages under
`plugins.<directory_name>`; relative imports are supported.
The loader supplies this parent namespace for external installations too and
binds successfully loaded packages and optional CLI modules to their parents.
An existing namespace retains its children and search paths. An unrelated
regular `plugins` package or non-package module is not overwritten: discovery
reports a loading error instead. Failed module execution restores its previous
module entry, but does not undo arbitrary plugin side effects or reload its
submodules.

Plugins are trusted Python code executed during discovery. The loader is not a
sandbox, installer, dependency resolver or automatic trace-format detector.

### Plugin registration

| Attribute | Contract |
|---|---|
| `PLUGIN_META` | Required object with non-empty string attributes `name`, `platform`, `version`, `description`. Dataclasses, Pydantic models and `SimpleNamespace` work; a dictionary does not provide this attribute-based interface. |
| `AVAILABLE_FUNCTIONS` | Required mapping of non-empty string names to callables; may be empty. These join the CLI analysis lookup. |
| `GRAPH_FUNCTIONS` | Optional mapping with the same key/value contract, exported lazily through `pyfetto.graphs`. |
| `PARSER_FUNCTIONS` | Optional mapping with the same contract, exported lazily through `pyfetto.perfetto_parser` for compatibility. This does not make its native format a core capability. |
| `cli.py:plugin_app` | Optional `typer.Typer` with an explicit non-empty command name, registered as a subcommand. |

The CLI lists `name` and `platform`; `version` and `description` remain available
on the descriptor. `platform` is descriptive, not a format/capability switch.
Mapping values are not invoked or signature-checked during discovery.

Minimal registration, without a parser implementation:

```python
from types import SimpleNamespace

PLUGIN_META = SimpleNamespace(
    name="Example adapter",
    platform="example",
    version="1.0",
    description="Separately maintained adapter",
)
AVAILABLE_FUNCTIONS = {}
```

Register actual callables in the external project. Missing required attributes
warn and skip the package. Malformed metadata/mappings or import/dependency
failures produce a descriptor with `error` and empty exports; other plugins and
core commands remain available. Invalid or failing optional CLIs warn but retain
valid library exports. This tightens validation of malformed registrations, not
the interface of conforming existing plugins.

Core exports take precedence. Duplicate plugin analysis, graph and parser names
use the first package in discovery order. Graph/parser exports are added on the
first missing-attribute lookup and appended to the module's `__all__`; ordinary
core imports need not load them eagerly. Existing direct imports remain supported;
this change does not introduce a separate parser namespace.

Core CLI command names are reserved; the first plugin subcommand with a name wins.
Repeated `create_app()` calls do not register duplicates. Switching installations
inside an already configured process is not a supported hot-reload mechanism.

### Plugin library, CLI and data boundaries

An external parser owns decoding, optional tools and input conversion. Use the
adapter pattern: produce inputs for reusable analysis/graph functions, rather
than teaching core Perfetto processing to parse another format. Do not infer
format from suffixes or `platform` metadata.

`AVAILABLE_FUNCTIONS` join `pyfetto analyze`; they do not automatically become
library exports. That command supplies `trace_filename`/`trace_processor`
parameters and serialises DataFrames as CSV or other results as JSON. Decorated
functions follow `cli_registry.py`; undecorated functions use signatures/type
hints. Explicit backend options can initialise Perfetto before a function runs.
Native inputs should instead use the plugin's own CLI subcommand or library API,
with plugin-owned validation and errors, not core `query`/`analyze`.

There is no universal DataFrame shape. Read the exact graph's signature and
producer. For example, `create_cluster_parallelism_graph(df_parallelism,
cluster_map, ...)` consumes:

| Input | Meaning |
|---|---|
| `cluster` | Non-null string matching a key in `cluster_map`. |
| `active_cores` | Non-negative integer count, bounded by that cluster's CPU count. |
| `dur_ns` | Non-null, finite, non-negative numeric duration in nanoseconds for that cluster/count. |
| `cluster_map` | Mapping of cluster names to CPU-index lists. |

Aggregate rows per cluster/count in the adapter. Percentage plots require positive
total duration per cluster. The graph converts nanoseconds to seconds for display,
returns `None` and can save figures. Empty frames warn and return without a figure.
Invalid/missing columns do not have a standardised parser error: validate in the
adapter and raise useful exceptions before plotting instead of relying on incidental
pandas or plotting failures.

The models in `pyfetto/graphs/schemas/` are explicit validation helpers, not a
universal automatically enforced plotting interface. `ClusterParallelismSchema`
uses `parallelism` and `duration_ms`, whereas that graph uses `active_cores` and
`dur_ns`: explicitly rename and convert if using that model. Its strict/coercing
validation rejects extra columns, nulls and negative values. An empty correctly
typed frame can validate without producing a graph. Other models also have
established display units, such as `FreqIdleSchema.frequency_mhz` and `duration_ms`;
do not silently substitute kHz or nanoseconds. Existing schemas/units are unchanged.

External projects must test their actual conversion, tools, errors, null/empty
inputs and output schemas. Synthetic core tests certify the registration contract,
not external decoders or device coverage.

### Plugin testing and contribution checks

See [plugin tests](tests/README.md#plugin-tests). Runtime and optional pytest
discovery honour `PYFETTO_PLUGINS_PATH`; core-only checks isolate installed plugins
whilst exercising synthetic packages.

The normal core suite checks Git's index and rejects every tracked entry at or
under `plugins/`, including documentation, force-added code, symlinks and Git
links. Ignored local installations remain usable. Distribution checks exclude
the entire directory from wheels and source archives.

This is not a semantic classifier or server-side push rule. Authors/reviewers
must also apply the scope policy elsewhere, including notebooks and examples.

## Testing

See [tests/README.md](tests/README.md) for the full testing guide, including integration tests, Docker, plugin tests, and how to write new tests.

## Example perfetto config

The recording configuration that used to live here has moved into the trace-capture section of [`template.ipynb`](template.ipynb) so it can evolve alongside the walkthrough. Open the notebook to grab the latest Perfetto config tailored for pyfetto analyses.

## License

BSD-3-Clause. Copyright ARM Ltd.

## Contributing and security

See [Contributing](CONTRIBUTING.md) for development guidance and maintainer
contact details. Report security vulnerabilities privately using the
instructions in [SECURITY.md](SECURITY.md), not in public issues or pull requests.
