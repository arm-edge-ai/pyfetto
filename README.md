# pyfetto

Performance trace processing and visualization toolkit for Android/Perfetto traces.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Perfetto [trace_processor](https://perfetto.dev/docs/analysis/trace-processor)

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd pyfetto
```

Install dependencies:

```bash
uv sync --group dev
```

Set up pre-commit hooks:

```bash
uv run pre-commit install
```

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
- `pyfetto.graphs` -- visualization (charts, graphs, comparison plots)

#### Setting up

```python
from pyfetto.perfetto_parser import complex, frametimeline
from pyfetto.perfetto_parser.query_runner import run_query, run_query_with_args, run_query_string
from pyfetto.perfetto_parser import device_config
from pyfetto import graphs

cluster_map = {"LITTLE": [0, 1, 2, 3], "MID": [4, 5], "BIG": [6, 7]}
# Frequency min/max for each cluster, in MHz.
frequency_ranges = [(300, 1803), (400, 2253), (500, 2802)]
```

#### Running queries

```python
from pyfetto.perfetto_parser.query_runner import run_query, run_query_with_args, run_query_string

# Simple query
df = run_query("my_perfetto_trace.perfetto-trace", "pid_tgid_map")

# Query with arguments
df = run_query_with_args(
    "my_perfetto_trace.perfetto-trace",
    "thread_cpu_runtime_ms_bounded",
    start=10000,
    end=40000,
)

# Raw SQL query
df = run_query_string(
    "my_perfetto_trace.perfetto-trace",
    'SELECT tid FROM thread WHERE name = "CrRendererMain";',
)
```

#### Device configuration

```python
from pyfetto.perfetto_parser import device_config

device_build = device_config.get_device_build("my_perfetto_trace.perfetto-trace")
cluster_map = device_config.get_cluster_map("my_perfetto_trace.perfetto-trace")
freq_ranges = device_config.get_freq_ranges("my_perfetto_trace.perfetto-trace")
```

#### Cluster parallelism

<img src="images/concurrency_charts.png" width="900px"/>

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_cluster_parallelism_graph

parallelism = complex.get_cluster_parallelism_bounded(
    "my_perfetto_trace.perfetto-trace",
    cluster_map,
)

create_cluster_parallelism_graph(
    parallelism,
    cluster_map,
    title="Cluster Parallelism",
    filename="my_trace_parallelism",
    showpercent=True,
    savepath="output_dir",
)
```

#### Thread summary

<img src="images/thread_summary.png" width="350px"/>

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_thread_summary_graph

thread_summary = complex.get_thread_time_and_cluster_residency_bounded(
    "my_perfetto_trace.perfetto-trace",
    cluster_map,
    perc_threshold=0,
)

create_thread_summary_graph(
    thread_summary,
    cluster_map,
    num_threads=30,
    show_sumof_other_threads=True,
    title="Thread Summary",
    filename="my_trace_threads",
    savepath="output_dir",
)
```

#### Thread frequency and residency summary

<img src="images/thread_freq_residency.png" width="400px"/>

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_thread_freq_summary_graph

thread_freq = complex.get_thread_time_and_freq_cluster_residency(
    "my_perfetto_trace.perfetto-trace",
    cluster_map,
    perc_threshold=0,
)

create_thread_freq_summary_graph(
    thread_freq,
    cluster_map,
    frequency_ranges,
    num_threads=30,
    show_sumof_other_threads=True,
    title="Thread Frequency and Residency Summary",
    filename="my_trace_thread_freq",
    savepath="output_dir",
)
```

#### OPP residency (idle/frequency breakdown)

Per CPU:

<img src="images/OPP_res_per_cpu.png" width="400px"/>

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_freq_and_idle_graph

breakdown = complex.get_per_cpu_idle_and_frequency_breakdown_bounded(
    "my_perfetto_trace.perfetto-trace",
    initial_freqs={0: 1328000, 1: 1328000, 2: 1328000, 3: 1328000},
    initial_idle_states={6: 1, 7: 1},
)

create_freq_and_idle_graph(
    breakdown,
    cluster_map,
    frequency_ranges,
    per_cluster=False,
    title="CPU Frequency & Idle Time",
    filename="my_trace_freq_idle",
    savepath="output_dir",
)
```

Per cluster (sum of all cluster's cores duration per state):

<img src="images/OPP_res_per_cluster.png" width="400px"/>

```python
cluster_breakdown = complex.get_per_cluster_idle_and_frequency_breakdown_bounded(
    breakdown, cluster_map
)

create_freq_and_idle_graph(
    cluster_breakdown,
    cluster_map,
    frequency_ranges,
    per_cluster=True,
    title="Cluster Frequency & Idle Time",
    filename="my_trace_cluster_freq",
    savepath="output_dir",
)
```

#### Frametimeline analysis

```python
from pyfetto.perfetto_parser.query_runner import run_query
from pyfetto.perfetto_parser import frametimeline

df_actual_frametimeline = run_query(
    "my_perfetto_trace.perfetto-trace",
    "actual_frame_timeline",
)

# Janky frames per process
jank_per_process = frametimeline.get_jank_frames_per_process_bounded(
    "my_perfetto_trace.perfetto-trace",
    df_actual_frametimeline=df_actual_frametimeline,
)

# Application frame durations
app_frame_dur = frametimeline.get_app_frame_duration_bounded(
    "my_perfetto_trace.perfetto-trace",
    app_process_name="name_of_your_app",
    df_actual_frametimeline=df_actual_frametimeline,
)

# SurfaceFlinger frame durations
sf_frame_dur = frametimeline.get_sf_frame_duration_bounded(
    "my_perfetto_trace.perfetto-trace",
    sf_process_name="surfaceflinger_process_name",
)

# Total frame durations
total_frame_dur = frametimeline.get_total_frame_duration_bounded(
    "my_perfetto_trace.perfetto-trace",
    app_process_name="name_of_your_app",
    df_app_duration=app_frame_dur,
    df_sf_duration=sf_frame_dur,
)

# Per-frame FPS
per_frame_fps, fps = frametimeline.get_per_frame_fps_bounded(
    "my_perfetto_trace.perfetto-trace",
    df_actual_frametimeline=df_actual_frametimeline,
    sf_process_name="surfaceflinger_process_name",
)

# Per-frame metrics
per_frame_metrics = frametimeline.get_per_frame_metrics_bounded(
    "my_perfetto_trace.perfetto-trace",
    df_actual_frametimeline=df_actual_frametimeline,
)
```

In all cases you'll have a pandas DataFrame to work with.

#### Trace comparison graphs

Two traces can be visually compared by plotting their thread residency or idle/frequency breakdown. Comparison graphs support interposed (overlapping) or side-by-side bars.

Thread residency comparison:

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_thread_summary_comparison_graph

comparison_df = complex.get_comparison_thread_time_and_cluster_residency_bounded(
    "my_perfetto_trace_A.perfetto-trace",
    "my_perfetto_trace_B.perfetto-trace",
    cluster_map,
    trace_A_name="Trace_A",
    trace_B_name="Trace_B",
    sort_using_A=True,
    sort_by_runtime=True,
)

# Interposed bars
create_thread_summary_comparison_graph(
    comparison_df,
    cluster_map,
    num_threads=15,
    show_sum_of_other_threads=True,
    title="Comparing Thread Residency",
    filename="trace_a_vs_b_threads",
    savepath="./output",
)

# Side-by-side bars
create_thread_summary_comparison_graph(
    comparison_df,
    cluster_map,
    num_threads=15,
    interposed_bars=False,
    show_sum_of_other_threads=True,
    title="Comparing Thread Residency",
    filename="trace_a_vs_b_threads_side",
    savepath="./output",
)
```

Idle/frequency breakdown comparison:

```python
from pyfetto.perfetto_parser import complex
from pyfetto.graphs import create_freq_and_idle_comparison_graph

# By CPU core
comparison_breakdown = complex.get_per_cpu_comparison_for_idle_and_frequency_breakdown_bounded(
    "my_perfetto_trace_A.perfetto-trace",
    "my_perfetto_trace_B.perfetto-trace",
    sort=True,
    sort_using_A=True,
)

# Or by cluster
comparison_breakdown = complex.get_per_cluster_comparison_for_idle_and_frequency_breakdown_bounded(
    "my_perfetto_trace_A.perfetto-trace",
    "my_perfetto_trace_B.perfetto-trace",
    cluster_map,
    trace_A_name="Trace_A",
    trace_B_name="Trace_B",
    sort=True,
    sort_using_A=True,
)

create_freq_and_idle_comparison_graph(
    comparison_breakdown,
    title="Comparing Idle/Freq Breakdown",
    filename="trace_a_vs_b_freq",
    savepath="./output",
)
```

#### Saving graphs with custom filenames

All graph functions support a `filename` parameter for a filesystem-friendly name separate from the display title:

```python
from pyfetto.graphs import create_freq_and_idle_graph

create_freq_and_idle_graph(
    breakdown,
    cluster_map,
    title="CPU Frequency Analysis - Cold Boot Test",  # Displayed on graph
    filename="cold_boot_freq_analysis",               # Saved as: freqclusters-cold_boot_freq_analysis.png
    savepath="output_dir",
)
```

If `filename` is not provided, it is derived from the `title` (spaces replaced with underscores, special characters removed). If neither is provided, a default title is used.

### As a CLI

After installation, the `pyfetto` command is available:

```bash
# List available queries and their arguments
pyfetto list

# Run a query and print CSV to stdout
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map

# Write output to a file
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map -o workload_runtime.csv

# Pass arguments to a parameterized query
pyfetto query -i my_perfetto_trace.perfetto-trace -q thread_cpu_runtime_ms_bounded -a start=10000,end=40000

# Output as confluence table
pyfetto query -i my_perfetto_trace.perfetto-trace -q pid_tgid_map -c
```

## Plugins

Pyfetto supports extending functionality through plugins. Plugins are placed in the `plugins/` directory and are discovered automatically at runtime. See `pyfetto/plugin_loader.py` for the plugin contract.

## Testing

Run unit tests:

```bash
uv run pytest --tb=short
```

Run integration tests (requires trace files and Artifactory credentials in `.env`):

```bash
cp .env.example .env  # Fill in your credentials
uv run python tests/download-traces.py
uv run pytest --run-integration --tb=short
```

### Docker

```bash
# Unit tests
docker compose run test-unit

# Integration tests (requires .env with Artifactory credentials)
docker compose run test-integration

# Linting
docker compose run lint
```

## Example perfetto config

Config file to create a trace with the data sources pyfetto supports:

```
write_into_file: true
file_write_period_ms: 1000
max_file_size_bytes: 4000000000
flush_period_ms: 500

buffers {
  size_kb: 65536
  fill_policy: DISCARD
}

buffers: {
    size_kb: 2048
    fill_policy: DISCARD
}

data_sources: {
    config {
        name: "linux.process_stats"
        target_buffer: 1
        process_stats_config {
            scan_all_processes_on_start: true
        }
    }
}

# Enable system information.
data_sources: {
    config {
        name: "linux.system_info"
    }
}

# Enable ftrace events.
data_sources: {
    config {
        name: "linux.ftrace"
        ftrace_config {
            buffer_size_kb: 16384
            drain_period_ms: 500
            # For CPU parallelism and thread time and cluster residency
            ftrace_events: "sched/sched_switch"
            # For idle and frequency breakdown
            ftrace_events: "power/cpu_frequency"
            ftrace_events: "power/cpu_idle"
            # For per frame metrics (frametimeline)
            atrace_categories: "view"
            # For SurfaceFlinger frames duration (frametimeline)
            atrace_categories: "gfx"
    }
  }
}

# Enable power rails tracing (only works on Pixel devices) and battery counters.
data_sources: {
    config {
        name: "android.power"
        android_power_config {
            battery_poll_ms: 250
            battery_counters: BATTERY_COUNTER_CAPACITY_PERCENT
            battery_counters: BATTERY_COUNTER_CHARGE
            battery_counters: BATTERY_COUNTER_CURRENT
            collect_power_rails: true
        }
    }
}

# Enable FrameTimeline Event.
data_sources: {
    config {
        name: "android.surfaceflinger.frametimeline"
    }
}

# Enable Android Log.
data_sources: {
    config {
        name: "android.log"
        android_log_config {
        }
    }
}
```

## License

BSD-3-Clause. Copyright ARM Ltd.
