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

See [`template.ipynb`](template.ipynb) for a complete walkthrough covering device configuration, queries, and all available graphs. All functions return pandas DataFrames.

#### Quick start

```python
from pyfetto.perfetto_parser import complex, frametimeline, device_config
from pyfetto.perfetto_parser.query_runner import run_query, run_query_with_args, run_query_string
from pyfetto import graphs

perfetto_trace = "path/to/trace.perfetto-trace"

# Auto-detect device configuration from trace
cluster_map = device_config.get_cluster_map(perfetto_trace)
frequency_ranges = device_config.get_freq_ranges(perfetto_trace)

# Run a query
df = run_query(perfetto_trace, "pid_tgid_map")

# Generate a graph
thread_summary = complex.get_thread_time_and_cluster_residency_bounded(
    perfetto_trace, cluster_map, perc_threshold=0
)
graphs.create_thread_summary_graph(
    thread_summary, cluster_map, num_threads=30, savepath="output_dir"
)
```

#### Available graphs

| Graph | Function | Description |
|-------|----------|-------------|
| Cluster parallelism | `create_cluster_parallelism_graph` | CPU core utilization per cluster |
| Thread summary | `create_thread_summary_graph` | Thread runtime and cluster residency |
| Thread frequency summary | `create_thread_freq_summary_graph` | Thread runtime with frequency breakdown |
| Idle/frequency breakdown | `create_freq_and_idle_graph` | Per-CPU or per-cluster OPP residency |
| Power rails | `create_power_rails_graph` | Power consumption (Pixel devices) |
| Thread IPC | `create_thread_ipc_graphs` | Instructions per cycle per thread |
| Thread comparison | `create_thread_summary_comparison_graph` | Compare thread residency across two traces |
| Freq/idle comparison | `create_freq_and_idle_comparison_graph` | Compare OPP residency across two traces |
| Utility heatmap | `create_utility_heatmap_graph` | Total utility and utility split |
| Throughput heatmap | `get_cpu_throughput_summary` | Total MIPS and instruction split |
| Thread energy summary | `get_thread_energy_cluster_residency_summary` | Thread energy and cluster residency |
| Thread slice power distribution | `get_raw_thread_slice_freq_energy_power_and_cluster_residency_info` | Thread slice energy and cluster residency |
| Thread slice power and frequency | `create_power_frequency_verification` | Thread slice power and frequency |
| Thread slice duration and interval | `create_scheduling_duration_and_interval_analysis` | Thread slice duration and interval |
| Thread slice duration and frequency | `create_scheduling_duration_vs_frequency_analysis` | Thread slice duration and frequency |

<img src="images/concurrency_charts.png" width="900px"/>

<img src="images/thread_summary.png" width="350px"/> <img src="images/thread_freq_residency.png" width="400px"/>

<img src="images/OPP_res_per_cpu.png" width="400px"/> <img src="images/OPP_res_per_cluster.png" width="400px"/>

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
