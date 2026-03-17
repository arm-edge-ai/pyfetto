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
from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto import graphs

perfetto_trace = "path/to/trace.perfetto-trace"

# Auto-detect device configuration from trace
cluster_map = device_config.get_cluster_map(perfetto_trace)
frequency_ranges = device_config.get_freq_ranges(perfetto_trace)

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

#### Available graphs

| Graph | Function | Description |
|-------|----------|-------------|
| Cluster parallelism | `create_cluster_parallelism_graph` | CPU core utilization per cluster |
| Thread summary | `create_thread_summary_graph` | Thread runtime and cluster residency |
| Thread frequency summary | `create_thread_freq_summary_graph` | Thread runtime with frequency breakdown |
| Idle/frequency breakdown | `create_freq_and_idle_graph` | Per-CPU or per-cluster OPP residency |
| Power rails | `create_power_rails_graph` | Power consumption (Pixel devices) |
| Thread IPC | `create_thread_ipc_graphs` | IPC variation over frequency per thread (requires PMU counters) |
| Thread comparison | `create_thread_summary_comparison_graph` | Compare thread residency across two traces |
| Freq/idle comparison | `create_freq_and_idle_comparison_graph` | Compare OPP residency across two traces |
| Utility heatmap | `create_utility_heatmap_graph` | Total utility and utility split |
| Throughput heatmap | `create_throughput_heatmap_graph` | Total MIPS and instruction split |
| Thread energy summary | `create_thread_energy_residency_analysis` | Thread energy and cluster residency |
| Thread slice power distribution | `create_thread_slice_power_distribution` | Thread slice energy and cluster residency |
| Thread slice power and frequency | `create_power_frequency_verification` | Thread slice power and frequency |
| Thread slice duration and interval | `create_scheduling_duration_and_interval_analysis` | Thread slice duration and interval |
| Thread slice duration and frequency | `create_scheduling_duration_vs_frequency_analysis` | Thread slice duration and frequency |

<img src="images/concurrency_charts.png" width="900px"/>

<img src="images/thread_summary.png" width="350px"/> <img src="images/thread_freq_residency.png" width="400px"/>

<img src="images/OPP_res_per_cpu.png" width="400px"/> <img src="images/OPP_res_per_cluster.png" width="400px"/>

#### Thread IPC graphs

IPC (instructions per cycle) graphs show how IPC varies with frequency for the top threads. This requires a trace recorded with PMU counters (`INST_RETIRED` and `CPU_CYCLES`) -- see the [perfetto config section](#example-perfetto-config) for the required `linux.perf_event_config` data source.

```python
from pyfetto.perfetto_parser import complex, device_config
from pyfetto import graphs

perfetto_trace = "path/to/trace.perfetto-trace"
cluster_map = device_config.get_cluster_map(perfetto_trace)

# Calculate per-thread IPC data (top 5 threads by runtime)
epsilon = 0.1
ipc_df = complex.get_per_thread_ipc(
    perfetto_trace, cluster_map, num_threads=5, epsilon=epsilon
)

# Plot IPC variation over frequency for each thread
graphs.create_thread_ipc_graphs(
    ipc_df, cluster_map, epsilon=epsilon, savepath="output_dir"
)
```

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

#### Running analysis functions

The `analyze` command exposes complex analysis functions that combine multiple queries and transformations:

```bash
# List available analysis functions and their arguments
pyfetto list

# Run a simple analysis function
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_present_cpus

# Pass arguments (key=value pairs)
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_thread_activity_bounded -a ts_start=100000,ts_end=500000

# Functions that need a cluster_map auto-resolve it from the trace
pyfetto analyze -i my_perfetto_trace.perfetto-trace -f get_cluster_parallelism_bounded -a ts_start=0,ts_end=999999999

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

Pyfetto supports extending functionality through plugins. Plugins are placed in the `plugins/` directory and are discovered automatically at runtime. See `pyfetto/plugin_loader.py` for the plugin contract.

## Testing

See [tests/README.md](tests/README.md) for the full testing guide, including integration tests, Docker, plugin tests, and how to write new tests.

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

# Enable PMU counters for IPC and top-down analysis.
data_sources: {
    config {
        name: "linux.perf_event_config"
        perf_event_config {
            timebase {
                frequency: 200
                counter: PERF_COUNT_SW_CPU_CLOCK
                name: "sched/sched_switch"
            }
            callstack_sampling {
                kernel_frames: false
            }
            per_cpu_counters {
                counter: PERF_TYPE_RAW
                name: "INST_RETIRED"
            }
            per_cpu_counters {
                counter: PERF_TYPE_RAW
                name: "CPU_CYCLES"
            }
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
