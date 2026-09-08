# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import math
from collections.abc import Callable
from matplotlib import gridspec
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from pyfetto.graphs import uxstyler
import seaborn as sns

from pyfetto.graphs.uxstyler import (
    UNKNOWN_FREQ_COLOUR,
    UNKNOWN_FREQ_EDGE,
    UNKNOWN_FREQ_HATCH,
    UxStyler,
)
from pyfetto.graphs.censor import (
    ThreadCensorRule,
    clean_rules,
    censor_thread_df,
    validate_rules,
)
from pyfetto.perfetto_parser.utils import update_cluster_map
from pyfetto.perfetto_parser.idle_freq import (
    UNKNOWN_FREQ_VALUE,
    prepare_activity_breakdown_for_cores,
)

FrequencyRangeMhz = tuple[float, float]
OptionalFrequencyRangeMhz = FrequencyRangeMhz | None


def _handle_plot_display(hide_plot: bool) -> bool:
    """Handle plot display logic based on user preference and thread context."""
    import threading

    def is_notebook() -> bool:
        try:
            from IPython import get_ipython

            return get_ipython() is not None
        except ImportError:
            return False

    is_main_thread = threading.current_thread() is threading.main_thread()
    in_notebook = is_notebook()

    if is_main_thread or in_notebook:
        effective_hide_plot = hide_plot
    else:
        logging.info("Hiding plots due to non-interactive shell (worker thread)")
        effective_hide_plot = True

    # Set Agg backend if hiding plots
    if effective_hide_plot:
        mpl.use("Agg")

    return effective_hide_plot


def _select_top_threads(
    df: pd.DataFrame,
    num_threads: int | None,
    show_sum_of_other_threads: bool,
    label_col: str = "Thread",
) -> pd.DataFrame:
    """Select the top *num_threads* rows and optionally aggregate the rest.

    Assumes *df* is pre-sorted by the desired metric (descending).
    When *show_sum_of_other_threads* is True, a single "Sum Of Other Threads"
    row is appended whose numeric columns are the sum of all discarded rows.
    """
    if num_threads is None:
        return df

    df_top = df.head(num_threads)
    if show_sum_of_other_threads:
        df_rest = df.tail(df.shape[0] - num_threads)
        rest_sum = df_rest.sum()
        rest_label = (
            "Sum Of Other Processes"
            if label_col == "Process"
            else "Sum Of Other Threads"
        )
        rest_sum[label_col] = rest_label
        return pd.concat(
            [df_top, rest_sum.to_frame().T],
            axis=0,
            ignore_index=True,
        )
    return df_top


def _drop_short_duration_rows(x: pd.DataFrame) -> pd.DataFrame:
    return x[~(x.select_dtypes(include="number") <= 0).all(axis=1)]


def _select_activity_type_rows(df: pd.DataFrame, type_name: str) -> pd.DataFrame:
    """Select one activity type from a (type, state)-indexed table."""
    if not isinstance(df.index, pd.MultiIndex) or "type" not in df.index.names:
        raise KeyError("Expected a row MultiIndex containing a 'type' level")
    # Return empty DataFrame if type_name is not in the type index, e.g. the optional "suspend"
    if type_name not in df.index.get_level_values("type"):
        return df.iloc[0:0]
    return df.xs(type_name, level="type")


def _sanitize_filename(text: str) -> str:
    """Convert title to filesystem-safe filename."""
    import re

    result = text.replace(" ", "_")
    result = re.sub(r"[^\w\-]", "", result)
    return result


def _resolve_title_and_filename(
    title: str, filename: str | None, default_title: str
) -> tuple[str, str]:
    """
    Determine display title and save filename from user inputs.

    :param title: User-provided display title (may be empty)
    :param filename: User-provided filename (may be None)
    :param default_title: Default title to use if none provided
    :return: Tuple of (display_title, save_filename)
    """
    display_title = title if title else default_title
    if filename is not None:
        save_filename = filename
    elif title:
        save_filename = _sanitize_filename(title)
    else:
        save_filename = _sanitize_filename(default_title)
    return display_title, save_filename


def _seconds_formatter_for_duration_span(
    span_s: float, step_s: float | None = None
) -> FuncFormatter:
    if step_s is not None and step_s > 0:
        max_decimals = 7
        decimals = max(0, int(-math.floor(math.log10(step_s))))
        if decimals > max_decimals:
            # If this triggers, increase max_decimals to support shorter trace spans.
            logging.warning(
                "This chart currently does not support trace spans shorter than 400ns; "
                "tick labels may appear duplicated.",
            )
            decimals = max_decimals
    elif span_s >= 100:
        decimals = 0
    elif span_s >= 10:
        decimals = 1
    elif span_s >= 1:
        decimals = 2
    else:
        decimals = 3

    formatted_string = f"{{:.{decimals}f}}"

    def _format_tick(value: float, _position: float) -> str:
        formatted_value = formatted_string.format(value)
        if decimals > 0:
            formatted_value = formatted_value.rstrip("0").rstrip(".")
        return formatted_value

    return FuncFormatter(_format_tick)


def _apply_seconds_on_duration_axis(
    ax: Axes, axis: str, dur_lim_s: float | None = None
) -> None:
    if dur_lim_s is None:
        lim = ax.get_xlim() if axis == "x" else ax.get_ylim()
        span_s = abs(lim[1] - lim[0])
    else:
        span_s = abs(dur_lim_s)

    if span_s <= 0:
        logging.debug(
            "Duration axis span is non-positive (%s); defaulting to 1s for formatting",
            span_s,
        )
        span_s = 1

    step_s = _preferred_duration_step(span_s, nbins=7)
    formatter = _seconds_formatter_for_duration_span(span_s, step_s)
    locator = MultipleLocator(step_s)

    if axis == "x":
        ax.xaxis.set_major_formatter(formatter)
        ax.xaxis.set_major_locator(locator)
    else:
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(locator)


def _preferred_duration_step(span_s: float, nbins: int = 7) -> float:
    if span_s < 0:
        logging.warning(
            "Duration axis span is negative (%s); using absolute value",
            span_s,
        )
        span_s = abs(span_s)

    if not math.isfinite(span_s) or span_s == 0:
        logging.error(
            "Duration axis span is non-finite or non-positive (%s); defaulting to 1s step",
            span_s,
        )
        return 1.0

    max_step = span_s / nbins
    base_steps = [1, 2, 5, 10]

    decade = 10 ** math.floor(math.log10(max_step))
    for base in base_steps:
        step = base * decade
        if step >= max_step:
            return step

    logging.warning("Unexpected fallback in _preferred_duration_step; using raw step")
    return max_step


def _format_ghz(freq_mhz: float) -> str:
    ghz = freq_mhz / 1000.0
    return f"{ghz:.3f}".rstrip("0").rstrip(".")


def _split_cpu_util_timeline_by_cluster(
    cpu_utilisation: pd.DataFrame,
) -> list[tuple[str, pd.DataFrame]]:
    """Partition an already prepared timeline by its optional cluster column."""
    if "cluster" not in cpu_utilisation:
        return [("All CPUs", cpu_utilisation)]
    return [
        (str(cluster), cluster_df)
        for cluster, cluster_df in cpu_utilisation.groupby("cluster", sort=False)
    ]


def _cpu_util_plot_bounds(plot_area_ratio: float) -> tuple[float, float]:
    if not 0.0 < plot_area_ratio < 1.0:
        raise ValueError("plot_area_ratio must be greater than 0.0 and less than 1.0")
    left = min(0.08, (1.0 - plot_area_ratio) / 4)
    return left, left + plot_area_ratio


def _milliseconds_tick_formatter(axis: Axes) -> FuncFormatter:
    tick_locations_ms = axis.xaxis.get_majorticklocs()
    tick_steps_ms = np.diff(np.unique(tick_locations_ms))
    smallest_step_ms = float(tick_steps_ms[tick_steps_ms > 0].min())
    decimals = max(0, int(math.ceil(-math.log10(smallest_step_ms))))
    scaled_step_ms = smallest_step_ms * 10**decimals
    if not math.isclose(scaled_step_ms, round(scaled_step_ms)):
        decimals += 1

    def _format_tick(value: float, _position: float) -> str:
        formatted_value = f"{value:,.{decimals}f}"
        return formatted_value.rstrip("0").rstrip(".") if decimals else formatted_value

    return FuncFormatter(_format_tick)


def create_cpu_util_timeline_per_core_graph(
    cpu_utilisation: pd.DataFrame,
    title: str = "",
    filename: str | None = None,
    transparent: bool = False,
    savepath: str = "",
    hide_plot: bool = False,
    show_markers: bool = True,
    plot_area_ratio: float = 2 / 3,
) -> None:
    """Create a per-core CPU utilisation line graph from a prepared timeline.

    :cpu_utilisation: Prepared timeline with ``cpu``, ``time_ms``, and
                      ``cpu_utilisation_perc`` columns. An optional ``cluster``
                      column creates one subplot per cluster.
    :title: Display title. Defaults to "CPU Utilisation Per Core".
    :filename: Custom filename without its extension.
    :transparent: Save a transparent PNG when true.
    :savepath: Directory in which to save the chart. An empty string disables saving.
    :hide_plot: When true, do not display the chart interactively.
    :show_markers: When true, show a marker at each window sample.
    :plot_area_ratio: Fraction of figure width used for plotted axes.
    """
    required_columns = {"cpu", "time_ms", "cpu_utilisation_perc"}
    if cpu_utilisation is None or cpu_utilisation.empty:
        logging.warning("Unable to create per-core CPU utilisation graph, missing data")
        return
    if not required_columns.issubset(cpu_utilisation.columns):
        missing = ", ".join(sorted(required_columns - set(cpu_utilisation.columns)))
        raise ValueError(f"Per-core CPU utilisation data is missing columns: {missing}")

    hide_plot = _handle_plot_display(hide_plot)
    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "CPU Utilisation Per Core"
    )
    df = cpu_utilisation.sort_values(["cpu", "time_ms"])

    cluster_data = _split_cpu_util_timeline_by_cluster(df)
    left, right = _cpu_util_plot_bounds(plot_area_ratio)
    fig, axs = plt.subplots(
        nrows=len(cluster_data),
        figsize=(12, 4 * len(cluster_data)),
        sharex=True,
    )
    fig.subplots_adjust(left=left, right=right, hspace=0.35)
    axes = [axs] if len(cluster_data) == 1 else list(axs)
    for ax, (cluster, cluster_df) in zip(axes, cluster_data, strict=True):
        colours = sns.color_palette("colorblind", n_colors=cluster_df["cpu"].nunique())
        for colour, (cpu, cpu_df) in zip(
            colours, cluster_df.groupby("cpu", sort=True), strict=True
        ):
            ax.plot(
                cpu_df["time_ms"],
                cpu_df["cpu_utilisation_perc"],
                label=f"CPU {cpu}",
                color=colour,
                marker="o" if show_markers else None,
            )
        ax.set_title(f"{display_title} - {cluster}")
        ax.set_ylabel("CPU Utilisation (%)")
        ax.set_ylim(-5, 105)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        ax.xaxis.set_major_formatter(_milliseconds_tick_formatter(ax))
        ax.grid(alpha=0.3)
        if not cluster_df.empty:
            ax.legend(
                title="CPU Core",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                fontsize="small",
                title_fontsize="small",
            )
    axes[-1].set_xlabel("Time (ms)")

    if savepath:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"cpuutil-cores-{save_filename}.png"
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)
    if hide_plot:
        plt.close(fig)
    else:
        plt.show()


def create_cpu_util_timeline_per_thread_graph(
    thread_utilisation: pd.DataFrame,
    title: str = "",
    filename: str | None = None,
    transparent: bool = False,
    savepath: str = "",
    hide_plot: bool = False,
    show_markers: bool = True,
    plot_area_ratio: float = 2 / 3,
    num_threads: int | None = None,
) -> None:
    """Create a per-thread CPU utilisation line graph from a prepared timeline.

    :thread_utilisation: Prepared timeline with ``thread_label``, ``time_ms``,
                         and ``cpu_utilisation_perc`` columns. An optional
                         ``cluster`` column creates one subplot per cluster.
    :title: Display title. Defaults to "CPU Utilisation Per Thread".
    :filename: Custom filename without its extension.
    :transparent: Save a transparent PNG when true.
    :savepath: Directory in which to save the chart. An empty string disables saving.
    :hide_plot: When true, do not display the chart interactively.
    :show_markers: When true, show a marker at each window sample.
    :plot_area_ratio: Fraction of figure width used for plotted axes.
    :num_threads: Maximum number of threads to plot, selected by total busy time.
    """
    required_columns = {
        "thread_label",
        "time_ms",
        "cpu_utilisation_perc",
    }
    if thread_utilisation is None or thread_utilisation.empty:
        logging.warning(
            "Unable to create per-thread CPU utilisation graph, missing data"
        )
        return
    if not required_columns.issubset(thread_utilisation.columns):
        missing = ", ".join(sorted(required_columns - set(thread_utilisation.columns)))
        raise ValueError(
            f"Per-thread CPU utilisation data is missing columns: {missing}"
        )
    hide_plot = _handle_plot_display(hide_plot)
    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "CPU Utilisation Per Thread"
    )
    df = thread_utilisation.copy()
    if num_threads is not None:
        if num_threads <= 0:
            logging.error("Provided num_threads must be greater than zero")
            return
        if num_threads < df["thread_label"].nunique():
            if "busy_dur_ms" not in df.columns:
                raise ValueError(
                    "Per-thread CPU utilisation data requires busy_dur_ms "
                    "when num_threads limits the plotted threads"
                )
            top_threads = (
                df.groupby("thread_label", sort=False)["busy_dur_ms"]
                .sum()
                .sort_values(ascending=False, kind="stable")
                .head(num_threads)
                .index
            )
            df = df[df["thread_label"].isin(top_threads)]
    cluster_data = _split_cpu_util_timeline_by_cluster(df)
    left, right = _cpu_util_plot_bounds(plot_area_ratio)
    fig, axs = plt.subplots(
        nrows=len(cluster_data),
        figsize=(12, 4 * len(cluster_data)),
        sharex=True,
    )
    fig.subplots_adjust(left=left, right=right, hspace=0.35)
    axes = [axs] if len(cluster_data) == 1 else list(axs)
    for ax, (cluster, cluster_df) in zip(axes, cluster_data, strict=True):
        colours = sns.color_palette(
            "colorblind", n_colors=cluster_df["thread_label"].nunique()
        )
        for colour, (thread_label, thread_df) in zip(
            colours, cluster_df.groupby("thread_label", sort=False), strict=True
        ):
            ax.plot(
                thread_df["time_ms"],
                thread_df["cpu_utilisation_perc"],
                label=thread_label,
                color=colour,
                marker="o" if show_markers else None,
            )

        ax.set_title(f"{display_title} - {cluster}")
        ax.set_ylabel("CPU Utilisation (%)")
        capacity_perc = max(100.0, float(cluster_df["cpu_utilisation_perc"].max()))
        padding_perc = capacity_perc * 0.05
        ax.set_ylim(-padding_perc, capacity_perc + padding_perc)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        ax.xaxis.set_major_formatter(_milliseconds_tick_formatter(ax))
        ax.grid(alpha=0.3)
        if not cluster_df.empty:
            ax.legend(
                title="Thread",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
                fontsize="small",
                title_fontsize="small",
            )
    axes[-1].set_xlabel("Time (ms)")

    if savepath:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"cpuutil-threads-{save_filename}.png"
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)
    if hide_plot:
        plt.close(fig)
    else:
        plt.show()


def create_freq_and_idle_graph(
    activity_breakdown: pd.DataFrame,
    cluster_map: dict[str, list[int]] | None = None,
    freq_ranges_mhz: list[FrequencyRangeMhz] | None = None,
    idle_range: tuple[int, int] | None = None,
    show_idle: bool = False,
    show_suspend: bool = False,
    show_unknown_freq: bool = False,
    per_cluster: bool = False,
    title: str = "",
    filename: str | None = None,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str = "",
    hide_plot: bool = False,
    freq_units: str = "ghz",
    offline_cpus: list[int] | None = None,
) -> None:
    """
    Create a heatmap figure, showing the duration spent on each frequency per core, grouped per cluster.
    This generates N charts, where N is the number of clusters.

    :activity_breakdown: A Pandas DataFrame with the data to plot.
                         Get this from pyfetto.perfetto_parser.complex.get_per_cpu_idle_and_frequency_breakdown_bounded
                         or from pyfetto.perfetto_parser.complex.get_per_cluster_idle_and_frequency_breakdown_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :freq_ranges_mhz: A list of tuples with min and max frequencies for each cluster
                      in MHz. If not given, this is inferred from the data.
    :show_idle: If True, the figure will show idle states.
    :show_suspend: If True, the figure will show suspend states as yellow bars stacked on top of idle.
    :show_unknown_freq: If True, the figure will show unknown frequency periods as hatched bars stacked on top of suspend/idle.
    :idle_range: An optional tuple with min and max idle states for all clusters, e.g. |(1, 3)|.
                If not given, this is inferred from the data.
                If more idle states are present in the data than specified in the idle_range, the idle_range will be adjusted to include the min and max idle states from the data.
                If less idle states are present in the data than specified in the idle_range, the idle_range will be used as is for visual consistency.
    :per_cluster: If True and savepath is not None, filename will start with "freqclusters" and
                  activity_breakdown should be from get_per_cluster_idle_and_frequency_breakdown_bounded.
                  If False and savepath is not None, filename will start with "freqcores" and
                  activity_breakdown should be from get_per_cpu_idle_and_frequency_breakdown_bounded.
    :title: The display title of the figure. Defaults to "CPU Frequency and Idle" if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :narrow: If True, the figure will be narrow.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    :freq_units: "ghz" or "mhz". Displays heat map tick labels in GHz or MHz units.
    :offline_cpus: Optional list of offline CPU IDs. If provided, these CPUs display a
                   dashed "Offline" outline instead of misleading data. Opt-in to avoid
                   false positives; automatic detection planned once proven robust.
                   Use pyfetto.perfetto_parser.complex.get_offline_cpus() to obtain this list.
    """
    if freq_units.lower() not in ("ghz", "mhz"):
        logging.warning(
            f"freq_units should be 'GHz' or 'MHz' but got {freq_units} - the default, GHz, will be used for this OPP Residency chart."
        )

    hide_plot = _handle_plot_display(hide_plot)

    if cluster_map is None:
        cluster_map = {}
    if freq_ranges_mhz is None:
        freq_ranges_mhz = []
    if offline_cpus is None:
        offline_cpus = []

    if activity_breakdown is None or activity_breakdown.empty:
        logging.warning("Unable to create freq and idle graph, missing data")
        return

    if per_cluster and cluster_map:
        # Build cluster name -> cluster label mapping deterministically
        # from cluster_map (ground truth), using the same labeling convention
        # as get_per_cluster_idle_and_frequency_breakdown_bounded.
        present_labels = set(activity_breakdown["cpu_id"].unique())
        new_cluster_map = {}
        for name, cores in cluster_map.items():
            cores = list(cores)
            if not cores:
                continue
            first_core, last_core = cores[0], cores[-1]
            label = (
                f"{first_core}"
                if first_core == last_core
                else f"{first_core}-{last_core}"
            )
            if label in present_labels:
                new_cluster_map[name] = label

        cluster_map = new_cluster_map

    df = prepare_activity_breakdown_for_cores(activity_breakdown, cluster_map)
    font_size = dict()

    if not narrow:
        font_size["supplot_title"] = 20
        font_size["y_label"] = 16
        font_size["freq_y_label"] = 10
        font_size["freq_x_label"] = 8
        font_size["cluster_label"] = 16
        font_size["xtick_label"] = 12
    else:
        font_size["supplot_title"] = 10
        font_size["y_label"] = 10
        font_size["freq_y_label"] = 5
        font_size["freq_x_label"] = 5
        font_size["cluster_label"] = 10
        font_size["xtick_label"] = 8

    fig = plt.figure()

    nclusters = len(df.columns.get_level_values(0).unique())

    present_cpus = sorted(activity_breakdown["cpu_id"].unique())

    if not cluster_map or per_cluster:
        ratios = [1] * nclusters
    else:
        cluster_map = update_cluster_map(cluster_map, present_cpus=present_cpus)
        cluster_plot_width = dict()

        for cluster in cluster_map:
            cluster_plot_width[cluster] = len(cluster_map[cluster]) + 2
        ratios = list(cluster_plot_width.values())

    # Adjust these values to control the layout of the graph
    scale_factor = 10  # Scale factor for 0.1 decimal precision - if you want more precision, increase this value
    colorbar_cols = int(0.4 * scale_factor)  # Fixed size for each colorbar
    bar_to_freq_gap = int(
        0.7 * scale_factor
    )  # Fixed gap between bar data and freq colorbar
    freq_to_idle_gap = int(
        0.3 * scale_factor
    )  # Fixed gap between freq and idle colorbars
    gap_to_next_cluster = int(
        0.8 * scale_factor
    )  # Fixed gap between last colorbar and next cluster (excludes rightmost cluster to avoid extra gap)

    # This ensures the ratios are integers and calculates the grid sizing
    ratios = [int(r * scale_factor) for r in ratios]
    total_cols = sum(ratios)
    for cluster_idx in range(nclusters):
        total_cols += bar_to_freq_gap + colorbar_cols  # gap + freq colorbar
        if show_idle:
            total_cols += freq_to_idle_gap + colorbar_cols  # gap + idle colorbar

        # Add gap to next cluster (excludes rightmost cluster to avoid extra gap)
        if cluster_idx < nclusters - 1:
            total_cols += gap_to_next_cluster

    gs = gridspec.GridSpec(1, total_cols, wspace=0.0)

    col = 0
    any_unknown_freq = False
    for cluster, c in enumerate(df.columns.get_level_values(0).unique()):
        uxs = UxStyler()
        if darkmode:
            uxs.set_darkmode()

        # Assign columns for this cluster
        ax = fig.add_subplot(gs[0, col : col + ratios[cluster]])
        col += (
            ratios[cluster] + bar_to_freq_gap
        )  # Move past bar area and bar-to-freq gap

        freq_colorbar_col = col
        col += colorbar_cols

        if show_idle:
            col += freq_to_idle_gap  # Gap between freq and idle colorbars
            idle_colorbar_col = col
            col += colorbar_cols

        # Add gap to next cluster (except for rightmost cluster)
        if cluster < nclusters - 1:
            col += gap_to_next_cluster

        tmp = df.xs(c, axis=1)
        tmp = _drop_short_duration_rows(tmp)

        freq_data = _select_activity_type_rows(tmp, "cpufreq_khz")
        idle_data = _select_activity_type_rows(tmp, "cpuidle")
        suspend_data = _select_activity_type_rows(tmp, "suspend")

        has_unknown_freq = (
            show_unknown_freq
            and not freq_data.empty
            and UNKNOWN_FREQ_VALUE in freq_data.index
        )
        if has_unknown_freq:
            any_unknown_freq = True
            unknown_freq_data = freq_data.loc[[UNKNOWN_FREQ_VALUE]]
        else:
            unknown_freq_data = None

        # Always strip unknown freq from main data to prevent palette misalignment
        if not freq_data.empty and UNKNOWN_FREQ_VALUE in freq_data.index:
            freq_data = freq_data.drop(UNKNOWN_FREQ_VALUE)

        uxs.fontfig = font_size["supplot_title"]
        uxs.fontlabel = font_size["cluster_label"]
        uxs.fontaxes = font_size["xtick_label"]

        # sort out frequency ranges (excluding unknown -1 state)
        freq_min_mhz = None
        freq_max_mhz = None
        known_freqs = [x for x in freq_data.index if x > 0]
        if freq_ranges_mhz and (cluster + 1) <= len(freq_ranges_mhz):
            freq_min_mhz, freq_max_mhz = (
                math.floor(freq_ranges_mhz[cluster][0]),
                math.ceil(freq_ranges_mhz[cluster][1]),
            )
            # Validate data against range only if freq_data is not empty (offline cores have no data)
            if not freq_data.empty and known_freqs:
                data_freq_min_mhz = int(min(known_freqs) / 1000)
                data_freq_max_mhz = int(max(known_freqs) / 1000)

                if data_freq_min_mhz < freq_min_mhz:
                    warnings.warn(
                        f"Data contains freqs lower than specified range: min data freq={data_freq_min_mhz}, min range freq={freq_min_mhz}"
                    )

                if data_freq_max_mhz > freq_max_mhz:
                    warnings.warn(
                        f"Data contains freqs higher than specified range: max data freq={data_freq_max_mhz}, max range freq={freq_max_mhz}"
                    )
        else:
            warnings.warn(
                "Frequency ranges have not been provided for cluster %s. \
                The graph might not represent the true frequency ranges of the device."
                % cluster
            )
            if freq_data.empty or not known_freqs:
                freq_min_mhz = 0
                freq_max_mhz = 1
            else:
                freq_min_mhz = math.floor(min(known_freqs) / 1000)
                freq_max_mhz = math.ceil(max(known_freqs) / 1000)
                # Change freq_min_mhz if there is only one freq in tmp
                if freq_min_mhz == freq_max_mhz:
                    freq_min_mhz = 0

        # sort out idle state ranges
        if show_idle and not idle_data.empty:
            if (
                idle_range is not None
            ):  # if the idle range is provided, else we infer based on the data
                idle_min, idle_max = idle_range
                # TODO: handle zero-frequency values
                data_idle_min = int(min(idle_data.index))
                data_idle_max = int(max(idle_data.index))
                if data_idle_min < idle_min:
                    warnings.warn(
                        f"Data contains idle states lower than specified range: data={data_idle_min}, range={idle_min}"
                    )
                    idle_min = data_idle_min
                    warnings.warn(f"Setting min(idle_range) = {idle_min}")

                if data_idle_max > idle_max:
                    warnings.warn(
                        f"Data contains idle states higher than specified range: data={data_idle_max}, range={idle_max}"
                    )
                    idle_max = data_idle_max
                    warnings.warn(f"Setting max(idle_range) = {idle_max}")

                idle_states = range(idle_min, idle_max + 1)

            else:
                idle_states = [
                    state
                    for state in idle_data.index
                    if isinstance(state, int) and state < 1000
                ]  # adding `state < 1000` for basic error handling, although we should remove it later

        # sort out freq colour maps

        all_possible_ticks = [x * 1000 for x in range(freq_min_mhz, freq_max_mhz + 1)]
        full_palette = sns.color_palette("coolwarm", len(all_possible_ticks))

        min_color = full_palette[0]
        max_color = full_palette[-1]

        # Round to nearest 1000 as otherwise colour selection does not work
        myticks = [round(num, -3) for num in freq_data.index.tolist()]
        opp_palette = [
            color
            for color, opp in zip(full_palette, all_possible_ticks)
            if opp in myticks
        ]

        if freq_min_mhz * 1000 not in myticks:
            opp_palette.insert(0, min_color)
            freq_data.loc[freq_min_mhz * 1000] = 0.0

        if freq_max_mhz * 1000 not in myticks:
            opp_palette.append(max_color)
            freq_data.loc[freq_max_mhz * 1000] = 0.0

        freq_data = freq_data.sort_index()

        # Transpose all datasets (unknown freq kept separate for overlay)
        freq_data = freq_data.T
        idle_data = idle_data.T
        suspend_data = suspend_data.T
        if has_unknown_freq:
            unknown_freq_data = unknown_freq_data.T

        if offline_cpus:
            for cpu_label in freq_data.index:
                cpu_id = int(str(cpu_label).replace("CPU", "").replace("cpu", ""))
                if cpu_id in offline_cpus:
                    freq_data.loc[cpu_label] = 0
                    if cpu_label in idle_data.index:
                        idle_data.loc[cpu_label] = 0
                    if cpu_label in suspend_data.index:
                        suspend_data.loc[cpu_label] = 0

        uxs.showdata = None
        uxs.set_global_style()
        uxs.ytype = "percent"
        uxs.ylim = 1.0
        uxs.fontaxes = 10

        freq_data.div(100.0).plot.bar(stacked=True, ax=ax, width=0.7, color=opp_palette)

        # Plot idle data directly above freq data with a different colour palette
        if show_idle and not idle_data.empty:
            n_idle_states = len(idle_states)
            lightest_color = 0  # Higher number = darker lightest color
            darkest_color = 1  # Higher number = lighter darkest color
            total_colors = n_idle_states + lightest_color + darkest_color
            idle_palette_tmp = sns.color_palette("Greys", total_colors)
            idle_palette = idle_palette_tmp[
                lightest_color : -darkest_color if darkest_color > 0 else None
            ]

            data_idle_cm = {
                state: color for state, color in zip(idle_states, idle_palette)
            }

            # Get the height where freq_data ends at each position
            freq_heights = freq_data.div(100.0).sum(axis=1)
            cumulative_idle_height = freq_heights.copy()
            bar_width = 0.250
            for state in idle_data.columns:
                state_data = idle_data[state].div(100.0)
                state_color = data_idle_cm[state]

                state_data.plot.bar(
                    stacked=True,
                    ax=ax,
                    width=bar_width,
                    bottom=cumulative_idle_height.values,
                    color=state_color,
                )

                cumulative_idle_height = cumulative_idle_height + state_data

        # Plot suspend data on top of idle (or freq if idle not shown)
        if show_suspend and suspend_data.empty:
            logging.warning(
                "show_suspend=True but no suspend data found for cluster %s", c
            )
        if show_suspend and not suspend_data.empty:
            suspend_color = uxstyler.COL_YELLOW.primary
            if show_idle and not idle_data.empty:
                suspend_bottom = cumulative_idle_height.copy()
            else:
                suspend_bottom = freq_data.div(100.0).sum(axis=1)

            suspend_total = suspend_data.sum(axis=1).div(100.0)
            suspend_total.plot.bar(
                stacked=True,
                ax=ax,
                width=0.250,
                bottom=suspend_bottom.values,
                color=suspend_color,
                label="suspend",
            )

        # Plot unknown freq on top of everything (same width as idle/suspend)
        if has_unknown_freq:
            # Determine bottom: stack on top of the highest existing layer
            if show_suspend and not suspend_data.empty:
                unknown_bottom = suspend_bottom + suspend_total
            elif show_idle and not idle_data.empty:
                unknown_bottom = cumulative_idle_height.copy()
            else:
                unknown_bottom = freq_data.div(100.0).sum(axis=1)

            unknown_total = unknown_freq_data.sum(axis=1).div(100.0)
            unknown_total.plot.bar(
                stacked=True,
                ax=ax,
                width=0.250,
                bottom=unknown_bottom.values,
                color="white",
            )
            for patch in ax.containers[-1]:
                patch.set_facecolor(UNKNOWN_FREQ_COLOUR)
                patch.set_hatch(UNKNOWN_FREQ_HATCH)
                patch.set_edgecolor(UNKNOWN_FREQ_EDGE)
                patch.set_linewidth(0)
        # Overlay offline indicators on specific CPUs
        if offline_cpus:
            cpu_labels = freq_data.index.tolist()
            for i, cpu_label in enumerate(cpu_labels):
                # Extract CPU number from label (e.g., "7" or "CPU7" -> 7)
                cpu_id = int(str(cpu_label).replace("CPU", "").replace("cpu", ""))
                if cpu_id in offline_cpus:
                    # Draw dashed rectangle for this CPU bar (full height 0-100%)
                    border_color = "gray" if not darkmode else "lightgray"
                    # Use ax.plot to draw rectangle lines (avoids matplotlib dash issues)
                    # Inset slightly to keep line within bounds (half linewidth in data coords)
                    x_left, x_right = i - 0.35, i + 0.35
                    y_inset = 0.005  # Small inset to keep line within 0-1 bounds
                    y_bottom, y_top = y_inset, 1.0 - y_inset
                    ax.plot(
                        [x_left, x_right, x_right, x_left, x_left],
                        [y_bottom, y_bottom, y_top, y_top, y_bottom],
                        color=border_color,
                        linestyle="--",
                        linewidth=2,
                        zorder=10,
                        clip_on=True,
                    )
                    # Add "Offline" label (vertical to fit in narrow bar)
                    ax.text(
                        i,
                        0.5,
                        "Offline",
                        ha="center",
                        va="center",
                        fontsize=font_size["freq_y_label"],
                        color=border_color,
                        style="italic",
                        rotation=90,
                        zorder=11,
                    )

        if narrow:
            uxs.figsize = (8, 4.0)
        else:
            uxs.figsize = (12, 4.47)

        uxs.format_axes(ax, c, "", "")
        uxs.format_figure(ax.figure, tight=False)

        num_labels = 6
        freq_range_mhz = freq_max_mhz - freq_min_mhz
        if freq_units.lower() == "mhz":
            labels = [
                int(freq_min_mhz + (freq_range_mhz / (num_labels - 1)) * i)
                for i in range(num_labels)
            ]
        else:
            labels = [
                round(
                    (freq_min_mhz + (freq_range_mhz / (num_labels - 1)) * i) / 1000,
                    2,
                )
                for i in range(num_labels)
            ]

        # Use the full palette here, so the colours are evenly spaced out.
        ax_freq_cbar = fig.add_subplot(
            gs[0, freq_colorbar_col : freq_colorbar_col + colorbar_cols]
        )
        cmap = LinearSegmentedColormap.from_list(None, full_palette)
        sm = plt.cm.ScalarMappable(cmap=cmap)
        sm._A = []
        cbar = plt.colorbar(sm, ticks=[], cax=ax_freq_cbar, pad=0.0, fraction=1.0)
        cbar.outline.set_visible(False)
        div = num_labels - 1

        for j, lab in enumerate(labels):
            cbar.ax.text(
                -0.07,
                j / div,
                lab,
                ha="right",
                va="center",
                fontsize=font_size["freq_y_label"],
            )

        # Add label below colorbar
        cbar.ax.text(
            0.5,  # x position
            -0.02,  # y position - adjust this to move label up/down
            "freq",  # label text
            ha="center",
            va="top",
            fontsize=font_size["freq_x_label"],
        )

        # add second colorbar for idle states if we have idle data
        if show_idle and not idle_data.empty:
            ax_idle_cbar = fig.add_subplot(
                gs[0, idle_colorbar_col : idle_colorbar_col + colorbar_cols]
            )
            idle_cmap = ListedColormap(idle_palette)
            idle_sm = plt.cm.ScalarMappable(cmap=idle_cmap)
            idle_sm._A = []
            # cax2 = divider.append_axes("right", size="2%", pad=0.15)  # small pad to place it close to freq bar
            # idle_cbar = plt.colorbar(idle_sm, ticks=[], cax=cax2)
            idle_cbar = plt.colorbar(idle_sm, ticks=[], cax=ax_idle_cbar, pad=0.0)
            idle_cbar.outline.set_visible(False)

            # Add labels for idle states
            for i, state in enumerate(idle_states):
                idle_cbar.ax.text(
                    -0.07,
                    (i + 0.5)
                    / n_idle_states,  # add 0.5 to center labels in colour blocks
                    f"{state}",
                    ha="right",
                    va="center",
                    fontsize=font_size["freq_y_label"],
                )

                # Add label below colorbar
            idle_cbar.ax.text(
                0.5,  # x position
                -0.02,  # y position - adjust this to move label up/down
                "idle",  # label text
                ha="center",
                va="top",
                fontsize=font_size["freq_x_label"],
            )

        if cluster > 0:
            ax.yaxis.grid(True)
            ax.set_yticklabels([])
        ax.get_legend().remove()

    uxs.apply_darkmode_background(fig)

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "CPU Frequency and Idle"
    )

    fig.suptitle(display_title, fontsize=font_size["supplot_title"], y=1.0)
    freq_units = "MHz" if freq_units.lower() == "mhz" else "GHz"
    fig.supylabel(
        f"Average Duration at Frequency ({freq_units})",
        x=0.07,
        fontsize=font_size["y_label"],
    )

    state_legend_patches = []
    if show_suspend:
        state_legend_patches.append(
            mpatches.Patch(color=uxstyler.COL_YELLOW.primary, label="Suspend")
        )
    if any_unknown_freq:
        state_legend_patches.append(
            mpl.patches.Patch(
                facecolor=UNKNOWN_FREQ_COLOUR,
                hatch=UNKNOWN_FREQ_HATCH,
                edgecolor="grey",
                label="Unknown freq",
            )
        )
    if state_legend_patches:
        fig.legend(
            handles=state_legend_patches,
            loc="upper right",
            bbox_to_anchor=(0.83, 0.94),
            ncol=len(state_legend_patches),
            fontsize=font_size["freq_x_label"],
            framealpha=0.8,
            edgecolor="0.8",
            borderpad=0.3,
            handlelength=1.2,
            labelcolor="white" if darkmode else "black",
        )

    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        if per_cluster:
            savename = Path(savepath) / f"freqclusters-{save_filename}.png"
        else:
            savename = Path(savepath) / f"freqcores-{save_filename}.png"
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_cluster_parallelism_graph(
    df_parallelism: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    showpercent: bool = False,
    title: str = "",
    filename: str | None = None,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str = "",
    print_percentages: bool = False,  # Prints percentages above bars
    hide_plot: bool = False,
) -> None:
    """
    Create a figure showing the cores parallelism per cluster.
    This generates N charts, where N is the number of clusters.

    :df_parallelism: The pandas dataframe with the data to plot.
                     Get this from pyfetto.perfetto_parser.complex.get_cluster_parallelism_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :showpercent: If True, express time as percentage of total duration.
    :title: The display title of the figure. Defaults to "Cluster Parallelism" if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :narrow: If True, the figure will be narrow.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :print_percentages: This prints percentage values above each of the bars.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    """
    hide_plot = _handle_plot_display(hide_plot)

    if df_parallelism.empty:
        logging.warning("Unable to create cluster parallelism graph, missing data")
        return

    df_parallelism = df_parallelism.assign(dur_s=df_parallelism["dur_ns"] / 1e9).rename(
        columns={"dur_s": "Duration (s)", "active_cores": "Active cores"}
    )

    uxs = UxStyler()
    if darkmode:
        uxs.set_darkmode()

    font_size = dict()
    font_size["subplot_title"] = 10
    font_size["supplot_title"] = 10
    font_size["xtick_label"] = 10
    font_size["ytick_label"] = 10
    font_size["x_label"] = 10
    font_size["y_label"] = 10

    present_clusters = list(set(df_parallelism["cluster"]))
    cluster_map = update_cluster_map(cluster_map, present_clusters=present_clusters)

    # Convert duration (Duration (s)) into percentage duration (Duration (%))
    if showpercent:
        for cluster in cluster_map.keys():
            mask = df_parallelism["cluster"] == cluster
            df_parallelism.loc[mask, "Duration (%)"] = (
                100
                * df_parallelism.loc[mask]["Duration (s)"]
                / df_parallelism.loc[mask]["Duration (s)"].sum()
            )
        y_data = "Duration (%)"
    else:
        y_data = "Duration (s)"

    num_clusters = len(cluster_map.keys())
    bars_per_cluster = []
    for cluster in cluster_map:
        bars_per_cluster.append(
            max(df_parallelism[df_parallelism.cluster == cluster]["Active cores"]) + 1
        )

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "Cluster Parallelism"
    )

    fig = plt.figure()
    fig.dpi = 150
    fig.suptitle(display_title, fontsize=font_size["supplot_title"], y=1.0)

    if narrow:
        fig.set_figwidth(fig.get_figwidth() / 2.0)

    vertical_grids = 1
    horizonal_grids = num_clusters
    gs = gridspec.GridSpec(
        vertical_grids, horizonal_grids, width_ratios=bars_per_cluster
    )

    axes = dict()
    for index in range(num_clusters):
        if 0 == index:
            sharey = None
        else:
            sharey = axes[cluster]

        cluster = list(cluster_map.keys())[index]

        concurrency_palette = uxstyler.palette_mod(
            int(bars_per_cluster[index] + 1),
            uxstyler.COL_GREY.primary,
            uxstyler.COL_BLUE.primary,
        )
        concurrency_palette.remove(uxstyler.COL_BLUE.primary)

        axes[cluster] = fig.add_subplot(gs[index], sharey=sharey)
        axes[cluster].set_title(cluster, fontsize=font_size["subplot_title"])
        sns.barplot(
            data=df_parallelism.loc[df_parallelism.cluster == cluster],
            x="Active cores",
            y=y_data,
            formatter=(lambda ac: str(int(ac))),
            ax=axes[cluster],
            palette=concurrency_palette,
        )
        # Add labels above each bar
        if print_percentages:
            for p in axes[cluster].patches:
                height = p.get_height()
                axes[cluster].annotate(
                    f"{height:.2f}%",
                    xy=(p.get_x() + p.get_width() / 2, height),
                    xytext=(1, 0),  # offset label slightly above the bar
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    for ax in list(axes.values())[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)

    if showpercent:
        for ax in list(axes.values()):
            ax.set_ylim(0, 100)

    for ax in list(axes.values()):
        ax.set_xlabel("Active\nCores", fontsize=font_size["x_label"])

        for item in ax.get_xticklabels():
            item.set_fontsize(font_size["xtick_label"])

        for item in ax.get_yticklabels():
            item.set_fontsize(font_size["ytick_label"])

    if narrow:
        list(axes.values())[0].set_ylabel(
            list(axes.values())[0].get_ylabel(), fontsize=font_size["y_label"]
        )

    uxs.apply_darkmode_background(fig)

    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"parallelism-{save_filename}.png"
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_summary_graph(
    df_threads: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    num_threads: int | None = None,
    show_sum_of_other_threads: bool = False,
    landscape: bool = True,
    thread_censor_details: list[ThreadCensorRule] | None = None,
    thread_label_scale_factor: float = 1.0,
    dur_lim: float | None = None,
    title: str = "",
    filename: str | None = None,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
    print_values: bool = False,  # Prints raw values above each bar
    hide_plot: bool = False,
    per_process: bool = False,
) -> None:
    """
    Create a figure showing threads (or processes) in descending order based on their duration.
    The figure also shows the duration spent on each cluster for each thread/process.

    :df_threads:  The pandas dataframe with the data to plot.
                  Get this from pyfetto.perfetto_parser.complex.get_thread_time_and_cluster_residency_bounded!
                  For per-process view, first pass through aggregate_threads_by_process().
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :num_threads: The number of threads/processes to plot. If None, all will be plotted.
    :show_sum_of_other_threads: If True and num_threads is set, the rest will be summed up and plotted together.
    :landscape : If False, the figure will be vertical.
    :thread_censor_details: A list of rules (dict) for censoring threads details in the graph.
        Example:
            [
                {
                    "thread_search_string": "<StringToBeHidden>",
                    "substitute_string": "<ReplaceWithThisString>",
                    "substitute_whole_string": <bool>,
                },
            ]
        If substitute_whole_string is set to True:
            The whole thread name containing the thread_search_string will be replaced with the substitute_string.
        If substitute_whole_string is set to False:
            Only the thread_search_string will be replaced with the substitute_string.
    :thread_label_scale_factor: The scale factor to adjust the size of the thread labels.
    :dur_lim: The limit on the Duration axis.
    :title: The display title of the figure. Defaults to "Thread Summary" (or "Process Summary") if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :narrow: If True, the figure will be narrow.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :print_values: This prints the raw value above each of the bars.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    :per_process: If True, label bars by process name only (use with aggregate_threads_by_process output).
    """
    hide_plot = _handle_plot_display(hide_plot)

    if df_threads.empty:
        logging.warning("Unable to create thread summary graph, missing data")
        return

    # Take a local copy so that we don't alter the original
    df_threads = df_threads.copy()

    if thread_censor_details is None:
        thread_censor_details = []

    uxs = UxStyler()
    if darkmode:
        uxs.set_darkmode()

    label_kind = "Process" if per_process else "Thread"
    column_names_to_keep = [label_kind]

    NON_CLUSTER_COLS = {
        "process_name",
        "thread_name",
        "tid",
        "pid",
        "utid",
        "runtime_ns",
        "perc_of_bounds",
        "perc_of_cputime",
    }
    present_clusters = [c for c in df_threads.columns if c not in NON_CLUSTER_COLS]
    cluster_map = update_cluster_map(cluster_map, present_clusters=present_clusters)

    for cluster in cluster_map:
        new_column_name = cluster + " (s)"
        column_names_to_keep.append(new_column_name)
        df_threads[new_column_name] = (
            df_threads["runtime_ns"] * df_threads[cluster] / 100 / 1e9
        )
        df_threads.drop(columns=[cluster], inplace=True)

    if per_process:
        df_threads[label_kind] = df_threads["process_name"]
    else:
        df_threads[label_kind] = (
            df_threads["process_name"] + ":" + df_threads["thread_name"]
        )

    dur_label = "Duration (s)"
    dur_lim_s = dur_lim / 1000.0 if dur_lim else None

    df_threads = _select_top_threads(
        df_threads, num_threads, show_sum_of_other_threads, label_col=label_kind
    )

    if thread_censor_details:
        if not validate_rules(thread_censor_details):
            thread_censor_details = clean_rules(thread_censor_details)
            logging.warning(
                "Provided thread_censor_details is incomplete, ignoring broken rules"
            )
        df_threads = censor_thread_df(df_threads, label_kind, thread_censor_details)

    df_threads.drop(
        df_threads.columns.difference(column_names_to_keep), axis=1, inplace=True
    )

    df_threads = df_threads.set_index([label_kind])

    thread_figsize_scale_factor = 0.8
    figsize_thread_axis = thread_figsize_scale_factor * df_threads.shape[0]

    if narrow:
        figsize_dur_axis = 15
    else:
        figsize_dur_axis = 20

    thread_label_font_size = 20 * thread_label_scale_factor
    value_label_font_size = 20
    title_font_size = 35
    label_font_size = 24

    default_title = "Process Summary" if per_process else "Thread Summary"
    display_title, save_filename = _resolve_title_and_filename(
        title, filename, default_title
    )

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.set_title(f"{display_title}\n", fontsize=title_font_size)

    if len(cluster_map) > 3:
        colors = uxstyler.COL_PALETTE
    else:
        colors = [uxs.col_little, uxs.col_mid, uxs.col_elp]
    if landscape:
        df_threads.plot(
            kind="bar",
            stacked=True,
            color=colors,
            ax=ax,
            figsize=(figsize_thread_axis, figsize_dur_axis),
            width=0.75,
            linewidth=0,
        )
        if print_values:
            # Label total on top of each vertical stacked bar
            totals = df_threads.sum(axis=1)  # sum of each row
            # 'df_threads.index' matches bar positions from left to right
            for idx in range(len(totals)):
                total_value = totals.iloc[idx]
                # x-center of bar is idx, y-value for label is total_value
                ax.annotate(
                    f"{total_value:.0f}",
                    xy=(idx, total_value),
                    xytext=(0, 3),  # move label 3 points above the bar
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=value_label_font_size - 4,
                )

        ax.set_xlabel(xlabel=label_kind, fontdict={"fontsize": label_font_size})
        ax.tick_params(
            axis="x", which="major", labelsize=thread_label_font_size, labelrotation=60
        )
        ax.set_ylabel(dur_label, fontdict={"fontsize": label_font_size})
        if dur_lim_s:
            ax.set_ylim(0, dur_lim_s)
        _apply_seconds_on_duration_axis(ax, "y", dur_lim_s)
    else:
        df_threads = df_threads[::-1]
        df_threads.plot(
            kind="barh",
            stacked=True,
            color=colors,
            ax=ax,
            figsize=(figsize_dur_axis, figsize_thread_axis),
            width=0.75,
            linewidth=0,
        )
        if print_values:
            # Label total on the right side of each horizontal stacked bar
            # Because we reversed 'df_threads', the first bar corresponds to the last row
            totals = df_threads.sum(axis=1)
            # We'll iterate over row indices from 0..N-1 (top to bottom in the final plot).
            for idx in range(len(totals)):
                total_value = totals.iloc[idx]
                # The bar's y-center is idx, x-value is total_value
                ax.annotate(
                    f"{total_value:.0f}",
                    xy=(total_value, idx),
                    xytext=(3, 0),  # shift label slightly to the right
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=value_label_font_size - 4,
                )

        ax.set_xlabel(dur_label, fontdict={"fontsize": label_font_size})
        ax.tick_params(axis="x", which="major", labelsize=value_label_font_size)
        ax.set_ylabel(label_kind, fontdict={"fontsize": label_font_size})
        if dur_lim_s:
            ax.set_xlim(0, dur_lim_s)
        _apply_seconds_on_duration_axis(ax, "x", dur_lim_s)

    ax.tick_params(axis="y", which="major", labelsize=value_label_font_size)
    legend = ax.legend(fontsize=label_font_size)

    uxs.apply_darkmode_background(fig, ax, legend)

    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        prefix = "process_summary" if per_process else "thread_summary"
        savename = Path(savepath) / f"{prefix}-{save_filename}.png"
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_freq_summary_graph(
    df_thread: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    freq_ranges_mhz: list[OptionalFrequencyRangeMhz],
    num_threads: int | None = None,
    show_sum_of_other_threads: bool = False,
    show_unknown_freq: bool = False,
    landscape: bool = True,
    thread_censor_details: list[ThreadCensorRule] | None = None,
    thread_label_scale_factor: float = 1.0,
    dur_lim: float | None = None,
    title: str = "",
    filename: str | None = None,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
    hide_plot: bool = False,
) -> None:
    """
    Create a figure showing threads in descending order based on their duration.
    The figure also shows the duration and frequency spent on each cluster for each thread.

    :df_thread:  The pandas.DataFrame with the data to plot.
                  Get this from pyfetto.perfetto_parser.complex.get_thread_time_and_freq_cluster_residency_bounded!
                  Raw frequency values from that parser output are in kHz and are converted locally for plotting.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :freq_ranges_mhz: A list of per-cluster frequency ranges in MHz. Each entry may be
                      a ``(min_freq_mhz, max_freq_mhz)`` tuple or ``None`` if no explicit
                      range is available for that cluster.
    :num_threads: The number of threads to plot. If None, all threads will be plotted.
    :show_sum_of_other_threads: If True and num_threads is set, the rest of the threads will be summed up and plotted together.
    :show_unknown_freq: If True, unknown frequency periods are shown as hatched segments at the top of each cluster section.
    :landscape: If False, the figure will be vertical.
    :thread_censor_details: A list of rules (dict) for censoring threads details in the graph.
        Example:
            [
                {
                    "thread_search_string": "<StringToBeHidden>",
                    "substitute_string": "<ReplaceWithThisString>",
                    "substitute_whole_string": <bool>,
                },
            ]
        If substitute_whole_string is set to True:
            The whole thread name containing the thread_search_string will be replaced with the substitute_string.
        If substitute_whole_string is set to False:
            Only the thread_search_string will be replaced with the substitute_string.
    :thread_label_scale_factor: The scale factor to adjust the size of the thread labels.
    :title: The display title of the figure. Defaults to "Thread Frequency Summary" if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :dur_lim: The limit on the Duration axis.
    :narrow: If True, the figure will be narrow.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    """
    hide_plot = _handle_plot_display(hide_plot)

    if thread_censor_details is None:
        thread_censor_details = []

    df_input = df_thread.copy()

    if df_input.empty:
        logging.error("Provided df_thread does not contain any information")
        return

    # Report unknown frequencies (kept for diagnostics, no longer filtered)
    active_dur = sum(df_input["dur_ns"])
    unknown_active_dur = sum(
        df_input[df_input["freq_khz"] == UNKNOWN_FREQ_VALUE]["dur_ns"]
    )
    unknown_perc = unknown_active_dur / active_dur * 100.0
    if unknown_perc == 100.0:
        logging.error("Provided df_thread contains only unknown frequencies")
        return
    elif unknown_perc > 0.0:
        logging.warning(f"Active duration with unknown frequency: {unknown_perc:.2f}%")
    elif unknown_perc < 0.0:
        logging.error(
            "Impossible condition, unknown duration percentage calculated is not valid"
        )
        return
    df_all_threads = df_input

    # Choose number of threads and make rest-of rows
    SUM_OF_OTHER_THREADS_PROCESS_NAME = "Sum Of Other Threads"
    SUM_OF_OTHER_THREADS_THREAD_NAME = ""
    SUM_OF_OTHER_THREADS_TID = -1
    SUM_OF_OTHER_THREADS_PID = -1
    SUM_OF_OTHER_THREADS_UTID = -1
    t_df_thread_dur = (
        df_input[["process_name", "thread_name", "tid", "pid", "utid", "dur_ns"]]
        .groupby(by=["process_name", "thread_name", "tid", "pid", "utid"])
        .sum()
    )
    t_df_thread_dur = t_df_thread_dur.reset_index()
    t_df_thread_dur = t_df_thread_dur.sort_values("dur_ns", ascending=False)
    t_df_thread_dur = t_df_thread_dur.reset_index(drop=True)

    if num_threads is not None:
        if num_threads <= 0:
            logging.error("Provided num_threads is less than 0")
            return
        elif num_threads >= t_df_thread_dur.index.size:
            logging.warning(
                "Provided num_threads is more than the present number of threads"
            )
            num_threads = t_df_thread_dur.index.size
            show_sum_of_other_threads = False
        else:
            t_df_thread_dur = t_df_thread_dur.loc[0 : num_threads - 1, :]
    else:
        show_sum_of_other_threads = False

    idx_dur_filtered = t_df_thread_dur.set_index(
        ["process_name", "thread_name", "tid", "pid", "utid"]
    ).index
    t_idx_all_threads = df_all_threads.set_index(
        ["process_name", "thread_name", "tid", "pid", "utid"]
    ).index
    df_num_filtered = df_all_threads[t_idx_all_threads.isin(idx_dur_filtered)]

    if show_sum_of_other_threads:
        t_df_rest = df_all_threads[~t_idx_all_threads.isin(idx_dur_filtered)]
        t_df_rest = (
            t_df_rest[["cluster", "freq_khz", "dur_ns"]]
            .groupby(["cluster", "freq_khz"])
            .sum()
        )
        t_df_rest = t_df_rest.reset_index()
        t_df_rest.loc[:, "process_name"] = SUM_OF_OTHER_THREADS_PROCESS_NAME
        t_df_rest.loc[:, "thread_name"] = SUM_OF_OTHER_THREADS_THREAD_NAME
        t_df_rest.loc[:, "tid"] = SUM_OF_OTHER_THREADS_TID
        t_df_rest.loc[:, "pid"] = SUM_OF_OTHER_THREADS_PID
        t_df_rest.loc[:, "utid"] = SUM_OF_OTHER_THREADS_UTID
        t_df_rest = t_df_rest[
            [
                "process_name",
                "thread_name",
                "tid",
                "pid",
                "utid",
                "cluster",
                "freq_khz",
                "dur_ns",
            ]
        ]
        df_num_filtered = pd.concat([df_num_filtered, t_df_rest])

    # Censor threads
    df_thread_censored = df_num_filtered.copy()
    df_thread_censored.loc[:, "thread"] = ":"
    df_thread_censored.loc[:, "thread"] = (
        df_thread_censored["process_name"]
        + df_thread_censored["thread"]
        + df_thread_censored["thread_name"]
    )
    if thread_censor_details:
        if not validate_rules(thread_censor_details):
            thread_censor_details = clean_rules(thread_censor_details)
            logging.warning(
                "Provided thread_censor_details is incomplete, ignoring broken rules"
            )
        df_thread_censored = censor_thread_df(
            df_thread_censored, "thread", thread_censor_details
        )

    # Build cumulative dataframe
    cluster_freqs = []
    for cluster_name in cluster_map.keys():
        t_df_cluster = df_thread_censored[df_thread_censored["cluster"] == cluster_name]
        t_list_freq_khz = t_df_cluster["freq_khz"].unique().tolist()
        t_list_freq_khz.sort()
        cluster_freqs.append(t_list_freq_khz)

    idx_dur_filtered_list = idx_dur_filtered.to_list()
    if show_sum_of_other_threads:
        idx_dur_filtered_list.append(
            (
                SUM_OF_OTHER_THREADS_PROCESS_NAME,
                SUM_OF_OTHER_THREADS_THREAD_NAME,
                SUM_OF_OTHER_THREADS_TID,
                SUM_OF_OTHER_THREADS_PID,
                SUM_OF_OTHER_THREADS_UTID,
            )
        )

    dfdata_plot = []
    for process_name, thread_name, tid, pid, utid in idx_dur_filtered_list:
        t_df_thread_iter = df_thread_censored[
            (df_thread_censored["process_name"] == process_name)
            & (df_thread_censored["thread_name"] == thread_name)
            & (df_thread_censored["tid"] == tid)
            & (df_thread_censored["pid"] == pid)
            & (df_thread_censored["utid"] == utid)
        ].copy()

        t_list_thread_label_iter = t_df_thread_iter["thread"].unique().tolist()
        t_str_thread_label_iter = None
        if len(t_list_thread_label_iter) == 1:
            t_str_thread_label_iter = t_list_thread_label_iter[0]
        else:
            logging.error(
                "Error within df_thread, more than 1 thread_label combination exists for a thread"
            )
            return

        t_dfcols_all_freq_iter = ["thread", "cluster", "freq_khz", "dur_s"]
        t_dfdata_all_freq_iter = []
        for cluster_name, freqs_khz in zip(cluster_map.keys(), cluster_freqs):
            # Sort known freqs first, unknown last (so unknown gets top of cumsum)
            if show_unknown_freq:
                sorted_freqs_khz = [f for f in freqs_khz if f != UNKNOWN_FREQ_VALUE] + [
                    f for f in freqs_khz if f == UNKNOWN_FREQ_VALUE
                ]
            else:
                sorted_freqs_khz = [f for f in freqs_khz if f != UNKNOWN_FREQ_VALUE]
            for freq_khz in sorted_freqs_khz:
                t_df_freq_iter = t_df_thread_iter[
                    (t_df_thread_iter["cluster"] == cluster_name)
                    & (t_df_thread_iter["freq_khz"] == freq_khz)
                ]
                if t_df_freq_iter.empty:
                    t_dfdata_all_freq_iter.append(
                        [t_str_thread_label_iter, cluster_name, freq_khz, 0]
                    )
                elif t_df_freq_iter.index.size == 1:
                    t_dfdata_all_freq_iter.append(
                        [
                            t_str_thread_label_iter,
                            cluster_name,
                            freq_khz,
                            t_df_freq_iter.loc[:, "dur_ns"].iat[0] / 1e9,
                        ]
                    )
                else:
                    logging.error(
                        "Error within df_thread, more than 1 cluster/frequency combination exists for a thread"
                    )
                    return

        t_df_all_freq_iter = pd.DataFrame(
            columns=t_dfcols_all_freq_iter, data=t_dfdata_all_freq_iter
        )
        t_df_cum_iter = t_df_all_freq_iter
        t_df_cum_iter.loc[:, "dur_cum_s"] = t_df_all_freq_iter["dur_s"].cumsum()
        t_df_cum_iter = t_df_cum_iter[["thread", "cluster", "freq_khz", "dur_cum_s"]]
        dfdata_plot.append(t_df_cum_iter)

    df_plot = pd.concat(dfdata_plot)

    # Prep info for plotting, includes:
    # 1. Make cluster sequence and frequencies
    # 2. Make colour schemes and colorbars
    PLOT_CLUSTER_NUMBER = [2, 3, 4]

    cluster_seq = [key for key in cluster_map.keys()]
    r_cluster_seq = [key for key in cluster_map.keys()]
    r_cluster_seq.reverse()

    r_cluster_freqs = []
    for freqs in cluster_freqs:
        rfreqs = freqs.copy()
        rfreqs.sort(reverse=True)
        r_cluster_freqs.append(rfreqs)
    r_cluster_freqs.reverse()

    freq_ranges_khz = [
        None
        if freq_range_mhz is None
        else tuple(freq_mhz * 1000.0 for freq_mhz in freq_range_mhz)
        for freq_range_mhz in freq_ranges_mhz
    ]
    r_freq_ranges_khz = freq_ranges_khz.copy()
    r_freq_ranges_khz.reverse()

    uxs = UxStyler()
    uxs.set_darkmode(darkmode)

    cluster_count = len(cluster_map)
    if cluster_count in PLOT_CLUSTER_NUMBER:
        if cluster_count == 2:
            cb_padding = [-0.04, 0.01]
            cb_col = [uxs.col_little, uxs.col_mid]
        elif cluster_count == 3:
            cb_padding = [-0.04, -0.03, 0.01]
            cb_col = [uxs.col_little, uxs.col_mid, uxs.col_big]
        elif cluster_count == 4:
            cb_padding = [-0.04, -0.03, -0.015, 0.01]
            cb_col = uxstyler.palette_mod(cluster_count)
    else:
        logging.warning(
            "Provided number of cluster has not been used before, colorbars may end up in weird places"
        )
        cb_padding = [0.05 for _ in range(cluster_count)]
        cb_col = uxstyler.palette_mod(cluster_count)

    cluster_colormap = []
    for i, col in enumerate(cb_col):
        cluster_colormap.append(
            mpl.colors.LinearSegmentedColormap.from_list(
                name=f"cmap{i}", colors=["#ffffff", col]
            )
        )
    r_cluster_colormap = cluster_colormap
    r_cluster_colormap.reverse()

    CMAP_FLOOR = 0.25  # minimum colormap position to avoid near-white segments

    def select_color(
        val: float, max_: float, min_: float, cmap: Colormap
    ) -> str | tuple:
        if val == UNKNOWN_FREQ_VALUE:
            return UNKNOWN_FREQ_COLOUR
        if max_ == min_:
            return cmap(1.0)
        norm = (val - min_) / (max_ - min_)
        norm = min(max(norm, 0.0), 1.0)
        norm = CMAP_FLOOR + (1.0 - CMAP_FLOOR) * norm
        return cmap(norm)

    # Calculate graph dimensions
    dur_axis_width = (
        uxstyler.FIG_WIDTH_FULL if not narrow else uxstyler.FIG_WIDTH_2THIRD
    )
    thread_scaling_factor = 1
    thread_axis_width = len(set(df_plot["thread"])) * thread_scaling_factor * 0.5

    if not landscape:
        fig, ax = plt.subplots(figsize=(dur_axis_width, thread_axis_width))
    else:
        fig, ax = plt.subplots(figsize=(thread_axis_width, dur_axis_width))

    # Plot stacked bar chart (cumsum-based overlapping bars, plotted largest first)
    for _cluster, _freqs_khz, _cmap, _freq_range_khz, _col in zip(
        r_cluster_seq,
        r_cluster_freqs,
        r_cluster_colormap,
        r_freq_ranges_khz,
        list(reversed(cb_col)),
    ):
        if _freq_range_khz is None:
            range_min, range_max = (0, 0)
        else:
            try:
                range_min, range_max = _freq_range_khz
            except (TypeError, ValueError):
                range_min, range_max = (0, 0)

        # Unknown freq first (largest cumsum = tallest bar, acts as background)
        if show_unknown_freq and UNKNOWN_FREQ_VALUE in _freqs_khz:
            pdf = df_plot[
                (df_plot["cluster"] == _cluster)
                & (df_plot["freq_khz"] == UNKNOWN_FREQ_VALUE)
            ].reset_index()
            if not landscape:
                sns.barplot(
                    ax=ax,
                    x=pdf["dur_cum_s"],
                    y=pdf.index,
                    color=UNKNOWN_FREQ_COLOUR,
                    linewidth=0,
                    width=0.75,
                    saturation=1,
                    orient="h",
                )
            else:
                sns.barplot(
                    ax=ax,
                    y=pdf["dur_cum_s"],
                    x=pdf.index,
                    color=UNKNOWN_FREQ_COLOUR,
                    linewidth=0,
                    width=0.75,
                    saturation=1,
                    orient="v",
                )
            for patch in ax.containers[-1]:
                patch.set_facecolor(UNKNOWN_FREQ_COLOUR)
                patch.set_hatch(UNKNOWN_FREQ_HATCH)
                patch.set_edgecolor(_col)

        # Known freqs painted on top (ascending cumsum, each covers the previous)
        for _freq_khz in _freqs_khz:
            if _freq_khz == UNKNOWN_FREQ_VALUE:
                continue
            pdf = df_plot[
                (df_plot["cluster"] == _cluster) & (df_plot["freq_khz"] == _freq_khz)
            ].reset_index()
            if not landscape:
                sns.barplot(
                    ax=ax,
                    x=pdf["dur_cum_s"],
                    y=pdf.index,
                    color=select_color(_freq_khz, range_max, range_min, _cmap),
                    linewidth=0,
                    width=0.75,
                    saturation=1,
                    orient="h",
                )
            else:
                sns.barplot(
                    ax=ax,
                    y=pdf["dur_cum_s"],
                    x=pdf.index,
                    color=select_color(_freq_khz, range_max, range_min, _cmap),
                    linewidth=0,
                    width=0.75,
                    saturation=1,
                    orient="v",
                )

    if not landscape:
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels(pdf["thread"])
        ax.tick_params(axis="y", labelsize=12 * thread_label_scale_factor)
        plt.grid(axis="y")
    else:
        ax.set_xticks(ax.get_xticks())
        ax.set_xticklabels(pdf["thread"], rotation=90)
        ax.tick_params(axis="x", labelsize=12 * thread_label_scale_factor)
        plt.grid(visible=True, axis="both")

    # Plot colorbar
    FREQ_DISP_FACTOR = 1e-6
    FREQ_ROUNDING_FACTOR = 3
    LABEL_FONT_SIZE = 16  # create_thread_summary_graph uses 24, but size does not match

    cluster_freq_list = {}
    for cluster, present_freqs_khz, range_freqs_khz in zip(
        cluster_seq, cluster_freqs, freq_ranges_khz
    ):
        # Exclude unknown freq from the colour bar range
        known_present_khz = [f for f in present_freqs_khz if f != UNKNOWN_FREQ_VALUE]
        if range_freqs_khz is None:
            freq_list_khz = known_present_khz
        else:
            freq_list_khz = [*known_present_khz, *range_freqs_khz]
        freq_list = [
            round(f * FREQ_DISP_FACTOR, FREQ_ROUNDING_FACTOR) for f in freq_list_khz
        ]
        freq_list = list(set(freq_list))
        freq_list.sort()
        cluster_freq_list[cluster] = freq_list

    for i, (_cluster, _cmap, _pad) in enumerate(
        zip(r_cluster_seq, r_cluster_colormap, cb_padding)
    ):
        _min_freq = min(cluster_freq_list[_cluster])
        _max_freq = max(cluster_freq_list[_cluster])

        _colors = [
            (0, select_color(_min_freq, _max_freq, _min_freq, _cmap)),
            (1, select_color(_max_freq, _max_freq, _min_freq, _cmap)),
        ]

        _cm = mpl.colors.LinearSegmentedColormap.from_list("0", _colors)
        _norm = mpl.colors.Normalize(vmin=_min_freq, vmax=_max_freq)
        _sm = plt.cm.ScalarMappable(cmap=_cm, norm=_norm)

        _ticks = [_min_freq + (_max_freq - _min_freq) / 9 * i for i in range(10)]

        if not landscape:
            _cb = ax.figure.colorbar(
                _sm,
                ax=ax,
                pad=_pad,
                drawedges=False,
                aspect=(30 / 29 if not narrow else 3 / 2) * len(set(df_plot["thread"])),
                ticks=_ticks,
                format="%.2f",
            )

            if i == 0:
                _cb.ax.set_ylabel("Frequency (GHz)", fontsize=LABEL_FONT_SIZE)
        else:
            _cb = ax.figure.colorbar(
                _sm,
                ax=ax,
                pad=_pad,
                drawedges=False,
                aspect=(30 / 29 if not narrow else 3 / 2) * len(set(df_plot["thread"])),
                ticks=_ticks,
                format="%.2f",
                location="top",
            )

            if i == 0:
                _cb.ax.set_xlabel("Frequency (GHz)", fontsize=LABEL_FONT_SIZE)

    # Plot legend
    legend_list = []
    for _cluster, _col in zip(cluster_seq, cb_col):
        _patch = mpl.patches.Patch(facecolor=_col, label=_cluster)
        legend_list.append(_patch)

    if show_unknown_freq and unknown_perc > 0.0:
        legend_list.append(
            mpl.patches.Patch(
                facecolor=UNKNOWN_FREQ_COLOUR,
                hatch=UNKNOWN_FREQ_HATCH,
                edgecolor="grey",
                label="Unknown freq",
            )
        )

    if not landscape:
        legend = ax.legend(handles=legend_list, fontsize="small")
    else:
        legend = ax.legend(handles=legend_list, fontsize="small")
    uxs.apply_darkmode_background(fig, ax, legend)

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "Thread Frequency Summary"
    )

    # Plot titles and labels
    dur_lim_s = dur_lim / 1000.0 if dur_lim else None
    if not landscape:
        pad_title = None
        plt.xlabel("Duration (s)", fontsize=LABEL_FONT_SIZE)
        plt.ylabel("Threads", fontsize=LABEL_FONT_SIZE)
        if dur_lim_s:
            ax.set_xlim(0, dur_lim_s)
        _apply_seconds_on_duration_axis(ax, "x", dur_lim_s)
    else:
        pad_title = max(67.5 * len(cluster_seq), 110)
        plt.ylabel("Duration (s)", fontsize=LABEL_FONT_SIZE)
        plt.xlabel("Threads", fontsize=LABEL_FONT_SIZE)
        if dur_lim_s:
            ax.set_ylim(0, dur_lim_s)
        _apply_seconds_on_duration_axis(ax, "y", dur_lim_s)

    plt.title(display_title, pad=pad_title, fontsize=LABEL_FONT_SIZE)

    # Show and save figure
    if not hide_plot:
        plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"thread_freq-{save_filename}.png"
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_summary_comparison_graph(
    df_comparison: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    num_threads: int | None = None,
    show_sum_of_other_threads: bool = False,
    landscape: bool = True,
    thread_censor_details: list[ThreadCensorRule] | None = None,
    interposed_bars: bool = True,
    max_bar_span: float = 0.60,
    bar_span_delta: float = 0.30,
    bar_alpha: float = 0.5,
    title: str = "",
    annotate_diffs: bool = True,
    dur_lim: float | None = None,
    display_dur_axis_labels_in_seconds: bool = True,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
    filename: str = "comparison",
    hide_plot: bool = False,
) -> None:
    """
    Create a figure showing threads in descending order based on their duration.
    The figure also shows the duration spent on each cluster for each thread.

    :df_comparison:  The pandas.DataFrame with the data to plot.
                  Get this from pyfetto.perfetto_parser.complex.get_comparison_thread_time_and_cluster_residency_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :num_threads: (Optional) The number of threads to plot. If None, all threads will be plotted.
    :show_sum_of_other_threads: (default: False) If True and num_threads is set, the rest of the threads will be summed up and plotted together.
    :landscape: (default: True) If False, the figure will be vertical.
    :thread_censor_details: (Optional) A list of rules (dict) for censoring threads details in the graph.
        Example:
            [
                {
                    "thread_search_string": "<StringToBeHidden>",
                    "substitute_string": "<ReplaceWithThisString>",
                    "substitute_whole_string": <bool>,
                },
            ]
        If substitute_whole_string is set to True:
            The whole thread name containing the thread_search_string will be replaced with the substitute_string.
        If substitute_whole_string is set to False:
            Only the thread_search_string will be replaced with the substitute_string.
    :interposed_bars: (default: True) If True, the resulting graphs will have interposed (overlapping) bars for each trace.
        If False, the bars will be stacked side by side.
    :max_bar_span: (default: 0.6) The maximum thickness of a bar in the resulting graph. If `interposed_bars` is False, this thickness is divided among number of traces.
    :bar_span_delta: (default: 0.3) The difference in thickness between different category bars in a graph (for `interposed_bars` set to True).
    :bar_alpha: (default: 0.5) The transparency value of the bars.
    :title: (default: "") The suptitle of the figure.
    :annotate_diffs: (default: True) If True, plot will show differences annotated on the bars
    :dur_lim: (Optional) The limit on the Duration axis.
    :display_dur_axis_labels_in_seconds: (default: True) If True, duration axis data will be converted from ns to s for readability.
                Otherwise, the units on the duration axis will be converted from ns to ms.
    :narrow: (default: False) If True, the figure will be narrow.
    :transparent: (default: False) If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: (default: False) If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: (Optional) The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :filename: (default: "comparison") Custom filename (without extension) for the saved file.
    :hide_plot: (Optional) If False (default), display plot interactively. If True, only save to file.
    """
    hide_plot = _handle_plot_display(hide_plot)

    if df_comparison.empty:
        logging.warning("Unable to create thread comparison graph, missing data")
        return

    # Take a local copy so that we don't alter the original
    df_comparison = df_comparison.copy()

    if thread_censor_details is None:
        thread_censor_details = []

    uxs = UxStyler()
    if darkmode:
        uxs.set_darkmode()

    column_names_to_keep = ["Thread"]

    # finding present clusters by searching for diff columns
    DIFF = "_diff"
    present_clusters = []
    for column in df_comparison.columns:
        if DIFF in column:
            column_names_to_keep.append(column)
            present_clusters.append(column[: column.find(DIFF)])

    cluster_map = update_cluster_map(cluster_map, present_clusters=present_clusters)

    RUNTIME_NS = "runtime_ns"
    RUNTIME_MS = "runtime_ms"
    RUNTIME_S = "runtime_s"
    trace_names = [
        runtime_col[len(RUNTIME_NS) :]
        for runtime_col in df_comparison.columns
        if runtime_col.startswith(RUNTIME_NS)
    ]

    # keeping the runtimes of threads on each cluster
    runtime_columns = []
    for cluster in cluster_map:
        for trace_name in trace_names:
            runtime_columns.append(f"{cluster}{RUNTIME_NS}{trace_name}")

    column_names_to_keep.extend(runtime_columns)

    # Combine process and thread names into single column
    df_comparison["Thread"] = (
        df_comparison["process_name"] + ":" + df_comparison["thread_name"]
    )

    if display_dur_axis_labels_in_seconds:
        dur_label = "Duration (s)"
        runtime_unit = RUNTIME_S
    else:
        dur_label = "Duration (ms)"
        runtime_unit = RUNTIME_MS

    if display_dur_axis_labels_in_seconds:
        # converting runtime nanoseconds to seconds
        for cluster in cluster_map:
            for trace_name in trace_names:
                runtime_seconds_col = f"{cluster}{RUNTIME_S}{trace_name}"
                column_names_to_keep.append(runtime_seconds_col)
                df_comparison[runtime_seconds_col] = (
                    df_comparison[f"{cluster}{RUNTIME_NS}{trace_name}"] / 1e9
                )
    else:
        for cluster in cluster_map:
            for trace_name in trace_names:
                runtime_ms_col = f"{cluster}{RUNTIME_MS}{trace_name}"
                column_names_to_keep.append(runtime_ms_col)
                df_comparison[runtime_ms_col] = (
                    df_comparison[f"{cluster}{RUNTIME_NS}{trace_name}"] / 1e6
                )

    df_comparison = _select_top_threads(
        df_comparison, num_threads, show_sum_of_other_threads
    )

    if thread_censor_details:
        if not validate_rules(thread_censor_details):
            thread_censor_details = clean_rules(thread_censor_details)
            logging.warning(
                "Provided thread_censor_details is incomplete, ignoring broken rules"
            )
        df_comparison = censor_thread_df(df_comparison, "Thread", thread_censor_details)

    df_comparison.drop(
        df_comparison.columns.difference(column_names_to_keep), axis=1, inplace=True
    )

    # reversing the order so that plot shows maximum runtime at the top
    df_comparison = df_comparison[::-1]

    labels = df_comparison["Thread"]

    df_comparison = df_comparison.set_index(["Thread"])

    clusters = list(cluster_map.keys())

    _create_comparison_chart_helper(
        comparison_df=df_comparison,
        categories=clusters,
        absolute_col_format_str=f"{{category}}{runtime_unit}{{trace_name}}",
        diff_col_format_str=f"{{category}}{DIFF}",
        trace_names=trace_names,
        value_tick_labels=labels,
        dur_axis_title=dur_label,
        value_axis_title="Threads",
        landscape=landscape,
        interposed_bars=interposed_bars,
        max_bar_span=max_bar_span,
        bar_span_delta=bar_span_delta,
        bar_alpha=bar_alpha,
        annotate_diffs=annotate_diffs,
        annotate_str_func=lambda diff: f"{diff / 1e9:+.2f} s",
        value_figsize_scale_factor=0.6,
        dur_lim=dur_lim,
        title=title,
        narrow=narrow,
        darkmode=darkmode,
        transparent=transparent,
        savepath=savepath,
        save_filename=f"thread_comparison-{filename}",
        hide_plot=hide_plot,
    )


def create_freq_and_idle_comparison_graph(
    comparison_breakdown: dict[str, pd.DataFrame],
    landscape: bool = True,
    dur_lim: float | None = None,
    interposed_bars: bool = True,
    max_bar_span: float = 0.60,
    bar_span_delta: float = 0.30,
    bar_alpha: float = 0.5,
    title: str = "",
    annotate_diffs: bool = True,
    narrow: bool = False,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
    filename: str = "comparison",
    hide_plot: bool = False,
) -> None:
    """
    Create a figure showing comparison differences in duration for frequencies in descending order.
    The figure also shows the absolute duration spent at each frequency.

    :comparison_breakdown: The dictionary of pandas.Dataframes obtained from pyfetto.perfetto_parser.complex.get_comparison_for_idle_and_frequency_breakdown_bounded!
    :landscape: (default: True) If False, the figure will be vertical.
    :interposed_bars: (default: True) If True, the resulting graphs will have interposed (overlapping) bars for each trace.
        If False, the bars will be stacked side by side.
    :max_bar_span: (default: 0.6) The maximum thickness of a bar in the resulting graph. If `interposed_bars` is False, this thickness is divided among number of traces.
    :bar_span_delta:(default: 0.3) The difference in thickness between different category bars in a graph (for `interposed_bars` set to True).
    :bar_alpha: (default: 0.5) The transparency value of the bars.
    :title: (default: "") The suptitle of the figure.
    :annotate_diffs: (default: True) If True, plot will show differences annotated on the bars
    :dur_lim: (Optional) The limit on the Duration axis.
    :narrow: (default: False) If True, the figure will be narrow.
    :transparent: (default: False) If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: (default: False) If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: (default: False) The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :filename: (default: "comparison") Custom filename (without extension) for the saved file.
    :hide_plot: (Optional) If False (default), display plot interactively. If True, only save to file.
    """
    CPU_ID = "cpu_id"
    NAME = "name"
    VALUE = "value"
    CPU_IDLE = "cpuidle"
    STR_VALUE = f"str_{VALUE}"

    groups = sorted(comparison_breakdown[CPU_ID].dropna().unique().tolist())

    DUR_NS = "dur_ns"
    DUR_S = "dur_s"
    DIFF = "_diff"

    trace_name_cols = [
        trace_name_col
        for trace_name_col in comparison_breakdown.columns
        if trace_name_col.startswith(DUR_NS) and not trace_name_col.endswith(DIFF)
    ]

    trace_names = [
        trace_name_col[trace_name_col.find(DUR_NS) + len(DUR_NS) :]
        for trace_name_col in trace_name_cols
    ]

    comparison_breakdown = comparison_breakdown.copy()
    for trace_name in trace_names:
        comparison_breakdown[f"{DUR_S}{trace_name}"] = (
            comparison_breakdown[f"{DUR_NS}{trace_name}"] / 1e9
        )
    comparison_breakdown[f"{DUR_S}{DIFF}"] = (
        comparison_breakdown[f"{DUR_NS}{DIFF}"] / 1e9
    )

    if STR_VALUE not in comparison_breakdown.columns:
        comparison_breakdown[STR_VALUE] = None

    idle_indices = comparison_breakdown[NAME] == CPU_IDLE
    unknown_freq_indices = ~idle_indices & (
        comparison_breakdown[VALUE].astype(float) == UNKNOWN_FREQ_VALUE
    )
    active_indices = ~idle_indices & ~unknown_freq_indices

    freq_ghz = comparison_breakdown.loc[active_indices, VALUE].astype(float) / 1_000_000
    comparison_breakdown.loc[active_indices, STR_VALUE] = freq_ghz.map(
        lambda val: f"{val:.2f}"
    )
    comparison_breakdown.loc[idle_indices, STR_VALUE] = (
        comparison_breakdown.loc[idle_indices, VALUE]
        .astype(float)
        .astype(int)
        .map(lambda val: f"Idle State {val}")
    )
    comparison_breakdown.loc[unknown_freq_indices, STR_VALUE] = "Unknown"

    # sorting according to frequency values, ascending to have max runtime at top
    # (sort within each cpu_id; using a stable sort helps keep any ties deterministic)
    comparison_breakdown.sort_values(
        by=[CPU_ID, VALUE], inplace=True, ascending=True, kind="mergesort"
    )
    comparison_breakdown.reset_index(drop=True, inplace=True)

    dur_label = "Duration (s)"

    # creating a dict of labels (kept because helper expects it; this is derived from the single DF)
    freq_labels_dict = {}
    for group in groups:
        freq_labels_dict[group] = comparison_breakdown.loc[
            comparison_breakdown[CPU_ID] == group, STR_VALUE
        ]

    _create_comparison_chart_helper(
        comparison_df=None,
        categories=groups,
        absolute_col_format_str=f"{DUR_S}{{trace_name}}",
        diff_col_format_str=f"{DUR_S}{DIFF}",
        trace_names=trace_names,
        value_tick_labels=None,
        dur_axis_title=dur_label,
        value_axis_title="Frequency (GHz)",
        separate_category_plotting=True,
        freq_comparison_df=comparison_breakdown,
        value_tick_labels_dict=freq_labels_dict,
        landscape=landscape,
        interposed_bars=interposed_bars,
        max_bar_span=max_bar_span,
        bar_span_delta=bar_span_delta,
        bar_alpha=bar_alpha,
        annotate_diffs=annotate_diffs,
        annotate_str_func=lambda diff: f"{diff:+.2f} s",
        value_figsize_scale_factor=0.6,
        dur_lim=dur_lim,
        title=title,
        narrow=narrow,
        darkmode=darkmode,
        transparent=transparent,
        savepath=savepath,
        save_filename=f"freq_comparison-{filename}",
        hide_plot=hide_plot,
    )


def _create_comparison_chart_helper(
    comparison_df: pd.DataFrame,
    categories: list[str],
    absolute_col_format_str: str,
    diff_col_format_str: str,
    trace_names: list[str],
    value_tick_labels: list[str] | None,
    dur_axis_title: str,
    value_axis_title: str,
    *,
    separate_category_plotting: bool = False,
    freq_comparison_df: pd.DataFrame | None = None,
    value_tick_labels_dict: dict[str, list[str]] | None = None,
    landscape: bool = True,
    interposed_bars: bool = True,
    max_bar_span: float = 0.6,
    bar_span_delta: float = 0.3,
    bar_alpha: float = 0.5,
    title: str = "Comparison graph",
    annotate_diffs: bool = True,
    annotate_str_func: Callable[[float], str] = lambda val: str(val),
    value_figsize_scale_factor: float = 0.6,
    title_font_size: int = 35,
    subtitle_font_size: int = 30,
    label_font_size: int = 24,
    value_label_font_size: int = 20,
    dur_lim: float | None = None,
    narrow: bool = True,
    darkmode: bool = False,
    transparent: bool = False,
    savepath: str | None = None,
    save_filename: str = "comparison_savefile",
    hide_plot: bool = False,
) -> None:
    """Helper function to draw comparison graphs for create_freq_and_idle_comparison_graph
       and create_thread_summary_comparison_graph.
       Depending on the value of `separate_category_plotting`, the following arguments need to be passed:
            If False:
                - `comparison_df`
                - `value_tick_labels`
            If True:
                - `freq_comparison_df`
                - `value_tick_labels_dict`


    :comparison_df: The pandas.Dataframe to plot the comparison graph.
    :categories: The names of each subplot (e.g. cluster names).
    :absolute_col_format_str: A format string template that forms the absolute quantity column name for the corresponding group and trace_name
        when that group and trace_name argument is passed.
    :diff_col_format_str: A format string template that forms the difference column name for the corresponding group and trace_name when
        that group and trace_name argument is passed.
    :trace_names: The trace names for each respective trace as found in `comparison_df`'s columns.
    :value_tick_labels: The labels to identify the ticks along the axis of the quantity to plot (e.g. Threads/Frequencies).
        These labels should be the same length as `comparison_df`, and have the same ordering.
    :dur_axis_title: The title for the duration axis.
    :value_axis_title: The title for the value axis.
    :separate_category_plotting: (default: False) If True, then data will be taken from `freq_comparison_df` and plotted on each subplot according to each cpu_id in the DataFrame.
        This option does not use any axis sharing, creating separate side by side plots for different values per category.
    :freq_comparison_df: (default: None) Used if `separate_category_plotting` is set to True. A dataframe including each category in `categories`.
    :value_tick_labels_dict: (default: None) Used if `separate_category_plotting` is set to True. A dict consisting of value labels for each category in `categories`.
    :landscape: If False, the figure will be vertical.
    :interposed_bars: (default: True) If True, the resulting graphs will have interposed (overlapping) bars for each trace.
        If False, the bars will be stacked side by side.
    :max_bar_span: (default: 0.6) The maximum thickness of a bar in the resulting graph. If `interposed_bars` is False, this thickness is divided among number of traces.
    :bar_span_delta: (default: 0.3) The difference in thickness between different category bars in a graph (for `interposed_bars` set to True).
    :bar_alpha: (default: 0.5) The transparency value of the bars.
    :title: (default: "Comparison graph") The suptitle of the figure.
    :annotate_diffs: (default: True) If True, plot will show differences annotated on the bars
    :annotate_str_func: (default: str) A function applied to the difference value to make it more readable when annotating.
    :value_figsize_scale_factor: (default: 0.6) The factor with which to scale the value axis of the plot according to the
        length of `comparison_df`.
    :title_font_size: (default: 35) font size for the title for the figure.
    :subtitle_font_size: (default: 30) font size for the title for each subplot.
    :label_font_size: (default: 24) font size for the duration labels.
    :value_label_font_size: (default: 20) font size for the value labels.
    :dur_lim: (Optional) The limit on the Duration axis.
    :narrow: (default: False) If True, the figure will be narrow.
    :transparent: (default: False) If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: (default: False) If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: (Optional) The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :save_filename: (default: "comparison_savefile") The name of the file (without extension) being saved.
    :hide_plot: (Optional) If False (default), display plot interactively. If True, only save to file.
    """
    # separate_category_plotting is False by default and currently is only passed in as True from create_freq_and_idle_comparison_graph to create a freq/idle residency comparison chart
    if separate_category_plotting:
        if freq_comparison_df is None or value_tick_labels_dict is None:
            logging.error(
                "Separate category plotting requires freq_comparison_df and value_tick_labels_dict"
            )

        max_value_length = 0
        for category in categories:
            df = freq_comparison_df[freq_comparison_df["cpu_id"] == category]
            max_value_length = max(max_value_length, len(df))
    else:
        if comparison_df is None or value_tick_labels is None:
            logging.error(
                "Category plotting requires comparison_df and value_tick_labels"
            )

        max_value_length = len(comparison_df)

    figsize_value_axis = value_figsize_scale_factor * max_value_length

    if narrow:
        figsize_dur_axis = 5
    else:
        figsize_dur_axis = 7.5

    n_plots = len(categories)

    # number of clusters plus space for labels
    figsize_dur_axis = figsize_dur_axis * (n_plots + 1)

    fig, axs = plt.subplots(
        1,
        n_plots,
        sharey=not separate_category_plotting,
        figsize=(figsize_dur_axis, figsize_value_axis),
    )

    if interposed_bars:
        span_delta = bar_span_delta
        position_offset = 0.0
    else:
        # bars drawn side to side instead of overlap or interposed
        n_colors = len(trace_names)
        span_delta = 0
        position_offset = max_bar_span / n_colors
        max_bar_span /= n_colors

    uxs = uxstyler.UxStyler()
    uxs.set_darkmode(darkmode)

    if len(trace_names) > 3:
        colors = uxstyler.COL_PALETTE
    else:
        colors = [uxs.col_little, uxs.col_mid, uxs.col_elp]

    neutral = uxstyler.COL_ARM.light if darkmode else uxstyler.COL_ARM.dark

    # plotting a bar graph for each category
    for index, category in enumerate(categories):
        if separate_category_plotting:
            value_tick_labels = value_tick_labels_dict[category]
            category_df = freq_comparison_df[freq_comparison_df["cpu_id"] == category]
        else:
            category_df = comparison_df

        positions = np.arange(0, len(category_df), dtype="float64")
        # position bars centred around positions
        bar_positions = positions - position_offset / 2

        ax = axs[index]

        ax.set_title(f"CPU{category}\n", fontsize=subtitle_font_size)

        # each trace_name (trace) draws its own set of bars
        for j, trace_name in enumerate(trace_names):
            # starting with maximum span and decrement for each additional trace
            bar_span = max_bar_span - j * span_delta

            data = category_df[
                absolute_col_format_str.format(category=category, trace_name=trace_name)
            ]

            if landscape:
                ax.barh(
                    bar_positions,
                    data,
                    bar_span,
                    color=colors[j],
                    label=f"{trace_name}",
                    alpha=0.5,
                )
            else:
                ax.bar(
                    bar_positions,
                    data,
                    bar_span,
                    color=colors[j],
                    label=f"{trace_name}",
                    alpha=bar_alpha,
                )
            # if not interposed, `bar_positions` would be incremented to draw next set of bars
            bar_positions += position_offset
        # resetting back to centre
        bar_positions -= position_offset

        if annotate_diffs:
            # the maximum runtime value in each category (used for labelling the bars)
            value_cols = [
                absolute_col_format_str.format(category=category, trace_name=trace_name)
                for trace_name in trace_names
            ]
            diffs = category_df[
                diff_col_format_str.format(category=category, trace_name=trace_name)
            ]

            maxes = category_df[value_cols].max(axis=1)
            pad = 0.2 if len(maxes) else 0.0

            for p, diff, max_val in zip(bar_positions, diffs, maxes):
                if np.isnan(diff):
                    continue

                # colouring the annotation based on which trace has higher value:
                # +ve diff means trace 1 is higher, so use trace 1 colour
                # -ve diff means trace 2 is higher, so use trace 2 colour
                color = colors[1] if diff < 0 else colors[0] if diff > 0 else neutral

                diff = annotate_str_func(diff)
                if landscape:
                    ax.annotate(
                        diff,
                        xy=(max_val, p),
                        xytext=(pad, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        color=color,
                        fontsize=value_label_font_size - 4,
                    )
                else:
                    ax.annotate(
                        diff,
                        xy=(p, max_val),
                        xytext=(0, pad),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        color=color,
                        fontsize=value_label_font_size - 4,
                    )

        # axes & labels
        if landscape:
            ax.margins(x=0.1, y=0)
            ax.set_xlabel(dur_axis_title, fontdict={"fontsize": label_font_size})
            ax.tick_params(axis="x", which="major", labelsize=value_label_font_size)
            ax.tick_params(axis="y", which="major", labelsize=value_label_font_size)
            ax.set_yticks(positions)

            # draw labels only if separate category plotting or the first axis
            if index == 0 or separate_category_plotting:
                ax.set_ylabel(value_axis_title, fontdict={"fontsize": label_font_size})
                ax.set_yticklabels(value_tick_labels)

            if dur_lim:
                ax.set_xlim(0, dur_lim)
        else:
            ax.margins(y=0.1, x=0)
            ax.set_ylabel(dur_axis_title, fontdict={"fontsize": label_font_size})
            ax.tick_params(
                axis="x",
                which="major",
                labelsize=value_label_font_size,
                labelrotation=60,
            )
            ax.tick_params(axis="y", which="major", labelsize=value_label_font_size)
            ax.set_xticks(positions)

            # draw labels only if separate category plotting or the first axis
            if index == 0 or separate_category_plotting:
                ax.set_xlabel(
                    xlabel=value_axis_title, fontdict={"fontsize": label_font_size}
                )
                ax.set_xticklabels(value_tick_labels)

            if dur_lim:
                ax.set_ylim(0, dur_lim)

        # grid lines set to light grey
        ax.set_zorder(3)
        ax.grid(visible=True, color="0.8")

    # Creating legend and title
    ax = axs[0]
    handles, value_tick_labels = ax.get_legend_handles_labels()
    legend = fig.legend(
        handles,
        value_tick_labels,
        loc="upper left",
        frameon=True,
        title="Traces",
        fontsize=label_font_size,
        title_fontsize=subtitle_font_size,
    )
    if len(title):
        fig.suptitle(title, fontsize=title_font_size, y=1.04)
    fig.tight_layout()

    uxs.apply_darkmode_background(fig, legend=legend)

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"{save_filename}.png"
        fig.figure.savefig(savename, bbox_inches="tight", transparent=transparent)

    if not hide_plot:
        plt.show()


# CPU Utility and Throughput Calculations


def _get_cluster(
    cpu: int,
    cluster_map: dict[str, list[int]],
) -> str:
    """
    Utility function to get cluster name of CPU from cluster map.

    :cpu: CPU number to search for.
    :cluster_map: Cluster map to search in. E.g. ``{"A55": [0, 1, 2, 3], ...}``.

    Returns name of cluster, otherwise logs an error message and returns an empty string.
    """
    for cluster, cpus in cluster_map.items():
        if cpu in cpus:
            return cluster
    logging.error(f"Requested cpu {cpu} does not exist in cluster_map")
    return ""


def create_utility_heatmap_graph(
    df_utility_summary: pd.DataFrame,
    cluster_capacity_map: dict[str, float],
    cluster_map: dict[str, list[int]],
    freq_ranges_mhz: list[FrequencyRangeMhz],
    cpu_color_map: dict[int, str] | None = None,
    title: str = "",
    filename: str | None = None,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
) -> None:
    """
    Create a figure with 3 plots showing system properties when total CPU utility varies.
    First plot shows percentage of time the system spent in a total utility range.
    Second plot shows percentage of total CPU utility each CPU supplies.
    Third plot shows average CPU utility and how utilised a CPU is.

    :df_utility_summary: The pandas dataframe with the data to plot. Get this from |pyfetto.perfetto_parser.complex.get_cpu_utility_summary|.
    :cluster_capacity_map: A dict describing the utility capacity of each cluster. Example: |{"A55": 158, ...}|.
    :cluster_map: A dict describing which CPUs correspond to which cluster.
    :freq_ranges_mhz: A list of tuples with min and max frequencies for each cluster (in MHz).
    :cpu_color_map: Optional dict describing the colour each CPU is represented in, in hex format.
    :title: The display title of the figure. Defaults to "CPU Utility Heatmap" if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    """
    display_title, save_filename = _resolve_title_and_filename(
        title, filename, default_title="CPU Utility Heatmap"
    )

    # Extract required data format from utility summary
    df_utility_summary = df_utility_summary.copy()
    utility_range_boundary_labels = [0, *df_utility_summary["util_end"]]

    cpu_labels = []
    for name in df_utility_summary.columns:
        if "_avg_util_perc" in name:
            cpu_labels.append(int(name.replace("_avg_util_perc", "")))
    cpu_labels.sort()
    cpu_labels = [str(label) for label in cpu_labels]

    utility_avg_data = df_utility_summary[
        [f"{cpu}_avg_util" for cpu in cpu_labels]
    ].copy()
    utility_avg_data.rename(
        columns={f"{cpu}_avg_util": cpu for cpu in cpu_labels}, inplace=True
    )

    utility_avg_cap_perc_data = utility_avg_data.copy()
    for cpu in cpu_labels:
        utility_avg_cap_perc_data[cpu] /= cluster_capacity_map[
            _get_cluster(int(cpu), cluster_map)
        ]

    dur_perc_data = df_utility_summary[["dur_perc"]].copy().to_numpy().flatten()

    utility_avg_perc_data = df_utility_summary[
        [f"{cpu}_avg_util_perc" for cpu in cpu_labels]
    ].copy()
    utility_avg_perc_data.rename(
        columns={f"{cpu}_avg_util_perc": cpu for cpu in cpu_labels}, inplace=True
    )

    cluster_seq = [cluster for cluster in cluster_map.keys()]
    cluster_max_freq_map = dict(
        [
            (cluster, max_freq_mhz)
            for cluster, (_, max_freq_mhz) in zip(cluster_map.keys(), freq_ranges_mhz)
        ]
    )

    # Prep colours and info for per-cpu-related plots
    # Colour selection logic
    # 1. Assign each colour to a cluster.
    #    a. 4 clusters: blue (littles), orange (low-mids), yellow (high-mids), green (elp).
    #    b. 3 clusters: blue (littles), orange (mids), green (elp).
    #    c. 2 clusters: blue (littles), orange (mids).
    # 2. Assign desaturated colours to CPUs from big numbers down to smaller numbers.

    BLUE_DESAT_TRANSIENT = ["#0091bd", "#65accd", "#9cc7de", "#cee3ee"]
    ORANGE_DESAT_TRANSIENT = ["#ff6a00", "#ff924f", "#ffb789", "#ffdbc3"]
    YELLOW_DESAT_TRANSIENT = ["#ffc800", "#ffd55f", "#ffe396", "#fff1cb"]
    GREEN_DESAT_TRANSIENT = ["#96d600", "#b4e15f", "#cfeb96", "#e8f5cb"]

    if cpu_color_map is None:
        cpu_color_map = {}
        # Check if we can accommodate set of cpus with colour
        if 1 <= len(cluster_map) and len(cluster_map) <= 4:
            for cluster in cluster_map:
                if 4 < len(cluster_map[cluster]):
                    raise ValueError(
                        f"This cluster ({cluster}) has more than 4 CPUS so colours cannot be "
                        "selected automatically. Please provide your own colour mapping via cpu_color_map."
                    )
        else:
            raise ValueError(
                "Current cluster_map specifies a platform with more than 4 clusters so colours cannot be "
                "selected automatically. Please provide your own colour mapping via cpu_color_map."
            )

        # Otherwise we can automatically select colours
        cpu_cluster_name_map = {}
        cluster_color_seq = []
        if len(cluster_seq) == 2:
            cluster_color_seq = [BLUE_DESAT_TRANSIENT, ORANGE_DESAT_TRANSIENT]
        elif len(cluster_seq) == 3:
            cluster_color_seq = [
                BLUE_DESAT_TRANSIENT,
                ORANGE_DESAT_TRANSIENT,
                GREEN_DESAT_TRANSIENT,
            ]
        else:
            cluster_color_seq = [
                BLUE_DESAT_TRANSIENT,
                ORANGE_DESAT_TRANSIENT,
                YELLOW_DESAT_TRANSIENT,
                GREEN_DESAT_TRANSIENT,
            ]

        for cluster_ind, cluster in enumerate(cluster_seq):
            cpus = cluster_map[cluster]
            cpus.sort(reverse=True)
            for cpu_ind, cpu in enumerate(cpus):
                cpu_color_map[f"{cpu}"] = cluster_color_seq[cluster_ind][cpu_ind]
                cpu_cluster_name_map[f"{cpu}"] = cluster
    else:
        # Construct cpu_cluster_name_map
        cpu_cluster_name_map = {}
        for cpu in cpu_color_map:
            cluster = _get_cluster(cpu, cluster_map)
            if cluster == "":
                raise ValueError(
                    f"cpu value {cpu} specified in cpu_color_map does not correspond to a cpu in cluster_map"
                )
            else:
                cpu_cluster_name_map[f"{cpu}"] = cluster

    # Graph setup
    uxs = uxstyler.UxStyler()
    uxs.set_darkmode(darkmode)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, constrained_layout=True)
    FIG_WIDTH = uxstyler.FIG_WIDTH_FULL + uxstyler.FIG_WIDTH_THIRD
    FIG_HEIGHT = (
        3.7 * 2
        + (3.8 - 2.3)
        / (1 / 38 - 1 / 32)
        * (1 / 38 - 1 / (len(utility_range_boundary_labels) - 1))
        + 2.3
    )
    fig.set_size_inches((FIG_WIDTH, FIG_HEIGHT))

    ax1.set_title(display_title)

    # Duration ratio plot
    ETC_COLOR = "#333e48"
    ax1.bar(
        [i + 0.5 for i in range(len(utility_range_boundary_labels) - 1)],
        [i * 100 for i in dur_perc_data],
        width=0.82,
        color=ETC_COLOR,
    )
    ax1.set_ylabel("Time in Total Util. Range / Total Trace Duration [%]")
    ax1.set_ylim([0, 100])
    ax1.set_xticks([])

    # Average utility split plot
    bottom = np.zeros(len(utility_range_boundary_labels) - 1)
    for cpu in utility_avg_perc_data.columns:
        ax2.bar(
            [i + 0.5 for i in range(len(utility_range_boundary_labels) - 1)],
            utility_avg_perc_data[cpu] * 100,
            width=0.82,
            bottom=bottom,
            color=cpu_color_map[cpu],
        )
        bottom += utility_avg_perc_data[cpu] * 100
    ax2.set_ylabel("Distribution of Avg. Util. [%]")
    ax2.set_ylim([0, 100])
    ax2.set_xticks([])

    legend_elem = []
    cpus = list(utility_avg_perc_data.columns)
    cpus.sort(reverse=True, key=lambda cpu_str: int(cpu_str))
    for cpu in cpus:
        legend_elem.append(
            mpl.patches.Patch(
                facecolor=cpu_color_map[cpu],
                edgecolor="w",
                label=f"{cpu} / {cpu_cluster_name_map[cpu]}",
            )
        )
    ax2.legend(handles=legend_elem, bbox_to_anchor=(1.01, 0.8), title="CPU # / Cluster")

    # Utilization heatmap plot
    ax3.pcolor(utility_avg_cap_perc_data.transpose(), cmap="plasma", edgecolor="w")

    range_count = len(utility_range_boundary_labels) - 1
    if range_count % 2 == 0:
        utility_tick_positions = [i * 2 for i in range(int(range_count / 2) + 1)]
    else:
        utility_tick_positions = [i * 2 for i in range(int(range_count / 2) + 1)] + [
            range_count
        ]
    actual_labels = [utility_range_boundary_labels[i] for i in utility_tick_positions]

    ax3.set_xticks(utility_tick_positions, labels=actual_labels)
    ax3.set_yticks(
        [0.5 + i * 1 for i in range(len(cpu_labels))],
        labels=[f"{cpu}" for cpu in cpu_labels],
    )
    ax3.set_aspect("equal")
    ax3.set_ylim([0, 8])
    ax3.yaxis.grid()

    ax3b = ax3.twinx()
    ax3b.set_aspect("equal")
    ax3b.set_ylim([0, 8])
    ax3b.set_yticks(
        [0.5 + i * 1 for i in range(8)],
        labels=[
            f"{cluster_capacity_map[_get_cluster(cpu, cluster_map)]} units\n({_format_ghz(cluster_max_freq_map[_get_cluster(cpu, cluster_map)])} GHz)"
            for cpu in range(8)
        ],
    )
    ax3b.yaxis.grid()

    for cpu_ind in range(len(cpu_labels)):
        for utility_ind in range(len(utility_range_boundary_labels) - 1):
            perc = utility_avg_cap_perc_data.iloc[utility_ind, cpu_ind]
            util = utility_avg_data.iloc[utility_ind, cpu_ind]
            if 0 <= util and perc < 0.56:
                ax3.text(
                    utility_ind + 0.5,
                    cpu_ind + 0.5,
                    int(np.round(util)),
                    ha="center",
                    va="center",
                    color="w",
                )
            elif 0 <= util and 0.56 <= perc:
                ax3.text(
                    utility_ind + 0.5,
                    cpu_ind + 0.5,
                    int(np.round(util)),
                    ha="center",
                    va="center",
                    color="k",
                )
            else:
                ax3.pcolor(
                    [utility_ind, utility_ind + 0.999],
                    [cpu_ind, cpu_ind + 0.999],
                    [[0.1]],
                    vmax=1.0,
                    vmin=0.0,
                    cmap="binary",
                    edgecolor="w",
                    zorder=1000,
                )
                ax3.text(
                    utility_ind + 0.5,
                    cpu_ind + 0.5,
                    "-",
                    ha="center",
                    va="center",
                    color="k",
                    zorder=1001,
                )

    ax3.set_xlim([0, len(utility_range_boundary_labels) - 1])
    ax3.set_ylim([0, len(cpu_labels)])

    ax3.set_xlabel("Total CPU Utilization [unit]")
    ax3.set_ylabel("CPU #")
    ax3b.set_ylabel("CPU Utility Capacity and Frequency")
    COLORBAR_PADDING = -0.01 + (0 - 0.015) / (1 / 32 - 1 / 38) * (
        1 / 32 - 1 / (len(utility_range_boundary_labels) - 1)
    )
    plt.colorbar(
        mappable=mpl.cm.ScalarMappable(cmap="plasma"), ax=ax3b, pad=COLORBAR_PADDING
    )

    # Save graph
    uxs.apply_darkmode_background(fig)
    plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"cpuutil-{save_filename}.png"
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_throughput_heatmap_graph(
    df_throughput_summary: pd.DataFrame,
    cpu_throughput_max_dict: dict[int, float],
    cluster_map: dict[str, list[int]],
    freq_ranges_mhz: list[FrequencyRangeMhz],
    cpu_color_map: dict[int, str] | None = None,
    title: str = "",
    filename: str | None = None,
    transparent: bool = False,
    darkmode: bool = False,
    savepath: str | None = None,
) -> None:
    """
    Create a figure with 3 plots showing system properties when total CPU throughput varies.
    First plot shows percentage of time the system spent in a total throughput range.
    Second plot shows percentage of total instructions each CPU supplies.
    Third plot shows average CPU throughput and how utilised a CPU is (percentage of throughput against max recorded).

    :df_throughput_summary: The pandas dataframe with the data to plot. Get this from |pyfetto.perfetto_parser.complex.get_throughput_summary|.
    :cpu_throughput_max_dict: A dict describing the max recorded throughput of each cpu. Get this from |pyfetto.perfetto_parser.complex.get_cpu_throughput_max_dict|.
    :cluster_map: A dict describing which CPUs correspond to which cluster.
    :freq_ranges_mhz: A list of tuples with min and max frequencies for each cluster (in MHz).
    :cpu_color_map: Optional dict describing the colour each CPU is represented in, in hex format.
    :title: The display title of the figure. Defaults to "CPU Throughput Heatmap" if not provided.
    :filename: Custom filename (without extension) for the saved file.
               If not provided, derived from title.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    """
    display_title, save_filename = _resolve_title_and_filename(
        title, filename, default_title="CPU Throughput Heatmap"
    )

    # Extract required data format from utility summary
    df_throughput_summary = df_throughput_summary.copy()
    throughput_range_boundary_labels = [0, *df_throughput_summary["mips_end"]]

    cpu_labels = []
    for name in df_throughput_summary.columns:
        if "_avg_mips" in name:
            cpu_labels.append(int(name.replace("_avg_mips", "")))
    cpu_labels.sort()
    cpu_labels = [str(label) for label in cpu_labels]

    throughput_avg_data = df_throughput_summary[
        [f"{cpu}_avg_mips" for cpu in cpu_labels]
    ].copy()
    throughput_avg_data.rename(
        columns={f"{cpu}_avg_mips": cpu for cpu in cpu_labels}, inplace=True
    )

    throughput_max_throughput_perc_data = throughput_avg_data.copy()
    for cpu in cpu_labels:
        throughput_max_throughput_perc_data[cpu] /= cpu_throughput_max_dict[cpu]

    dur_perc_data = df_throughput_summary[["dur_perc"]].copy().to_numpy().flatten()

    finst_sum_perc_data = df_throughput_summary[
        [f"{cpu}_finst_sum_perc" for cpu in cpu_labels]
    ].copy()
    finst_sum_perc_data.rename(
        columns={f"{cpu}_finst_sum_perc": cpu for cpu in cpu_labels}, inplace=True
    )

    cluster_seq = [cluster for cluster in cluster_map.keys()]
    cluster_max_freq_map = dict(
        [
            (cluster, max_freq_mhz)
            for cluster, (_, max_freq_mhz) in zip(cluster_map.keys(), freq_ranges_mhz)
        ]
    )

    # Prep colours and info for per-cpu-related plots
    # Colour selection logic
    # 1. Assign each colour to a cluster.
    #    a. 4 clusters: blue (littles), orange (low-mids), yellow (high-mids), green (elp).
    #    b. 3 clusters: blue (littles), orange (mids), green (elp).
    #    c. 2 clusters: blue (littles), orange (mids).
    # 2. Assign desaturated colours to CPUs from big numbers down to smaller numbers.

    BLUE_DESAT_TRANSIENT = ["#0091bd", "#65accd", "#9cc7de", "#cee3ee"]
    ORANGE_DESAT_TRANSIENT = ["#ff6a00", "#ff924f", "#ffb789", "#ffdbc3"]
    YELLOW_DESAT_TRANSIENT = ["#ffc800", "#ffd55f", "#ffe396", "#fff1cb"]
    GREEN_DESAT_TRANSIENT = ["#96d600", "#b4e15f", "#cfeb96", "#e8f5cb"]

    if cpu_color_map is None:
        cpu_color_map = {}
        # Check if we can accommodate set of cpus with colour
        if 1 <= len(cluster_map) and len(cluster_map) <= 4:
            for cluster in cluster_map:
                if 4 < len(cluster_map[cluster]):
                    raise ValueError(
                        f"This cluster ({cluster}) has more than 4 CPUS so colours cannot be "
                        "selected automatically. Please provide your own colour mapping via cpu_color_map."
                    )
        else:
            raise ValueError(
                "Current cluster_map specifies a platform with more than 4 clusters so colours cannot be "
                "selected automatically. Please provide your own colour mapping via cpu_color_map."
            )

        # Otherwise we can automatically select colours
        cpu_cluster_name_map = {}
        cluster_color_seq = []
        if len(cluster_seq) == 2:
            cluster_color_seq = [BLUE_DESAT_TRANSIENT, ORANGE_DESAT_TRANSIENT]
        elif len(cluster_seq) == 3:
            cluster_color_seq = [
                BLUE_DESAT_TRANSIENT,
                ORANGE_DESAT_TRANSIENT,
                GREEN_DESAT_TRANSIENT,
            ]
        else:
            cluster_color_seq = [
                BLUE_DESAT_TRANSIENT,
                ORANGE_DESAT_TRANSIENT,
                YELLOW_DESAT_TRANSIENT,
                GREEN_DESAT_TRANSIENT,
            ]

        for cluster_ind, cluster in enumerate(cluster_seq):
            cpus = cluster_map[cluster]
            cpus.sort(reverse=True)
            for cpu_ind, cpu in enumerate(cpus):
                cpu_color_map[f"{cpu}"] = cluster_color_seq[cluster_ind][cpu_ind]
                cpu_cluster_name_map[f"{cpu}"] = cluster
    else:
        # Construct cpu_cluster_name_map
        cpu_cluster_name_map = {}
        for cpu in cpu_color_map:
            cluster = _get_cluster(cpu, cluster_map)
            if cluster == "":
                raise ValueError(
                    f"cpu value {cpu} specified in cpu_color_map does not correspond to a cpu in cluster_map"
                )
            else:
                cpu_cluster_name_map[f"{cpu}"] = cluster

    # Graph setup
    uxs = uxstyler.UxStyler()
    uxs.set_darkmode(darkmode)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, constrained_layout=True)
    FIG_WIDTH = uxstyler.FIG_WIDTH_FULL + uxstyler.FIG_WIDTH_THIRD
    FIG_HEIGHT = (
        3.7 * 2
        + (3.8 - 2.3)
        / (1 / 38 - 1 / 32)
        * (1 / 38 - 1 / (len(throughput_range_boundary_labels) - 1))
        + 2.3
    )
    fig.set_size_inches((FIG_WIDTH, FIG_HEIGHT))

    ax1.set_title(display_title)

    # Duration ratio plot
    ETC_COLOR = "#333e48"
    ax1.bar(
        [i + 0.5 for i in range(len(throughput_range_boundary_labels) - 1)],
        [i * 100 for i in dur_perc_data],
        width=0.82,
        color=ETC_COLOR,
    )
    ax1.set_ylabel("Active in Total MIPS Range / Total Active [%]")
    ax1.set_ylim([0, 100])
    ax1.set_xticks([])

    # Average utility split plot
    bottom = np.zeros(len(throughput_range_boundary_labels) - 1)
    for cpu in finst_sum_perc_data.columns:
        ax2.bar(
            [i + 0.5 for i in range(len(throughput_range_boundary_labels) - 1)],
            finst_sum_perc_data[cpu] * 100,
            width=0.82,
            bottom=bottom,
            color=cpu_color_map[cpu],
        )
        bottom += finst_sum_perc_data[cpu] * 100
    ax2.set_ylabel("Distribution of Total Instructions [%]")
    ax2.set_ylim([0, 100])
    ax2.set_xticks([])

    legend_elem = []
    cpus = list(finst_sum_perc_data.columns)
    cpus.sort(reverse=True, key=lambda cpu_str: int(cpu_str))
    for cpu in cpus:
        legend_elem.append(
            mpl.patches.Patch(
                facecolor=cpu_color_map[cpu],
                edgecolor="w",
                label=f"{cpu} / {cpu_cluster_name_map[cpu]}",
            )
        )
    ax2.legend(
        handles=legend_elem, bbox_to_anchor=(1.11, 0.75), title="CPU # / Cluster"
    )
    # Utilization heatmap plot
    ax3.pcolor(
        throughput_max_throughput_perc_data.transpose(), cmap="viridis", edgecolor="w"
    )

    range_count = len(throughput_range_boundary_labels) - 1
    if range_count % 2 == 0:
        utility_tick_positions = [i * 2 for i in range(int(range_count / 2) + 1)]
    else:
        utility_tick_positions = [i * 2 for i in range(int(range_count / 2) + 1)] + [
            range_count
        ]
    actual_labels = [
        throughput_range_boundary_labels[i] for i in utility_tick_positions
    ]

    ax3.set_xticks(utility_tick_positions, labels=actual_labels)
    ax3.set_yticks(
        [0.5 + i * 1 for i in range(len(cpu_labels))],
        labels=[f"{cpu}" for cpu in cpu_labels],
    )
    ax3.set_aspect("equal")
    ax3.set_ylim([0, 8])
    ax3.yaxis.grid()

    ax3b = ax3.twinx()
    ax3b.set_aspect("equal")
    ax3b.set_ylim([0, 8])
    ax3b.set_yticks(
        [0.5 + i * 1 for i in range(8)],
        labels=[
            f"{cpu_throughput_max_dict[str(cpu)]:.2f}\n({_format_ghz(cluster_max_freq_map[_get_cluster(cpu, cluster_map)])} GHz)"
            for cpu in range(8)
        ],
    )
    ax3b.yaxis.grid()

    for cpu_ind in range(len(cpu_labels)):
        for throughput_ind in range(len(throughput_range_boundary_labels) - 1):
            perc = throughput_max_throughput_perc_data.iloc[throughput_ind, cpu_ind]
            tput = throughput_avg_data.iloc[throughput_ind, cpu_ind]
            if 0 <= tput and perc < 0.56:
                ax3.text(
                    throughput_ind + 0.5,
                    cpu_ind + 0.5,
                    f"{tput:.2f}",
                    ha="center",
                    va="center",
                    color="w",
                )
            elif 0 <= tput and 0.56 <= perc:
                ax3.text(
                    throughput_ind + 0.5,
                    cpu_ind + 0.5,
                    f"{tput:.2f}",
                    ha="center",
                    va="center",
                    color="k",
                )
            else:
                ax3.pcolor(
                    [throughput_ind, throughput_ind + 0.999],
                    [cpu_ind, cpu_ind + 0.999],
                    [[0.1]],
                    vmax=1.0,
                    vmin=0.0,
                    cmap="binary",
                    edgecolor="w",
                    zorder=1000,
                )
                ax3.text(
                    throughput_ind + 0.5,
                    cpu_ind + 0.5,
                    "-",
                    ha="center",
                    va="center",
                    color="k",
                    zorder=1001,
                )

    ax3.set_xlim([0, len(throughput_range_boundary_labels) - 1])
    ax3.set_ylim([0, len(cpu_labels)])

    ax3.set_xlabel("Total MIPS")
    ax3.set_ylabel("CPU #")
    ax3b.set_ylabel("Max Present MIPS and Frequency")
    COLORBAR_PADDING = -0.01 + (0 - 0.015) / (1 / 32 - 1 / 38) * (
        1 / 32 - 1 / (len(throughput_range_boundary_labels) - 1)
    )
    plt.colorbar(
        mappable=mpl.cm.ScalarMappable(cmap="viridis"), ax=ax3b, pad=COLORBAR_PADDING
    )

    # Save graph
    uxs.apply_darkmode_background(fig)
    plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = Path(savepath) / f"cputput-{save_filename}.png"
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)
