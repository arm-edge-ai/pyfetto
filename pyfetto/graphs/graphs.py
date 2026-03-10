# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import os
from typing import Optional
import pandas as pd
import numpy as np
import matplotlib as mpl
import math


import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib import gridspec
from pyfetto.graphs import uxstyler
from pathlib import Path
import seaborn as sns
import warnings

from pyfetto.graphs.uxstyler import UxStyler
from pyfetto.graphs.censor import validate_rules, clean_rules, censor_thread_df
from pyfetto.perfetto_parser.complex import update_cluster_map


# Gets a list of CPU IDs ("cpu_id") from a DataFrame
def get_cpu_list_from_dataframe(df, column="cpu_id"):
    return sorted(df[column].unique().tolist(), key=str)


def _handle_plot_display(hide_plot):
    """Handle plot display logic based on user preference and thread context."""
    import threading

    # Check if we're in a notebook environment
    def is_notebook():
        try:
            # Check for IPython/Jupyter environment
            from IPython import get_ipython

            return get_ipython() is not None
        except ImportError:
            return False

    # Check if we're in the main thread
    is_main_thread = threading.current_thread() is threading.main_thread()
    in_notebook = is_notebook()

    if is_main_thread or in_notebook:
        # Main thread or notebook: Use hide_plot as specified by user
        effective_hide_plot = hide_plot
    else:
        # Not main thread and not notebook: Force hide plots and notify user
        print("ℹ️ Hiding plots due to non-interactive shell (worker thread)")
        effective_hide_plot = True

    # Set Agg backend if hiding plots
    if effective_hide_plot:
        mpl.use("Agg")

    return effective_hide_plot


def _drop_short_duration_rows(x):
    return x[~(x.select_dtypes(include="number") <= 0).all(axis=1)]


def _sanitize_filename(text: str) -> str:
    """Convert title to filesystem-safe filename."""
    import re

    result = text.replace(" ", "_")
    result = re.sub(r"[^\w\-]", "", result)
    return result


def _resolve_title_and_filename(title: str, filename: str, default_title: str) -> tuple:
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


def create_freq_and_idle_graph(
    activity_breakdown: pd.DataFrame,
    cluster_map={},
    freq_ranges=[],
    idle_range=[],
    show_idle=False,
    per_cluster=False,
    title="",
    filename=None,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath="",
    hide_plot=False,
    freq_units="ghz",
    offline_cpus=[],
):
    """
    Create a heatmap figure, showing the time spent on each frequency per core, grouped per cluster.
    This generates N charts, where N is the number of clusters.

    :activity_breakdown: A Pandas DataFrame with the data to plot.
                         Get this from pyfetto.perfetto_parser.complex.get_per_cpu_idle_and_frequency_breakdown_bounded
                         or from pyfetto.perfetto_parser.complex.get_per_cluster_idle_and_frequency_breakdown_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :freq_ranges: A list of tuples with min and max frequencies for each cluster (in MHz).
                  If not given, this is inferred from the data.
    :show_idle: If True, the figure will show idle states.
    :idle_range: A list with min and max idle states for all clusters e.g. idle_range = (1,3)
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

    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    if activity_breakdown is None or activity_breakdown.empty:
        logging.warning("Unable to create freq and idle graph, missing data")
        return

    if per_cluster and cluster_map:
        # Extract cluster labels from the df (e.g. "0-3", "4-5", "6-7")
        cluster_labels = list(activity_breakdown["cpu_id"].unique())
        cluster_names = list(cluster_map.keys())

        # Optional safety check: same number of entries
        if len(cluster_labels) != len(cluster_names):
            logging.warning(
                "per_cluster=True but number of cluster labels in activity_breakdown "
                "(%d) does not match number of clusters in cluster_map (%d)",
                len(cluster_labels),
                len(cluster_names),
            )
        else:
            # Build new mapping: cluster name -> cluster label
            new_cluster_map = {}
            for name, label in zip(cluster_names, cluster_labels):
                new_cluster_map[name] = label

            cluster_map = new_cluster_map

    df = _prepare_activity_breakdown_for_cores(activity_breakdown, cluster_map)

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
        # Add idle colorbar columns if needed (check if any cluster has idle data)
        if show_idle:
            total_cols += freq_to_idle_gap + colorbar_cols  # gap + idle colorbar

        # Add gap to next cluster (excludes rightmost cluster to avoid extra gap)
        if cluster_idx < nclusters - 1:
            total_cols += gap_to_next_cluster

    gs = gridspec.GridSpec(1, total_cols, wspace=0.0)

    col = 0
    for cluster, c in enumerate(df.columns.get_level_values(0).unique()):
        uxs = UxStyler()
        if darkmode:
            uxs.set_darkmode()

        # Assign columns for this cluster
        ax = fig.add_subplot(gs[0, col : col + ratios[cluster]])
        col += (
            ratios[cluster] + bar_to_freq_gap
        )  # Move past bar area and bar-to-freq gap

        # Store colorbar column positions for later use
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

        freq_data = tmp[tmp["type"] == "cpufreq"].drop("type", axis=1)
        idle_data = tmp[tmp["type"] == "cpuidle"].drop("type", axis=1)

        uxs.fontfig = font_size["supplot_title"]
        uxs.fontlabel = font_size["cluster_label"]
        uxs.fontaxes = font_size["xtick_label"]

        # sort out frequency ranges
        freq_min = None
        freq_max = None
        if freq_ranges and (cluster + 1) <= len(freq_ranges):
            freq_min, freq_max = freq_ranges[cluster]
            # Validate data against range only if freq_data is not empty (offline cores have no data)
            if not freq_data.empty and any(x != 0 for x in freq_data.index):
                # ignore 0 vals until we sort that out
                data_freq_min = int(min(x for x in freq_data.index if x != 0) / 1000)
                data_freq_max = int(max(freq_data.index) / 1000)

                if data_freq_min < freq_min:
                    warnings.warn(
                        f"Data contains freqs lower than specified range: min data freq={data_freq_min}, min range freq={freq_min}"
                    )

                if data_freq_max > freq_max:
                    warnings.warn(
                        f"Data contains freqs higher than specified range: max data freq={data_freq_max}, max range freq={freq_max}"
                    )
        else:
            warnings.warn(
                "Frequency ranges have not been provided for cluster %s. \
                The graph might not represent the true frequency ranges of the device."
                % cluster
            )
            if freq_data.empty or not any(x != 0 for x in freq_data.index):
                freq_min = 0
                freq_max = 1
            else:
                # ignore 0 vals until we sort that out
                freq_min = int(min(x for x in freq_data.index if x != 0) / 1000)
                freq_max = int(max(freq_data.index) / 1000)
                # Change freq_min if there is only one freq in tmp
                if freq_min == freq_max:
                    freq_min = 0

        # sort out idle state ranges
        if show_idle and not idle_data.empty:
            if (
                idle_range
            ):  # if the idle range is provided, else we infer based on the data
                idle_min, idle_max = idle_range
                # ignore 0 vals until we sort that out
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

        all_possible_ticks = [x * 1000 for x in range(freq_min, freq_max + 1)]
        full_palette = sns.color_palette("coolwarm", len(all_possible_ticks))

        min_color = full_palette[0]
        max_color = full_palette[-1]

        # Round to nearest 1000 as otherwise color selection does not work
        myticks = [round(num, -3) for num in freq_data.index.tolist()]
        opp_palette = [
            color
            for color, opp in zip(full_palette, all_possible_ticks)
            if opp in myticks
        ]

        if freq_min * 1000 not in myticks:
            opp_palette.insert(0, min_color)
            freq_data.loc[freq_min * 1000] = 0.0

        if freq_max * 1000 not in myticks:
            opp_palette.append(max_color)
            freq_data.loc[freq_max * 1000] = 0.0

        freq_data = freq_data.sort_index()

        # Transpose both datasets
        freq_data = freq_data.T
        idle_data = idle_data.T

        # Zero out data for offline CPUs (they will show dashed outline instead)
        if offline_cpus:
            for cpu_label in freq_data.index:
                cpu_id = int(str(cpu_label).replace("CPU", "").replace("cpu", ""))
                if cpu_id in offline_cpus:
                    freq_data.loc[cpu_label] = 0
                    if cpu_label in idle_data.index:
                        idle_data.loc[cpu_label] = 0

        uxs.showdata = None
        uxs.set_global_style()
        uxs.ytype = "percent"
        uxs.ylim = 1.0
        uxs.fontaxes = 10

        # Plot freq data first
        freq_data.div(100.0).plot.bar(stacked=True, ax=ax, width=0.7, color=opp_palette)

        # Plot idle data directly above freq data with a different color palette
        if show_idle and not idle_data.empty:
            n_idle_states = len(idle_states)
            lightest_color = 0  # Higher number = darker lightest color
            darkest_color = 1  # Higher number = lighter darkest color
            total_colors = n_idle_states + lightest_color + darkest_color
            idle_palette_tmp = sns.color_palette("Greys", total_colors)
            idle_palette = idle_palette_tmp[
                lightest_color : -darkest_color if darkest_color > 0 else None
            ][::-1]

            data_idle_cm = {
                state: color for state, color in zip(idle_states, idle_palette)
            }

            # Get the height where freq_data ends at each position
            freq_heights = freq_data.div(100.0).sum(axis=1)

            # Calculate cumulative heights for idle states
            cumulative_idle_height = freq_heights.copy()
            bar_width = 0.250
            for state in idle_data.columns:
                # Ensure state_data is a Series or 1D array
                state_data = idle_data[state].div(100.0)

                # Find the corresponding color for this state
                state_color = data_idle_cm[state]

                state_data.plot.bar(
                    stacked=True,
                    ax=ax,
                    width=bar_width,
                    bottom=cumulative_idle_height.values,
                    color=state_color,
                )

                # Update cumulative height for next iteration
                cumulative_idle_height = cumulative_idle_height + state_data
            # Now idle_heights contains the data for each idle state

        # Overlay offline indicators on specific CPUs
        if offline_cpus:
            cpu_labels = (
                freq_data.index.tolist()
            )  # CPU identifiers from transposed data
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

        uxs.format_axes(ax, "Cluster: {}".format(c), "", "")
        uxs.format_figure(ax.figure, tight=False)

        num_labels = 6
        freq_range = freq_max - freq_min
        if freq_units.lower() == "mhz":
            labels = [
                int(freq_min + (freq_range / (num_labels - 1)) * i)
                for i in range(num_labels)
            ]
        else:
            labels = [
                round((freq_min + (freq_range / (num_labels - 1)) * i) / 1000, 2)
                for i in range(num_labels)
            ]

        # Use the full palette here, so the colors are evenly spaced out.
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

    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        if per_cluster:
            savename = os.path.join(savepath, f"freqclusters-{save_filename}.png")
        else:
            savename = os.path.join(savepath, f"freqcores-{save_filename}.png")
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def _prepare_activity_breakdown_for_cores(activity_breakdown, cluster_map):
    """
    activity_breakdown: DataFrame with columns [cpu_id, name, value, dur_s]
    cluster_map: e.g. {"Cortex-A55": [0,1,2,3], "Cortex-A78": [4,5], "Cortex-X1": [6,7]}

    Returns:
        DataFrame with:
          - index = state (freq or idle state)
          - columns = MultiIndex (cluster, CPUx or type)
          - values = percentage of total time per state per CPU column
            (each CPU column sums to ~100 across all rows)
    """
    # Early exit
    if activity_breakdown is None or activity_breakdown.empty:
        return pd.DataFrame()

    activity_breakdown = activity_breakdown.copy()

    # Standardise columns: value -> state, ensure int state
    activity_breakdown = activity_breakdown.rename(columns={"value": "state"})
    activity_breakdown["state"] = activity_breakdown["state"].astype(int)

    # Build / default cluster_map
    if not cluster_map:
        cluster_map = {"ALL": get_cpu_list_from_dataframe(activity_breakdown)}

    # Build a DataFrame mapping cpu_id -> cluster
    cluster_cpu_pairs = []
    for cluster, cores in cluster_map.items():
        # For when cores is a list/tuple/set/array of cpu IDs (per-core mode)
        if isinstance(cores, (list, tuple, set)):
            for cpu in cores:
                cluster_cpu_pairs.append((cluster, cpu))
        else:
            # For when cores is a single label like "0-3" (per-cluster mode)
            cluster_cpu_pairs.append((cluster, cores))

    cluster_map_df = pd.DataFrame(
        [(cpu, cluster) for cluster, cpu in cluster_cpu_pairs],
        columns=["cpu_id", "cluster"],
    )

    # Attach cluster info to each row
    activity_breakdown = activity_breakdown.merge(
        cluster_map_df, on="cpu_id", how="left"
    )

    # Aggregate time per (cluster, cpu_id, name, state)
    match_cols = ["cluster", "cpu_id", "name", "state"]
    if activity_breakdown.duplicated(subset=match_cols).any():
        activity_breakdown = activity_breakdown.groupby(match_cols, as_index=False)[
            "dur_s"
        ].sum()

    def build_pivot_table_by_type(activity_df, type_name) -> pd.DataFrame:
        """
        From the aggregated table, build a wide table for one type:
        - rows: state
        - columns: (cluster, CPUx)
        - extra columns: (cluster, 'type') = type_name
        """
        activity_by_type = activity_df[activity_df["name"] == type_name]
        if activity_by_type.empty:
            return None

        # Pivot to wide: row index is 'state', multi-index columns are 'cluster' and 'cpu_id', values=dur_s - type_activity_by_cpu
        type_activity_by_cpu = activity_by_type.pivot_table(
            index="state",
            columns=["cluster", "cpu_id"],
            values="dur_s",
            fill_value=0.0,
            aggfunc="sum",
        )

        # Ensure consistent column set across types, e.g. even if cpu_id has no idle state, that column is still made:
        type_activity_by_cpu = type_activity_by_cpu.reindex(
            columns=pd.MultiIndex.from_tuples(cluster_cpu_pairs),
            fill_value=0.0,
        )

        # Rename cpu_id -> "CPUx" at level 1
        type_activity_by_cpu.columns = pd.MultiIndex.from_tuples(
            [(cluster, f"CPU{cpu}") for cluster, cpu in type_activity_by_cpu.columns]
        )

        # Sort states for consistency
        type_activity_by_cpu = type_activity_by_cpu.sort_index()

        # Add (cluster, "type") columns with constant type_name
        for cluster in type_activity_by_cpu.columns.get_level_values(0).unique():
            type_activity_by_cpu[(cluster, "type")] = type_name

        return type_activity_by_cpu

    # Build tables for each type
    freq_result = build_pivot_table_by_type(activity_breakdown, "cpufreq")
    idle_result = build_pivot_table_by_type(activity_breakdown, "cpuidle")
    suspend_result = build_pivot_table_by_type(activity_breakdown, "suspend")

    # Drop None tables (if some type is entirely absent)
    dfs_by_type = [
        df for df in [freq_result, idle_result, suspend_result] if df is not None
    ]
    if not dfs_by_type:
        return pd.DataFrame()

    # Stack freq / idle / suspend vertically
    result = pd.concat(dfs_by_type, axis=0)

    # Column-wise normalisation to percentages - number type excludes 'type', and 'state' is not a col
    cpu_cols = result.select_dtypes(include="number").columns

    # For each CPU column, divide by its column sum so each CPU sums to 100% over all states
    result[cpu_cols] = result[cpu_cols].div(result[cpu_cols].sum()) * 100.0

    return result


def create_cluster_parallelism_graph(
    df_parallelism: pd.DataFrame,
    cluster_map: dict,
    showpercent=False,
    title="",
    filename=None,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath="",
    print_percentages=False,  # Prints percentages above bars
    hide_plot=False,
):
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
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    if df_parallelism.empty:
        logging.warning("Unable to create cluster parallelism graph, missing data")
        return

    df_parallelism = df_parallelism.rename(
        columns={"duration": "Time (s)", "active_cores": "Active cores"}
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

    # Convert duration (Time (s)) into percentage duration (Time (%))
    if showpercent:
        for cluster in cluster_map.keys():
            mask = df_parallelism["cluster"] == cluster
            df_parallelism.loc[mask, "Time (%)"] = (
                100
                * df_parallelism.loc[mask]["Time (s)"]
                / df_parallelism.loc[mask]["Time (s)"].sum()
            )
        y_data = "Time (%)"
    else:
        y_data = "Time (s)"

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

    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, f"parallelism-{save_filename}.png")
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_summary_graph(
    df_threads: pd.DataFrame,
    cluster_map: dict,
    num_threads=None,
    show_sum_of_other_threads=False,
    landscape=True,
    thread_censor_details=[],
    thread_label_scale_factor=1.0,
    time_lim=None,
    title="",
    filename=None,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath=None,
    print_values=False,  # Prints raw values above each bar
    hide_plot=False,
):
    """
    Create a figure showing threads in descending order based on their duration.
    The figure also shows the time spent on each cluster for each thread.

    :df_threads:  The pandas dataframe with the data to plot.
                  Get this from pyfetto.perfetto_parser.complex.get_thread_time_and_cluster_residency_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :num_threads: The number of threads to plot. If None, all threads will be plotted.
    :show_sum_of_other_threads: If True and num_threads is set, the rest of the threads will be summed up and plotted together.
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
    :time_lim: The limit on the Time axis.
    :title: The display title of the figure. Defaults to "Thread Summary" if not provided.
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
    """
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    if df_threads.empty:
        logging.warning("Unable to create thread summary graph, missing data")
        return

    # Take a local copy so that we don't alter the original
    df_threads = df_threads.copy()

    uxs = UxStyler()
    if darkmode:
        uxs.set_darkmode()

    column_names_to_keep = ["Thread"]

    present_clusters = list(df_threads.columns)[7:]
    cluster_map = update_cluster_map(cluster_map, present_clusters=present_clusters)

    for cluster in cluster_map:
        new_column_name = cluster + " (ms)"
        column_names_to_keep.append(new_column_name)
        df_threads[new_column_name] = (
            df_threads["runtime_ms"] * df_threads[cluster] / 100
        )
        df_threads.drop(columns=[cluster], inplace=True)

    # Combine process and thread names into single column
    df_threads["Thread"] = df_threads["process_name"] + ":" + df_threads["thread_name"]

    time_label = "Time (ms)"

    # Limit number of threads shown
    if num_threads is not None:
        df_top_threads = df_threads.head(num_threads)
        if show_sum_of_other_threads:
            df_discarded_threads = df_threads.tail(df_threads.shape[0] - num_threads)
            s_discarded_sum = df_discarded_threads.sum()
            s_discarded_sum["Thread"] = "Sum Of Other Threads"
            df_threads = pd.concat(
                [df_top_threads, s_discarded_sum.to_frame().T],
                axis=0,
                ignore_index=True,
            )
        else:
            df_threads = df_top_threads

    # Update threads labels
    if len(thread_censor_details) != 0:
        if not validate_rules(thread_censor_details):
            thread_censor_details = clean_rules(thread_censor_details)
            logging.warning(
                "Provided thread_censor_details is incomplete, ignoring broken rules"
            )
        df_threads = censor_thread_df(df_threads, "Thread", thread_censor_details)

    # Remove all unused columns
    df_threads.drop(
        df_threads.columns.difference(column_names_to_keep), axis=1, inplace=True
    )

    df_threads = df_threads.set_index(["Thread"])

    thread_figsize_scale_factor = 0.8
    figsize_thread_axis = thread_figsize_scale_factor * df_threads.shape[0]

    if narrow:
        figsize_time_axis = 15
    else:
        figsize_time_axis = 20

    thread_label_font_size = 20 * thread_label_scale_factor
    value_label_font_size = 20
    title_font_size = 35
    label_font_size = 24

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "Thread Summary"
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
            figsize=(figsize_thread_axis, figsize_time_axis),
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

        ax.set_xlabel(xlabel="Thread", fontdict={"fontsize": label_font_size})
        ax.tick_params(
            axis="x", which="major", labelsize=thread_label_font_size, labelrotation=60
        )
        ax.set_ylabel(time_label, fontdict={"fontsize": label_font_size})
        if time_lim:
            ax.set_ylim(0, time_lim)
    else:
        df_threads = df_threads[::-1]
        df_threads.plot(
            kind="barh",
            stacked=True,
            color=colors,
            ax=ax,
            figsize=(figsize_time_axis, figsize_thread_axis),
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

        ax.set_xlabel(time_label, fontdict={"fontsize": label_font_size})
        ax.tick_params(axis="x", which="major", labelsize=value_label_font_size)
        ax.set_ylabel("Thread", fontdict={"fontsize": label_font_size})
        if time_lim:
            ax.set_xlim(0, time_lim)

    ax.tick_params(axis="y", which="major", labelsize=value_label_font_size)
    ax.legend(fontsize=label_font_size)
    if not hide_plot:
        plt.show()

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, f"thread_summary-{save_filename}.png")
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_power_rails_graph(
    df_power: pd.DataFrame,
    rails=[],
    plot_stacked=False,
    plot_total=False,
    title="",
    filename=None,
    transparent=False,
    savepath=None,
    hide_plot=False,
):
    """
    Create power figures.

    :df_power: The pandas dataframe with the data to plot.
                       Get this from pyfetto.perfetto_parser.complex.get_power_rails!
    :rails: List of rails to plot
    :plot_stacked: If True, plot all rails power vs time in a stacked bar graph.
    :plot_total: If True, plot the total average power vs time.
    :title: The display title of the figure. Defaults to "Power Rails" if not provided.
    :filename: Custom filename (without extension) for the saved files.
               If not provided, derived from title.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    """
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    if df_power.empty:
        logging.warning("Unable to create power rails graph, missing data")
        return

    # Fill NaN values with previous power values
    df_power = df_power.copy()
    df_power.fillna(method="backfill", inplace=True)
    df_power.index = (df_power.index - df_power.index[0]) / 1000000000
    df_power["Total"] = df_power.sum(axis=1)

    # Format graphs
    tick_fontsize = 10
    label_fontsize = 12
    title_fontsize = 14
    figsize = (12, 5)

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "Power Rails"
    )

    # Plot average power per rail
    ax = df_power.drop(["Total"], axis=1).mean(axis=0).plot(kind="bar", figsize=figsize)
    ax.set_xlabel("Rails", fontsize=label_fontsize)
    ax.set_ylabel("Power (Watts)", fontsize=label_fontsize)
    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
    ax.set_title(display_title, fontsize=title_fontsize)
    if not hide_plot:
        plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, f"per_rail_avg_power-{save_filename}.png")
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)

    for rail in rails:
        ax = df_power[rail].plot(figsize=figsize)
        ax.set_ylabel("Power (Watts)", fontsize=label_fontsize)
        ax.set_xlabel("Duration (s)", fontsize=label_fontsize)
        ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
        ax.set_title(f"{rail}", fontsize=title_fontsize)
        if not hide_plot:
            plt.show()
        if savepath is not None:
            Path(savepath).mkdir(parents=True, exist_ok=True)
            savename = os.path.join(savepath, f"{rail}_power-{save_filename}.png")
            ax.figure.savefig(
                savename,
                bbox_inches="tight",
                transparent=transparent,
            )

    if plot_stacked:
        ax = df_power.drop(["Total"], axis=1).plot.bar(
            stacked=True, width=1.0, figsize=figsize
        )
        ax.set_ylabel("Power (Watts)", fontsize=label_fontsize)
        ax.set_xlabel("Duration (s)", fontsize=label_fontsize)
        ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
        ax.set_title("Total Rails Power", fontsize=title_fontsize)
        handles, labels = ax.get_legend_handles_labels()
        plt.legend(reversed(handles), reversed(labels), bbox_to_anchor=(1.0, 1.0))
        plt.locator_params(axis="x", nbins=50)
        if not hide_plot:
            plt.show()
        if savepath is not None:
            Path(savepath).mkdir(parents=True, exist_ok=True)
            savename = os.path.join(
                savepath, f"total_stacked_power-{save_filename}.png"
            )
            ax.figure.savefig(
                savename,
                bbox_inches="tight",
                transparent=transparent,
            )

    if plot_total:
        ax = df_power["Total"].plot(figsize=figsize)
        ax.set_ylabel("Power (Watts)", fontsize=label_fontsize)
        ax.set_xlabel("Duration (s)", fontsize=label_fontsize)
        ax.set_title("Total Rails Power", fontsize=title_fontsize)
        if not hide_plot:
            plt.show()
        if savepath is not None:
            Path(savepath).mkdir(parents=True, exist_ok=True)
            savename = os.path.join(savepath, f"total_power-{save_filename}.png")
            ax.figure.savefig(
                savename,
                bbox_inches="tight",
                transparent=transparent,
            )


def create_thread_ipc_graphs(
    ipc_df: pd.DataFrame,
    cluster_map: dict,
    epsilon: float,
    title=None,
    savepath=None,
    transparent=None,
    darkmode=False,
    hide_plot=False,
):
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    # Copy dataframe
    df_input = ipc_df.copy()

    if df_input.empty:
        logging.error("provided ipc_df does not contain any information")
        return

    # Filter out missing data
    df_input = df_input.dropna().reset_index(drop=True)

    PLOT_CLUSTER_NUMBER = [2, 3, 4]
    uxs = UxStyler()
    uxs.set_darkmode(darkmode)

    cluster_count = len(cluster_map)
    if cluster_count in PLOT_CLUSTER_NUMBER:
        if cluster_count == 2:
            cb_col = [uxs.col_little, uxs.col_mid]
        elif cluster_count == 3:
            cb_col = [uxs.col_little, uxs.col_mid, uxs.col_big]
        elif cluster_count == 4:
            cb_col = uxstyler.palette_mod(cluster_count)
    else:
        logging.warning(
            "Provided number of cluster has not been used before, colorbars may end up in weird places"
        )
        cb_col = uxstyler.palette_mod(cluster_count)

    cluster_colormap = {}
    cluster_col_strings = {}
    for cluster, col in zip(cluster_map.keys(), cb_col):
        cluster_col_strings[cluster] = col
        cluster_colormap[cluster] = mpl.colors.LinearSegmentedColormap.from_list(
            name=f"cmap_{cluster}", colors=["#ffffff", col]
        )

    def select_color(val, max_, min_, cmap):
        return cmap((val - min_) / (max_ - min_))

    LABEL_FONT_SIZE = 22
    bar_width = 0.4
    padding = 0.1
    group_width = (bar_width + padding) * (len(cluster_map.keys()) + 1)
    ipc_axis_width = 16

    def normalise_count(count):
        return math.log(count) + 1

    def denormalise_count(val):
        return round(math.exp(val - 1))

    for thread, group in df_input.groupby("thread_name"):
        group = (
            group.groupby(["cluster", "freq", "IPC"]).size().reset_index(name="count")
        )
        freqs = sorted(group["freq"].unique())
        num_freqs = len(freqs)

        fig, ax = plt.subplots(figsize=(ipc_axis_width, num_freqs / 2))
        ax.set_xlim(0, group["IPC"].max() + padding)
        ax.set_ylim(-bar_width / 2, num_freqs * group_width)
        legend_list = []
        set_colorbar_name = False
        for i, cluster in enumerate(cluster_map.keys()):
            sub_group = group[group["cluster"] == cluster]
            if sub_group.empty:
                continue

            max_count = sub_group["count"].max()
            min_count = sub_group["count"].min()
            normalised_max_count = normalise_count(max_count)
            normalised_min_count = normalise_count(min_count)

            cmap = cluster_colormap.get(cluster)
            _colors = [
                (0, select_color(normalised_min_count, normalised_max_count, 0, cmap)),
                (1, select_color(normalised_max_count, normalised_max_count, 0, cmap)),
            ]
            _cm = mpl.colors.LinearSegmentedColormap.from_list("0", _colors)
            _norm = mpl.colors.Normalize(
                vmin=normalised_min_count, vmax=normalised_max_count
            )
            _sm = plt.cm.ScalarMappable(cmap=_cm, norm=_norm)

            _cb = ax.figure.colorbar(
                _sm,
                ax=ax,
                pad=0.04,
                drawedges=False,
                aspect=2 * num_freqs,
                fraction=0.02,
            )

            len_ticks = 10

            def get_tick_loc(i):
                return (
                    normalised_min_count
                    + (normalised_max_count - normalised_min_count)
                    / (len_ticks - 1)
                    * i
                )

            tick_locs = [get_tick_loc(i) for i in range(len_ticks)]
            tick_vals = [denormalise_count(loc) for loc in tick_locs]

            _cb.set_ticks(tick_locs)
            _cb.set_ticklabels([str(v) for v in tick_vals])
            _cb.ax.tick_params(labelsize=16)

            if not set_colorbar_name:
                _cb.ax.set_ylabel("Number of samples", fontsize=LABEL_FONT_SIZE)
                set_colorbar_name = True

            col = cluster_col_strings[cluster]
            _patch = mpl.patches.Patch(facecolor=col, label=cluster)
            legend_list.append(_patch)

            for j, freq in enumerate(freqs):
                sub = sub_group[sub_group["freq"] == freq]
                base_y = j * group_width + i * (bar_width + padding)

                for _, row in sub.iterrows():
                    ipc_value = row["IPC"]
                    current_normalised_count = normalise_count(row["count"])
                    colour = select_color(
                        current_normalised_count, normalised_max_count, 0, cmap
                    )
                    rect = mpl.patches.Rectangle(
                        (ipc_value - epsilon / 2, base_y),
                        epsilon,
                        bar_width,
                        facecolor=colour,
                        edgecolor=col,
                    )
                    ax.add_patch(rect)

        ax.set_yticks(
            [i * group_width + 1.5 * bar_width + padding for i in range(num_freqs)]
        )
        ax.set_yticklabels([f"{f / 1e6}" for f in freqs])
        ax.tick_params(axis="x", labelsize=16)
        ax.tick_params(axis="y", labelsize=16)

        plt.ylabel("Frequency (GHz)", fontsize=LABEL_FONT_SIZE)
        plt.xlabel("IPC", fontsize=LABEL_FONT_SIZE)
        plt.tight_layout()

        legend = ax.legend(handles=legend_list, fontsize="small")
        legend_frame = legend.get_frame()

        # Set darkmode
        if darkmode:
            fig.set_facecolor("black")
            ax.set_facecolor("black")
            legend_frame.set_color("black")
            legend_frame.set_edgecolor("white")
        else:
            fig.set_facecolor("white")
            ax.set_facecolor("white")

        if title is not None:
            plt.title(f"{title} for thread {thread}", fontsize=LABEL_FONT_SIZE)
        else:
            plt.title(
                f"IPC variation over frequency for thread {thread}",
                fontsize=LABEL_FONT_SIZE,
            )

        # Show and save figure
        if not hide_plot:
            plt.show()
        if savepath is not None:
            Path(savepath).mkdir(parents=True, exist_ok=True)
            savename = os.path.join(savepath, f"ipc-{title}-{thread}.png")
            ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_freq_summary_graph(
    df_thread: pd.DataFrame,
    cluster_map: dict,
    freq_ranges: list,
    num_threads=None,
    show_sum_of_other_threads=False,
    landscape=True,
    thread_censor_details=[],
    thread_label_scale_factor=1.0,
    time_lim=None,
    title="",
    filename=None,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath=None,
    hide_plot=False,
):
    """
    Create a figure showing threads in descending order based on their duration.
    The figure also shows the time and frequency spent on each cluster for each thread.

    :df_thread:  The pandas.DataFrame with the data to plot.
                  Get this from pyfetto.perfetto_parser.complex.get_thread_time_and_freq_cluster_residency_bounded!
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :freq_ranges: A list of tuples with min and max frequencies for each cluster (in MHz).
    :num_threads: The number of threads to plot. If None, all threads will be plotted.
    :show_sum_of_other_threads: If True and num_threads is set, the rest of the threads will be summed up and plotted together.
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
    :time_lim: The limit on the Time axis.
    :narrow: If True, the figure will be narrow.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :hide_plot: If False (default), display plot interactively. If True, only save to file.
    """
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    # Copy dataframe
    df_input = df_thread.copy()

    # Check for bad dataframe
    if df_input.empty:
        logging.error("Provided df_thread does not contain any information")
        return

    # Check and filter for unknown frequencies
    UNKNOWN_VALUE = -1
    active_dur = sum(df_input["dur_ms"])
    unknown_active_dur = sum(df_input[df_input["freq"] == UNKNOWN_VALUE]["dur_ms"])
    unknown_perc = unknown_active_dur / active_dur * 100.0
    if unknown_perc == 100.0:
        logging.error("Provided df_thread contains only unknown frquencies")
        return
    elif unknown_perc > 0.0:
        logging.warning(
            f"Active time with unknown frequency ({unknown_perc:.2f}%) ignored"
        )
        df_no_unknowns = df_input[df_input["freq"] != UNKNOWN_VALUE]
    elif unknown_perc < 0.0:
        logging.error(
            "Impossible condition, unknown time percentage calculated is not valid"
        )
        return
    else:
        df_no_unknowns = df_input

    # Choose number of threads and make rest-of rows
    SUM_OF_OTHER_THREADS_PROCESS_NAME = "Sum Of Other Threads"
    SUM_OF_OTHER_THREADS_THREAD_NAME = ""
    SUM_OF_OTHER_THREADS_PID = -1
    SUM_OF_OTHER_THREADS_TGID = -1
    t_df_thread_dur = (
        df_input[["process_name", "thread_name", "pid", "tgid", "dur_ms"]]
        .groupby(by=["process_name", "thread_name", "pid", "tgid"])
        .sum()
    )
    t_df_thread_dur = t_df_thread_dur.reset_index()
    t_df_thread_dur = t_df_thread_dur.sort_values("dur_ms", ascending=False)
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
        ["process_name", "thread_name", "pid", "tgid"]
    ).index
    t_idx_no_unknowns = df_no_unknowns.set_index(
        ["process_name", "thread_name", "pid", "tgid"]
    ).index
    df_num_filtered = df_no_unknowns[t_idx_no_unknowns.isin(idx_dur_filtered)]

    if show_sum_of_other_threads:
        t_df_rest = df_no_unknowns[~t_idx_no_unknowns.isin(idx_dur_filtered)]
        t_df_rest = (
            t_df_rest[["cluster", "freq", "dur_ms"]].groupby(["cluster", "freq"]).sum()
        )
        t_df_rest = t_df_rest.reset_index()
        t_df_rest.loc[:, "process_name"] = SUM_OF_OTHER_THREADS_PROCESS_NAME
        t_df_rest.loc[:, "thread_name"] = SUM_OF_OTHER_THREADS_THREAD_NAME
        t_df_rest.loc[:, "pid"] = SUM_OF_OTHER_THREADS_PID
        t_df_rest.loc[:, "tgid"] = SUM_OF_OTHER_THREADS_TGID
        t_df_rest = t_df_rest[
            ["process_name", "thread_name", "pid", "tgid", "cluster", "freq", "dur_ms"]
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
    if len(thread_censor_details) != 0:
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
        t_list_freq = t_df_cluster["freq"].unique().tolist()
        t_list_freq.sort()
        cluster_freqs.append(t_list_freq)

    idx_dur_filtered_list = idx_dur_filtered.to_list()
    if show_sum_of_other_threads:
        idx_dur_filtered_list.append(
            (
                SUM_OF_OTHER_THREADS_PROCESS_NAME,
                SUM_OF_OTHER_THREADS_THREAD_NAME,
                SUM_OF_OTHER_THREADS_PID,
                SUM_OF_OTHER_THREADS_TGID,
            )
        )

    dfdata_plot = []
    for process_name, thread_name, pid, tgid in idx_dur_filtered_list:
        t_df_thread_iter = df_thread_censored[
            (df_thread_censored["process_name"] == process_name)
            & (df_thread_censored["thread_name"] == thread_name)
            & (df_thread_censored["pid"] == pid)
            & (df_thread_censored["tgid"] == tgid)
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

        t_dfcols_all_freq_iter = ["thread", "cluster", "freq", "dur"]
        t_dfdata_all_freq_iter = []
        for cluster_name, freqs in zip(cluster_map.keys(), cluster_freqs):
            for freq in freqs:
                t_df_freq_iter = t_df_thread_iter[
                    (t_df_thread_iter["cluster"] == cluster_name)
                    & (t_df_thread_iter["freq"] == freq)
                ]
                if t_df_freq_iter.empty:
                    t_dfdata_all_freq_iter.append(
                        [t_str_thread_label_iter, cluster_name, freq, 0]
                    )
                elif t_df_freq_iter.index.size == 1:
                    t_dfdata_all_freq_iter.append(
                        [
                            t_str_thread_label_iter,
                            cluster_name,
                            freq,
                            t_df_freq_iter.loc[:, "dur_ms"].iat[0],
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
        t_df_cum_iter.loc[:, "dur_cum_ms"] = t_df_all_freq_iter["dur"].cumsum()
        t_df_cum_iter = t_df_cum_iter[["thread", "cluster", "freq", "dur_cum_ms"]]
        dfdata_plot.append(t_df_cum_iter)

    df_plot = pd.concat(dfdata_plot)

    # Prep info for plotting, includes:
    # 1. Make cluster sequence and frequencies
    # 2. Make color schemes and colorbars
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

    r_freq_ranges = freq_ranges.copy()
    r_freq_ranges.reverse()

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

    def select_color(val, max_, min_, cmap):
        return cmap((val - min_) / (max_ - min_))

    # Calculate graph dimensions
    time_axis_width = (
        uxstyler.FIG_WIDTH_FULL if not narrow else uxstyler.FIG_WIDTH_2THIRD
    )
    thread_scaling_factor = 1
    thread_axis_width = len(set(df_plot["thread"])) * thread_scaling_factor * 0.5

    if not landscape:
        fig, ax = plt.subplots(figsize=(time_axis_width, thread_axis_width))
    else:
        fig, ax = plt.subplots(figsize=(thread_axis_width, time_axis_width))

    # Plot stacked bar chart
    for _cluster, _freqs, _cmap, _freq_ranges in zip(
        r_cluster_seq, r_cluster_freqs, r_cluster_colormap, r_freq_ranges
    ):
        for _freq in _freqs:
            pdf = df_plot[(df_plot["cluster"] == _cluster) & (df_plot["freq"] == _freq)]
            pdf.reset_index(inplace=True)
            if not landscape:
                sns.barplot(
                    ax=ax,
                    x=pdf["dur_cum_ms"],
                    y=pdf.index,
                    color=select_color(_freq, _freq_ranges[1], 0, _cmap),
                    linewidth=0,
                    width=0.75,
                    saturation=1,
                    orient="h",
                )
            else:
                sns.barplot(
                    ax=ax,
                    y=pdf["dur_cum_ms"],
                    x=pdf.index,
                    color=select_color(_freq, _freq_ranges[1], 0, _cmap),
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
    FREQ_DISP_FACTOR = 1e-3
    FREQ_ROUNDING_FACTOR = 3
    LABEL_FONT_SIZE = 16  # create_thread_summary_graph uses 24, but size does not match

    cluster_freq_list = {}
    for cluster, present_freqs, range_freqs in zip(
        cluster_seq, cluster_freqs, freq_ranges
    ):
        freq_list = [*present_freqs, *range_freqs]
        freq_list = [
            round(f * FREQ_DISP_FACTOR, FREQ_ROUNDING_FACTOR) for f in freq_list
        ]  # TODO: force rounding due to inaccurate freq_ranges
        freq_list = list(set(freq_list))
        freq_list.sort()
        cluster_freq_list[cluster] = freq_list

    for i, (_cluster, _cmap, _pad) in enumerate(
        zip(r_cluster_seq, r_cluster_colormap, cb_padding)
    ):
        _min_freq = min(cluster_freq_list[_cluster])
        _max_freq = max(cluster_freq_list[_cluster])

        _colors = [
            (0, select_color(_min_freq, _max_freq, 0, _cmap)),
            (1, select_color(_max_freq, _max_freq, 0, _cmap)),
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

    if not landscape:
        legend = ax.legend(handles=legend_list, fontsize="small")
    else:
        legend = ax.legend(handles=legend_list, fontsize="small")
    legend_frame = legend.get_frame()

    # Set darkmode
    if darkmode:
        fig.set_facecolor("black")
        ax.set_facecolor("black")
        legend_frame.set_color("black")
        legend_frame.set_edgecolor("white")
    else:
        fig.set_facecolor("white")
        ax.set_facecolor("white")

    display_title, save_filename = _resolve_title_and_filename(
        title, filename, "Thread Frequency Summary"
    )

    # Plot titles and labels
    if not landscape:
        pad_title = None
        plt.xlabel("Time (ms)", fontsize=LABEL_FONT_SIZE)
        plt.ylabel("Threads", fontsize=LABEL_FONT_SIZE)
        if time_lim:
            ax.set_xlim(0, time_lim)
    else:
        pad_title = max(67.5 * len(cluster_seq), 110)
        plt.ylabel("Time (ms)", fontsize=LABEL_FONT_SIZE)
        plt.xlabel("Threads", fontsize=LABEL_FONT_SIZE)
        if time_lim:
            ax.set_ylim(0, time_lim)

    plt.title(display_title, pad=pad_title, fontsize=LABEL_FONT_SIZE)

    # Show and save figure
    if not hide_plot:
        plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, f"thread_freq-{save_filename}.png")
        ax.figure.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_thread_summary_comparison_graph(
    df_comparison: pd.DataFrame,
    cluster_map: dict,
    num_threads=None,
    show_sum_of_other_threads=False,
    landscape=True,
    thread_censor_details=[],
    interposed_bars=True,
    max_bar_span=0.60,
    bar_span_delta=0.30,
    bar_alpha=0.5,
    title="",
    annotate_diffs=True,
    time_lim=None,
    display_time_axis_labels_in_seconds=True,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath=None,
    filename="comparison",
    hide_plot=False,
):
    """
    Create a figure showing threads in descending order based on their duration.
    The figure also shows the time spent on each cluster for each thread.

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
    :time_lim: (Optional) The limit on the Time axis.
    :display_time_axis_labels_in_seconds: (default: True) If True, time axis data will be converted from ms to s for readability.
                Otherwise, the units on the time axis will remain as ms.
    :narrow: (default: False) If True, the figure will be narrow.
    :transparent: (default: False) If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: (default: False) If True, the figure will be more visible when inserted in a document with dark background.
               This is useful if it is also transparent.
    :savepath: (Optional) The path where to save the chart to disk.
               If string is empty, the chart will not be saved.
    :filename: (default: "comparison") Custom filename (without extension) for the saved file.
    :hide_plot: (Optional) If False (default), display plot interactively. If True, only save to file.
    """
    # Handle plot display logic
    hide_plot = _handle_plot_display(hide_plot)

    if df_comparison.empty:
        logging.warning("Unable to create thread comparison graph, missing data")
        return

    # Take a local copy so that we don't alter the original
    df_comparison = df_comparison.copy()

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

    RUNTIME_MS = "runtime_ms"
    RUNTIME_S = "runtime_s"
    trace_names = [
        runtime_col[len(RUNTIME_MS) :]
        for runtime_col in df_comparison.columns
        if runtime_col.startswith(RUNTIME_MS)
    ]

    # keeping the runtimes of threads on each cluster
    runtime_columns = []
    for cluster in cluster_map:
        for trace_name in trace_names:
            runtime_columns.append(f"{cluster}{RUNTIME_MS}{trace_name}")

    column_names_to_keep.extend(runtime_columns)

    # Combine process and thread names into single column
    df_comparison["Thread"] = (
        df_comparison["process_name"] + ":" + df_comparison["thread_name"]
    )

    if display_time_axis_labels_in_seconds:
        time_label = "Duration (s)"
        runtime_unit = RUNTIME_S
    else:
        time_label = "Time (ms)"
        runtime_unit = RUNTIME_MS

    if display_time_axis_labels_in_seconds:
        # converting runtime milliseconds to seconds
        for cluster in cluster_map:
            for trace_name in trace_names:
                runtime_seconds_col = f"{cluster}{RUNTIME_S}{trace_name}"
                column_names_to_keep.append(runtime_seconds_col)
                df_comparison[runtime_seconds_col] = (
                    df_comparison[f"{cluster}{RUNTIME_MS}{trace_name}"] / 1000
                )

    # Limit number of threads shown
    if num_threads is not None:
        df_top_threads = df_comparison.head(num_threads)
        if show_sum_of_other_threads:
            df_discarded_threads = df_comparison.tail(
                df_comparison.shape[0] - num_threads
            )
            s_discarded_sum = df_discarded_threads.sum()
            s_discarded_sum["Thread"] = "Sum Of Other Threads"
            df_comparison = pd.concat(
                [df_top_threads, s_discarded_sum.to_frame().T],
                axis=0,
                ignore_index=True,
            )
        else:
            df_comparison = df_top_threads

    # Update threads labels
    if len(thread_censor_details) != 0:
        if not validate_rules(thread_censor_details):
            thread_censor_details = clean_rules(thread_censor_details)
            logging.warning(
                "Provided thread_censor_details is incomplete, ignoring broken rules"
            )
        df_comparison = censor_thread_df(df_comparison, "Thread", thread_censor_details)

    # Remove all unused columns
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
        time_axis_title=time_label,
        value_axis_title="Threads",
        landscape=landscape,
        interposed_bars=interposed_bars,
        max_bar_span=max_bar_span,
        bar_span_delta=bar_span_delta,
        bar_alpha=bar_alpha,
        annotate_diffs=annotate_diffs,
        annotate_str_func=lambda diff: f"{diff / (10**3):+.2f} s",
        value_figsize_scale_factor=0.6,
        time_lim=time_lim,
        title=title,
        narrow=narrow,
        darkmode=darkmode,
        transparent=transparent,
        savepath=savepath,
        save_filename=f"thread_comparison-{filename}",
        hide_plot=hide_plot,
    )


def create_freq_and_idle_comparison_graph(
    comparison_breakdown,
    landscape=True,
    time_lim=None,
    interposed_bars=True,
    max_bar_span=0.60,
    bar_span_delta=0.30,
    bar_alpha=0.5,
    title="",
    annotate_diffs=True,
    narrow=False,
    transparent=False,
    darkmode=False,
    savepath=None,
    filename="comparison",
    hide_plot=False,
):
    """
    Create a figure showing comparison differences in duration for frequencies in descending order.
    The figure also shows the absolute time spent at each frequency.

    :comparison_breakdown: The dictionary of pandas.Dataframes obtained from pyfetto.perfetto_parser.complex.get_comparison_for_idle_and_frequency_breakdown_bounded!
    :landscape: (default: True) If False, the figure will be vertical.
    :interposed_bars: (default: True) If True, the resulting graphs will have interposed (overlapping) bars for each trace.
        If False, the bars will be stacked side by side.
    :max_bar_span: (default: 0.6) The maximum thickness of a bar in the resulting graph. If `interposed_bars` is False, this thickness is divided among number of traces.
    :bar_span_delta:(default: 0.3) The difference in thickness between different category bars in a graph (for `interposed_bars` set to True).
    :bar_alpha: (default: 0.5) The transparency value of the bars.
    :title: (default: "") The suptitle of the figure.
    :annotate_diffs: (default: True) If True, plot will show differences annotated on the bars
    :time_lim: (Optional) The limit on the Time axis.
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

    DUR_S = "dur_s"
    DIFF = "_diff"

    trace_name_cols = [
        trace_name_col
        for trace_name_col in comparison_breakdown.columns
        if trace_name_col.startswith(DUR_S) and not trace_name_col.endswith(DIFF)
    ]

    trace_names = [
        trace_name_col[trace_name_col.find(DUR_S) + len(DUR_S) :]
        for trace_name_col in trace_name_cols
    ]

    # Ensure STR_VALUE exists (if upstream already created it, we keep it)
    if STR_VALUE not in comparison_breakdown.columns:
        comparison_breakdown[STR_VALUE] = None

    # Create / overwrite labels in a single-DF-native way (no splitting to dict/dfs)
    idle_indices = comparison_breakdown[NAME] == CPU_IDLE
    active_indices = ~idle_indices

    # creating a separate column for labelling idle states and frequencies in MHz
    comparison_breakdown.loc[active_indices, STR_VALUE] = (
        comparison_breakdown.loc[active_indices, VALUE]
        .astype(float)
        .map(lambda val: f"{val / 1000}")
    )
    comparison_breakdown.loc[idle_indices, STR_VALUE] = (
        comparison_breakdown.loc[idle_indices, VALUE]
        .astype(float)
        .astype(int)
        .map(lambda val: f"Idle State {val}")
    )

    # sorting according to frequency values, ascending to have max runtime at top
    # (sort within each cpu_id; using a stable sort helps keep any ties deterministic)
    comparison_breakdown.sort_values(
        by=[CPU_ID, VALUE], inplace=True, ascending=True, kind="mergesort"
    )
    comparison_breakdown.reset_index(drop=True, inplace=True)

    time_label = "Duration (s)"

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
        time_axis_title=time_label,
        value_axis_title="Frequency (MHz)",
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
        time_lim=time_lim,
        title=title,
        narrow=narrow,
        darkmode=darkmode,
        transparent=transparent,
        savepath=savepath,
        save_filename=f"freq_comparison-{filename}",
        hide_plot=hide_plot,
    )


def _create_comparison_chart_helper(
    comparison_df,
    categories,
    absolute_col_format_str,
    diff_col_format_str,
    trace_names,
    value_tick_labels,
    time_axis_title,
    value_axis_title,
    *,
    separate_category_plotting=False,
    freq_comparison_df=None,
    value_tick_labels_dict=None,
    landscape=True,
    interposed_bars=True,
    max_bar_span=0.6,
    bar_span_delta=0.3,
    bar_alpha=0.5,
    title="Comparison graph",
    annotate_diffs=True,
    annotate_str_func=lambda val: str(val),
    value_figsize_scale_factor=0.6,
    title_font_size=35,
    subtitle_font_size=30,
    label_font_size=24,
    value_label_font_size=20,
    time_lim=None,
    narrow=True,
    darkmode=False,
    transparent=False,
    savepath=None,
    save_filename="comparison_savefile",
    hide_plot=False,
):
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
    :time_axis_title: The title for the time axis.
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
    :label_font_size: (default: 24) font size for the time labels.
    :value_label_font_size: (default: 20) font size for the value labels.
    :time_lim: (Optional) The limit on the Time axis.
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
        # for category, df in freq_comparison_df.items():
        #     max_value_length = max(max_value_length, len(df))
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
        figsize_time_axis = 5
    else:
        figsize_time_axis = 7.5

    n_plots = len(categories)

    # number of clusters plus space for labels
    figsize_time_axis = figsize_time_axis * (n_plots + 1)

    fig, axs = plt.subplots(
        1,
        n_plots,
        sharey=not separate_category_plotting,
        figsize=(figsize_time_axis, figsize_value_axis),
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

        ax.set_title(f"{category}\n", fontsize=subtitle_font_size)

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
            ax.set_xlabel(time_axis_title, fontdict={"fontsize": label_font_size})
            ax.tick_params(axis="x", which="major", labelsize=value_label_font_size)
            ax.tick_params(axis="y", which="major", labelsize=value_label_font_size)
            ax.set_yticks(positions)

            # draw labels only if separate category plotting or the first axis
            if index == 0 or separate_category_plotting:
                ax.set_ylabel(value_axis_title, fontdict={"fontsize": label_font_size})
                ax.set_yticklabels(value_tick_labels)

            if time_lim:
                ax.set_xlim(0, time_lim)
        else:
            ax.margins(y=0.1, x=0)
            ax.set_ylabel(time_axis_title, fontdict={"fontsize": label_font_size})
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

            if time_lim:
                ax.set_ylim(0, time_lim)

        # grid lines set to light gray
        ax.set_zorder(3)
        ax.grid(visible=True, color="0.8")

        # Set darkmode
        if darkmode:
            ax.set_facecolor("black")
        else:
            ax.set_facecolor("white")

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

    # Set darkmode
    legend_frame = legend.get_frame()
    if darkmode:
        fig.set_facecolor("black")
        legend_frame.set_facecolor("black")
    else:
        fig.set_facecolor("white")
        legend_frame.set_facecolor("white")

    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, f"{save_filename}.png")
        fig.figure.savefig(savename, bbox_inches="tight", transparent=transparent)

    if not hide_plot:
        plt.show()


# CPU Utility and Throughput Calculations


def _get_cluster(
    cpu: int,
    cluster_map: dict,
):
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
    cluster_capacity_map: dict,
    cluster_map: dict,
    freq_ranges: list,
    cpu_color_map=None,
    title="",
    transparent=False,
    darkmode=False,
    savepath=None,
):
    """
    Create a figure with 3 plots showing system properties when total CPU utility varies.
    First plot shows percentage of time the system spent in a total utility range.
    Second plot shows percentage of total CPU utility each CPU supplies.
    Third plot shows average CPU utility and how utilised a CPU is.

    :df_utility_summary: The pandas dataframe with the data to plot. Get this from |pyfetto.perfetto_parser.complex.get_cpu_utility_summary|.
    :cluster_capacity_map: A dict describing the utility capacity of each cluster. Example: |{"A55": 158, ...}|.
    :cluster_map: A dict describing which CPUs correspond to which cluster.
    :freq_ranges: A list of tuples with min and max frequencies for each cluster (in MHz).
    :cpu_color_map: Optional dict describing the color each CPU is represented in, in hex format.
    :title: The suptitle of the figure.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
    :savepath: The path where to save the chart to disk.
               The filename is generated automatically, using the title parameter.
               If string is empty, the chart will not be saved.
    """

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
            (cluster, max_freq)
            for cluster, (_, max_freq) in zip(cluster_map.keys(), freq_ranges)
        ]
    )

    # Prep colors and info for per-cpu-related plots
    # Color selection logic
    # 1. Assign each color to a cluster.
    #    a. 4 clusters: blue (littles), orange (low-mids), yellow (high-mids), green (elp).
    #    b. 3 clusters: blue (littles), orange (mids), green (elp).
    #    c. 2 clusters: blue (littles), orange (mids).
    # 2. Assign desaturated colors to CPUs from big numbers down to smaller numbers.

    BLUE_DESAT_TRANSIENT = ["#0091bd", "#65accd", "#9cc7de", "#cee3ee"]
    ORANGE_DESAT_TRANSIENT = ["#ff6a00", "#ff924f", "#ffb789", "#ffdbc3"]
    YELLOW_DESAT_TRANSIENT = ["#ffc800", "#ffd55f", "#ffe396", "#fff1cb"]
    GREEN_DESAT_TRANSIENT = ["#96d600", "#b4e15f", "#cfeb96", "#e8f5cb"]

    if cpu_color_map is None:
        cpu_color_map = {}
        # Check if we can accomodate set of cpus with color
        if 1 <= len(cluster_map) and len(cluster_map) <= 4:
            for cluster in cluster_map:
                if 4 < len(cluster_map[cluster]):
                    raise Exception(
                        f"This cluster ({cluster}) has more than 4 CPUS so colors cannot be selected \
                                     automatically. Please provide your own color mapping via cpu_color_map."
                    )
        else:
            raise Exception(
                f"Current cluster_map specifies a platform with more than 4 clusters so colors cannot be \
                            selected automatically. Please provide your own color mapping via cpu_color_map."
            )

        # Otherwise we can automatically select colors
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
                logging.error(
                    f"cpu value {cpu} specified in cpu_cluster_map does not correspond to a cpu in cluster_map"
                )
                return False
            else:
                cpu_cluster_name_map[f"{cpu}"] = cluster

    # Graph setup
    uxs = uxstyler.UxStyler()
    if darkmode:
        uxs.set_darkmode(True)
        plt.style.use("dark_background")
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

    if title:
        ax1.set_title(title)
    else:
        ax1.set_title(f"CPU Utility Heatmap")

    # Duration ratio plot
    ETC_COLOR = "#333e48"
    ax1.bar(
        [i + 0.5 for i in range(len(utility_range_boundary_labels) - 1)],
        [i * 100 for i in dur_perc_data],
        width=0.82,
        color=ETC_COLOR,
    )
    ax1.set_ylabel("Time in Total Util. Range / Total Trace Time [%]")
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
            f"{cluster_capacity_map[_get_cluster(cpu, cluster_map)]} units\n({cluster_max_freq_map[_get_cluster(cpu, cluster_map)]} MHz)"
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
    plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, "cpuutil-{}.png".format(title))
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)


def create_throughput_heatmap_graph(
    df_throughput_summary: pd.DataFrame,
    cpu_throughput_max_dict: dict,
    cluster_map: dict,
    freq_ranges: list,
    cpu_color_map=None,
    title="",
    transparent=False,
    darkmode=False,
    savepath=None,
):
    """
    Create a figure with 3 plots showing system properties when total CPU throughput varies.
    First plot shows percentage of time the system spent in a total throughput range.
    Second plot shows percentage of total instructions each CPU supplies.
    Third plot shows average CPU throughput and how utilised a CPU is (percentage of throughput against max recorded).

    :df_throughput_summary: The pandas dataframe with the data to plot. Get this from |pyfetto.perfetto_parser.complex.get_throughput_summary|.
    :cpu_throughput_max_dict: A dict describing the max recorded throughput of each cpu. Get this from |pyfetto.perfetto_parser.complex.get_cpu_throughput_max_dict|.
    :cluster_map: A dict describing which CPUs correspond to which cluster.
    :freq_ranges: A list of tuples with min and max frequencies for each cluster (in MHz).
    :cpu_color_map: Optional dict describing the color each CPU is represented in, in hex format.
    :title: The suptitle of the figure.
    :transparent: If True, the figure saved in the savepath will be transparent when inserted in a document.
    :darkmode: If True, the figure will be more visible when inserted in a document with dark background.
    :savepath: The path where to save the chart to disk.
               The filename is generated automatically, using the title parameter.
               If string is empty, the chart will not be saved.
    """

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
            (cluster, max_freq)
            for cluster, (_, max_freq) in zip(cluster_map.keys(), freq_ranges)
        ]
    )

    # Prep colors and info for per-cpu-related plots
    # Color selection logic
    # 1. Assign each color to a cluster.
    #    a. 4 clusters: blue (littles), orange (low-mids), yellow (high-mids), green (elp).
    #    b. 3 clusters: blue (littles), orange (mids), green (elp).
    #    c. 2 clusters: blue (littles), orange (mids).
    # 2. Assign desaturated colors to CPUs from big numbers down to smaller numbers.

    BLUE_DESAT_TRANSIENT = ["#0091bd", "#65accd", "#9cc7de", "#cee3ee"]
    ORANGE_DESAT_TRANSIENT = ["#ff6a00", "#ff924f", "#ffb789", "#ffdbc3"]
    YELLOW_DESAT_TRANSIENT = ["#ffc800", "#ffd55f", "#ffe396", "#fff1cb"]
    GREEN_DESAT_TRANSIENT = ["#96d600", "#b4e15f", "#cfeb96", "#e8f5cb"]

    if cpu_color_map is None:
        cpu_color_map = {}
        # Check if we can accomodate set of cpus with color
        if 1 <= len(cluster_map) and len(cluster_map) <= 4:
            for cluster in cluster_map:
                if 4 < len(cluster_map[cluster]):
                    raise Exception(
                        f"This cluster ({cluster}) has more than 4 CPUS so colors cannot be selected \
                                     automatically. Please provide your own color mapping via cpu_color_map."
                    )
        else:
            raise Exception(
                f"Current cluster_map specifies a platform with more than 4 clusters so colors cannot be \
                            selected automatically. Please provide your own color mapping via cpu_color_map."
            )

        # Otherwise we can automatically select colors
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
                logging.error(
                    f"cpu value {cpu} specified in cpu_cluster_map does not correspond to a cpu in cluster_map"
                )
                return False
            else:
                cpu_cluster_name_map[f"{cpu}"] = cluster

    # Graph setup
    if darkmode:
        uxs = uxstyler.UxStyler()
        uxs.set_darkmode(True)
        plt.style.use("dark_background")
    else:
        plt.style.use("default")
        uxs = uxstyler.UxStyler()
        uxs.set_darkmode(False)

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

    if title:
        ax1.set_title(title)
    else:
        ax1.set_title(f"CPU Throughput Heatmap")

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
    # ax2.legend(handles=legend_elem, title="CPU # / Cluster")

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
            f"{cpu_throughput_max_dict[str(cpu)]:.2f}\n({cluster_max_freq_map[_get_cluster(cpu, cluster_map)]} MHz)"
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
    plt.show()
    if savepath is not None:
        Path(savepath).mkdir(parents=True, exist_ok=True)
        savename = os.path.join(savepath, "cputput-{}.png".format(title))
        fig.savefig(savename, bbox_inches="tight", transparent=transparent)


# Misc Thread Calculations


def create_thread_energy_residency_analysis(
    thread_energy_cluster_residency_summary: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    *,
    title: Optional[str] = None,
    xlim: Optional[tuple[int, int]] = None,
    n_threads: Optional[int] = None,
    savefig_path: Optional[str] = None,
) -> None:
    """Draw a view of threads vs. energy usage, augmented with cluster information. 

    :param thread_energy_cluster_residency_summary: Dataframe to plot. Obtain from |pyfetto.perfetto_parser.complex.get_thread_energy_cluster_residency_summary|.
    :param cluster_map: List of cluster map keys in the order of little to big cores. E.g. ['A55', 'A78', 'X1'].
    :param title: Optional title of the figure. Will automatically generate if None.
    :param xlim: Optional limits for x-axis. Will automatically select if None.
    :param n_threads: Optional number of threads to be plotted. Will plot all given threads in data frame if None.
    :param savefig_path: Optional path where to save the chart to disk. Will not be saved if None.
    """
    nrg_summary_df = thread_energy_cluster_residency_summary.copy()
    cluster_seq = list(cluster_map.keys())

    # select number of threads to plot
    threads = list(set(nrg_summary_df["thread"]))
    threads.sort(
        key=(
            lambda name: sum(nrg_summary_df[nrg_summary_df["thread"] == name]["energy"])
        ),
        reverse=True,
    )
    if n_threads is not None:
        assert n_threads >= 1, (
            "Optional number of threads should be greater or equal to 1"
        )
        threads = threads[0:n_threads]

    # arbitrary set unit to Ws
    nrg_summary_df["energy"] = nrg_summary_df["energy"] / 1e6

    plot_nrg_summary_df = pd.DataFrame(columns=["thread", "cum_energy", "cluster"])
    for thread in threads:
        energy = 0.0
        for cluster in cluster_seq:
            row = nrg_summary_df[
                (nrg_summary_df["thread"] == thread)
                & (nrg_summary_df["cluster"] == cluster)
            ]
            energy += row["energy"].values[0]
            plot_nrg_summary_df.loc[len(plot_nrg_summary_df)] = [
                thread,
                energy,
                cluster,
            ]

    r_cluster_seq = cluster_seq.copy()
    r_cluster_seq.reverse()

    # set overarching appearance
    uxs = UxStyler()

    cluster_col = [uxs.col_little, uxs.col_mid, uxs.col_big]
    r_cluster_col = cluster_col.copy()
    r_cluster_col.reverse()

    time_axis_width = uxstyler.FIG_WIDTH_FULL
    thread_scaling_factor = 1
    thread_axis_width = (
        len(set(plot_nrg_summary_df["thread"])) * thread_scaling_factor * 0.3
    )
    fig, ax = plt.subplots(figsize=(time_axis_width, thread_axis_width))

    for cluster, color in zip(r_cluster_seq, r_cluster_col):
        sns.barplot(
            plot_nrg_summary_df[plot_nrg_summary_df["cluster"] == cluster],
            x="cum_energy",
            y="thread",
            color=color,
            linewidth=0,
            saturation=1,
        )

    # plot custom labels
    plt.xlabel("Estimated Energy Used [Ws]")
    plt.ylabel("Threads")
    if title is not None:
        plt.title(title)
    else:
        plt.title("Thread Analysis with Energy")
    if xlim is not None:
        plt.xlim(xlim)
    plt.grid(axis="y")

    # plot custom legend
    legend_list = []
    for i, (_cluster, _col) in enumerate(zip(cluster_seq, cluster_col)):
        if i == 0:
            _patch = mpl.patches.Patch(facecolor=_col, label=_cluster + "+DSU")
        else:
            _patch = mpl.patches.Patch(facecolor=_col, label=_cluster)
        legend_list.append(_patch)
    ax.legend(handles=legend_list, loc="lower right", fontsize="small")

    if savefig_path is not None:
        plt.savefig(savefig_path, bbox_inches="tight")

    return


def create_thread_slice_power_distribution(
    raw_thread_slice_freq_energy_power_and_cluster_residency_info: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    *,
    title: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    n_threads: Optional[int] = None,
    savefig_path: Optional[str] = None,
) -> None:
    """Draw a view of threads vs. power distribution, augmented with cluster information. 

    :param raw_thread_slice_freq_energy_power_and_cluster_residency_info: Dataframe to plot. Obtain from |pyfetto.perfetto_parser.complex.get_raw_thread_slice_freq_energy_power_and_cluster_residency_info|.
    :param cluster_map: Dict describing which cpus correspond to which cluster.
    :param title: Optional title of the figure. Will automatically generate if None.
    :param xlim: Optional limits for x-axis. Will be chosen by seaborn if None.
    :param n_threads: Optional numner of threads to plot. Will plot all given threads if None.
    :param savefig_path: Optional path where to save the chart to disk. Will not be saved if None.
    """
    cluster_seq = list(cluster_map.keys())
    df = raw_thread_slice_freq_energy_power_and_cluster_residency_info.copy()
    df = df[df["power"] != 0]

    threads = list(set(df["name"]))
    threads.sort(key=(lambda name: sum(df[df["name"] == name]["energy"])), reverse=True)
    if n_threads is not None:  # select number of threads to plot
        assert n_threads >= 1
        threads = threads[0:n_threads]
        df = df[df["name"].isin(threads)]
    thread_index = dict(zip(threads, range(len(threads))))

    df["energy_rank"] = df["name"].map(thread_index)
    df.sort_values(by=["energy_rank", "cluster"], inplace=True)

    # set overarching appearance
    uxs = UxStyler()

    time_axis_width = uxstyler.FIG_WIDTH_FULL
    thread_scaling_factor = 1
    thread_axis_width = len(set(df["name"])) * thread_scaling_factor * 0.3
    fig, ax = plt.subplots(figsize=(time_axis_width, thread_axis_width))

    cluster_col = [uxs.col_little, uxs.col_mid, uxs.col_big]

    sns.stripplot(
        df,
        ax=ax,
        y="name",
        x="power",
        hue="cluster",
        hue_order=cluster_seq,
        palette=cluster_col,
        alpha=0.3,
        legend=None,
    )
    plt.grid(axis="y")

    # plot custom labels
    plt.xlabel("Power [W]")
    plt.ylabel("Threads")
    if title is not None:
        plt.title(title)
    else:
        plt.title("Thread Slice Power Distribution")

    if xlim is not None:
        plt.xlim(xlim)

    legend_list = []
    for i, (_cluster, _col) in enumerate(zip(cluster_seq, cluster_col)):
        if i == 0:
            _patch = mpl.lines.Line2D(
                [0],
                [0],
                markerfacecolor=_col,
                color="w",
                label=_cluster + "+DSU",
                marker="o",
            )
        else:
            _patch = mpl.lines.Line2D(
                [0], [0], markerfacecolor=_col, color="w", label=_cluster, marker="o"
            )
        legend_list.append(_patch)
    ax.legend(handles=legend_list, loc="lower right", fontsize="small")

    if savefig_path is not None:
        plt.savefig(savefig_path, bbox_inches="tight")

    return


def create_power_frequency_verification(
    raw_thread_slice_freq_energy_power_and_cluster_residency_info: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    *,
    title: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    savefig_path: Optional[str] = None,
) -> None:
    """Draw a view of power drawn in each slice vs OPP each slice was run at. 

    :param raw_thread_slice_freq_energy_power_and_cluster_residency_info: Dataframe to plot. Obtain from |pyfetto.perfetto_parser.complex.get_raw_thread_slice_freq_energy_power_and_cluster_residency_info|.
    :param cluster_map: Dict describing which cpus correspond to which cluster.
    :param title: Optional title of the figure. Will automatically generate if None.
    :param xlim: Optional limits for x-axis. Will be chosen by seaborn if None.
    :param ylim: Optional limits for y-axis. Will be chosen by seaborn if None.
    :param savefig_path: Optional path where to save the chart to disk. Will not be saved if None.
    """
    cluster_seq = list(cluster_map.keys())
    df = raw_thread_slice_freq_energy_power_and_cluster_residency_info.copy()
    df = df[df["power"] != 0]
    df["freq"] = (
        df["freq"] / 1e6
    )  # arbitrary setting frequency unit to GHz (originally was kHz)

    # set overarching appearance
    uxs = UxStyler()

    fig, ax = plt.subplots(figsize=(uxstyler.FIG_WIDTH_2THIRD, uxstyler.FIG_WIDTH_HALF))

    cluster_col = [uxs.col_little, uxs.col_mid, uxs.col_big]
    sns.scatterplot(
        df,
        x="freq",
        y="power",
        hue="cluster",
        hue_order=cluster_seq,
        palette=cluster_col,
        alpha=0.1,
        legend=None,
    )
    sns.lineplot(
        df,
        x="freq",
        y="power",
        hue="cluster",
        ci=68,
        hue_order=cluster_seq,
        palette=cluster_col,
        legend=None,
        alpha=0.3,
    )

    legend_list = []
    for i, (_cluster, _col) in enumerate(zip(cluster_seq, cluster_col)):
        if i == 0:
            _patch = mpl.lines.Line2D(
                [0],
                [0],
                markerfacecolor=_col,
                color="w",
                label=_cluster + "+DSU",
                marker="o",
            )
        else:
            _patch = mpl.lines.Line2D(
                [0], [0], markerfacecolor=_col, color="w", label=_cluster, marker="o"
            )
        legend_list.append(_patch)
    ax.legend(handles=legend_list, loc="upper left", fontsize="small")

    plt.xlabel("Frequency [GHz]")
    plt.ylabel("Power [W]")
    if title is not None:
        plt.title(title)
    else:
        plt.title("Frequency Power Verification")

    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)

    if savefig_path is not None:
        plt.savefig(savefig_path, bbox_inches="tight")

    return


def create_scheduling_duration_and_interval_analysis(
    thread_activity_bounded: pd.DataFrame,
    thread_time_and_cluster_residency_bounded: pd.DataFrame,
    *,
    title: Optional[str] = None,
    xlim_duration: Optional[tuple[float, float]] = None,
    xlim_interval: Optional[tuple[float, float]] = None,
    keyword_list: Optional[list[str]] = None,
    sort_y_axis: Optional[bool] = None,
    savefig_path: Optional[str] = None,
) -> None:
    """Draw a view of thread vs. the distribution of its slices and scheduling intervals. 

    :param thread_activity_bounded: Dataframe to analyze. Obtain from |pyfetto.complex.get_thread_activity_bounded|.
    :param thread_time_and_cluster_residency_bounded: Dataframe to analyze. Obtain from |pyfetto.complex.get_thread_time_and_cluster_residency_bounded|.
    :param title: Optional title of the figure. Will automatically generate if None.
    :param xlim_duration: Optional limits for x-axis of duration plot.
    :param xlim_interval: Optional limits for x-axis of interval plot.
    :param keyword_list: Optional keyword list to filter for threads to include. Threads will be sorted in alphabetical order. Will plot all threads as given if None.
    :param sort_y_axis: Optional flag to sort y-axis by alphabetical order. Will rank by total active time if None.
    :param savefig_path: Optional path where to save the chart to disk. Will not be saved if None.
    """

    thread_df = thread_activity_bounded.copy()
    thread_cluster_df = thread_time_and_cluster_residency_bounded.copy()

    # filter thread events with threads running over 1% of the time
    threads_of_interest = []
    for _, row in thread_cluster_df.iterrows():
        threads_of_interest.append((row["process_name"], row["thread_name"]))

    # select threads to plot
    if keyword_list is not None:
        new_threads_of_interest = []
        for thread in threads_of_interest:
            for keyword in keyword_list:
                if keyword in thread[0] or keyword in thread[1]:
                    new_threads_of_interest.append(thread)
                    break
        threads_of_interest = new_threads_of_interest

    filt_thread_df = thread_df[
        thread_df.set_index(["process_name", "thread_name"]).index.isin(
            threads_of_interest
        )
    ]
    filt_thread_df.reset_index(drop=True, inplace=True)

    # find interval and duration
    # TODO: freq_df is just bad naming
    freq_df_list = []
    for process_name, thread_name in threads_of_interest:
        curr_thread_df = filt_thread_df[
            (filt_thread_df["process_name"] == process_name)
            & (filt_thread_df["thread_name"] == thread_name)
        ]
        filt_thread_df = filt_thread_df[filt_thread_df["dur"] > 0]
        curr_thread_df.reset_index(inplace=True)

        total_name = f"{process_name}:{thread_name}"

        curr_interval_df = curr_thread_df[["ts"]]
        curr_interval_df = curr_interval_df.sort_values("ts")
        curr_interval_df = curr_interval_df.diff()
        curr_interval_df["name"] = total_name
        curr_interval_df["field"] = "diff"
        curr_interval_df["value"] = curr_interval_df["ts"] / 1e6
        curr_interval_df = curr_interval_df[["name", "field", "value"]]

        curr_duration_df = curr_thread_df[["dur"]]
        curr_duration_df = curr_duration_df[curr_duration_df["dur"] > 0.0]
        curr_duration_df["name"] = total_name
        curr_duration_df["field"] = "dur"
        curr_duration_df["value"] = curr_duration_df["dur"] / 1e6
        curr_duration_df = curr_duration_df[["name", "field", "value"]]

        curr_df = pd.concat([curr_interval_df, curr_duration_df])
        curr_df = curr_df[curr_df["value"] > 0.0]

        freq_df_list.append(curr_df)

    freq_df = pd.concat(freq_df_list)
    freq_df.reset_index(inplace=True, drop=True)

    df = freq_df

    threads = list(set(df["name"]))
    if keyword_list is not None or sort_y_axis is True:
        threads.sort(key=lambda name: name)
    else:
        threads.sort(
            key=lambda name: sum(
                df[(df["name"] == name) & (df["field"] == "dur")]["value"]
            ),
            reverse=True,
        )
    thread_index = dict(zip(threads, range(len(threads))))

    df["dur_rank"] = df["name"].map(thread_index)
    df.sort_values(by=["dur_rank"], inplace=True)

    uxs = UxStyler()
    thread_scaling_factor = 1
    thread_axis_width = len(threads) * thread_scaling_factor * 0.3
    fig, ax = plt.subplots(
        nrows=1,
        ncols=2,
        sharey=True,
        figsize=(uxstyler.FIG_WIDTH_2THIRD, thread_axis_width),
    )

    duration_ax = ax[0]
    interval_ax = ax[1]

    sns.boxplot(
        ax=duration_ax,
        data=df[df["field"] == "dur"],
        x="value",
        y="name",
        color="#FFC700",
        fliersize=0,
    )
    if xlim_duration is not None:
        duration_ax.set_xlim(xlim_duration)
    duration_ax.set_xlabel("Slice Duration [ms]")
    duration_ax.set_ylabel("Thread")
    duration_ax.grid(axis="y")

    sns.boxplot(
        ax=interval_ax,
        data=df[df["field"] == "diff"],
        x="value",
        y="name",
        color="#95d600",
        fliersize=0,
    )
    if xlim_interval is not None:
        interval_ax.set_xlim(xlim_interval)
    interval_ax.set_xlabel("Slice Interval [ms]")
    interval_ax.set_ylabel("Thread")
    interval_ax.grid(axis="y")

    if title is not None:
        fig.axes[0].set_title(title)
    else:
        fig.axes[0].set_title("Scheduling Duration and Interval Analysis")

    plt.subplots_adjust(wspace=0.1)

    if savefig_path is not None:
        plt.savefig(savefig_path, bbox_inches="tight")

    return


def create_scheduling_duration_vs_frequency_analysis(
    raw_thread_slice_freq_energy_power_and_cluster_residency_info: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    *,
    title: Optional[str] = None,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
    savefig_path: Optional[str] = None,
) -> None:
    """Draw a view of threads vs. power distribution, augmented with cluster information. 

    :param raw_thread_slice_freq_energy_power_and_cluster_residency_info: Dataframe to plot. Obtain from |pyfetto.perfetto_parser.complex.get_raw_thread_slice_freq_energy_power_and_cluster_residency_info|.
    :param cluster_map: Dict describing which cpus correspond to which cluster.
    :param title: Optional title of the figure. Will automatically generate if None.
    :param xlim: Optional limits for x-axis. Will be chosen by seaborn if None.
    :param ylim: Optional limits for y-axis. Will be chosen by seaborn if None.
    :param savefig_path: Optional path where to save the chart to disk. Will not be saved if None.
    """
    cluster_seq = list(cluster_map.keys())
    df = raw_thread_slice_freq_energy_power_and_cluster_residency_info.copy()
    df["dur"] = df["dur"] / 1e6  # set unit of duration to ms
    df["freq"] = df["freq"] / 1e6  # set unit of frequency to GHz

    uxs = UxStyler()

    fig, ax = plt.subplots(figsize=(uxstyler.FIG_WIDTH_2THIRD, uxstyler.FIG_WIDTH_HALF))

    CLUSTER_COL = [uxs.col_little, uxs.col_mid, uxs.col_big]

    sns.scatterplot(
        df,
        x="freq",
        y="dur",
        hue="cluster",
        alpha=0.3,
        hue_order=cluster_seq,
        palette=CLUSTER_COL,
        legend=None,
    )
    sns.lineplot(
        df,
        x="freq",
        y="dur",
        hue="cluster",
        alpha=0.3,
        hue_order=cluster_seq,
        palette=CLUSTER_COL,
        ci=68,
        legend=None,
    )

    legend_list = []
    for _cluster, _col in zip(cluster_seq, CLUSTER_COL):
        _patch = mpl.lines.Line2D(
            [0], [0], markerfacecolor=_col, color="w", label=_cluster, marker="o"
        )
        legend_list.append(_patch)
    ax.legend(handles=legend_list, loc="upper left", fontsize="small")

    plt.xlabel("Frequency [GHz]")
    plt.ylabel("Slice Duration [ms]")

    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)

    if title is not None:
        plt.title(title)
    else:
        plt.title("Scheduling Duraction vs Frequency")

    if savefig_path is not None:
        plt.savefig(savefig_path, bbox_inches="tight")

    return


