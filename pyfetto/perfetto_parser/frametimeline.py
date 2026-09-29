# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import pandas as pd
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb


def _update_process_name(df: pd.DataFrame) -> None:
    # Replace missing process names with pid number
    null_mask = df["process_name"].isna()
    if null_mask.any():
        pid_str = df.loc[null_mask, "pid"].apply(
            lambda x: str(int(x)) if pd.notna(x) else "unknown"
        )
        df.loc[null_mask, "process_name"] = "PID_" + pid_str


def get_jank_frames_per_process_bounded(
    trace_filename: str,
    df_actual_frametimeline: pd.DataFrame | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Get the count of frames per jank_type and per process.

    :trace_filename: The path to a perfetto trace with android.surfaceflinger.frametimeline enabled.
    :df_actual_frametimeline: The pandas DataFrame returned by actual_frame_timeline query.
                              Will be calculated automatically if not provided.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe that gives the number of frames for each jank type, for no janks,
    the total number of frames and the janks percentage for each process.
    """

    def _get_janks(df_frames: pd.DataFrame) -> pd.DataFrame:
        # Remove duplicated slices
        df_frames = df_frames.drop_duplicates("slice_name", keep="last")
        # Get number of frames for each jank type
        all_jank_types = list(set(df_frames["jank_type"]))
        df_result = pd.DataFrame(index=all_jank_types, columns=["Count"])
        for jank_type in all_jank_types:
            df_result.loc[jank_type, "Count"] = len(
                df_frames[df_frames["jank_type"] == jank_type].index
            )
        # Get total number of frames
        df_result.loc["Total Frames"] = df_result.sum(axis=0)
        return df_result

    if df_actual_frametimeline is None:
        df_actual_frametimeline = run_query(
            trace_filename, qb.actual_frame_timeline, trace_processor=trace_processor
        )
    else:
        df_actual_frametimeline = df_actual_frametimeline.copy()
    if df_actual_frametimeline.empty:
        logging.warning("There are no frames reported in the trace")
        return pd.DataFrame()
    df_actual_frametimeline = df_actual_frametimeline.sort_values(
        by=["ts_ns"]
    ).reset_index(drop=True)
    _update_process_name(df_actual_frametimeline)

    # Check for valid results
    if "jank_type" not in df_actual_frametimeline.columns:
        logging.warning("There are no frames reported in the trace")
        return pd.DataFrame()
    df_actual_frametimeline = df_actual_frametimeline.drop(
        df_actual_frametimeline[df_actual_frametimeline["dur_ns"] < 0].index
    )
    if df_actual_frametimeline.empty:
        return pd.DataFrame()

    # Filter trace based on ts_start_ns and ts_end_ns.
    if ts_start_ns is not None:
        df_actual_frametimeline = df_actual_frametimeline[
            df_actual_frametimeline.ts_ns >= ts_start_ns
        ].reset_index(drop=True)
    if ts_end_ns is not None:
        df_actual_frametimeline = df_actual_frametimeline[
            df_actual_frametimeline.ts_ns <= ts_end_ns
        ].reset_index(drop=True)

    # Mark frames that are not jank
    df_actual_frametimeline["jank_type"] = df_actual_frametimeline["jank_type"].fillna(
        value="No Jank"
    )

    # Get results per process
    df_janks = pd.DataFrame()
    all_processes = list(set(df_actual_frametimeline["process_name"])) + [
        "All Processes"
    ]
    for process in all_processes:
        if process == "All Processes":
            tmp_df = _get_janks(df_actual_frametimeline)
        else:
            tmp_df = _get_janks(
                df_actual_frametimeline[
                    df_actual_frametimeline["process_name"] == process
                ]
            )
        tmp_df.columns = [process]
        if df_janks.empty:
            df_janks = tmp_df.T
        else:
            df_janks = pd.concat([df_janks, tmp_df.T])
    df_janks = df_janks.fillna(0)

    # Calculate janks percentage
    if "No Jank" not in df_janks.columns:
        janks_perc = [100] * len(all_processes)
    else:
        janks_perc = []
        for process in all_processes:
            no_jank_frames = df_janks.loc[process, "No Jank"]
            total_frames = df_janks.loc[process, "Total Frames"]
            if no_jank_frames == 0:
                janks_perc.append(100)
            else:
                janks_perc.append((total_frames - no_jank_frames) / total_frames * 100)
    df_janks["janks%"] = janks_perc
    return df_janks.reset_index(drop=False, names="process_name")


def get_per_frame_fps_bounded(
    trace_filename: str,
    df_actual_frametimeline: pd.DataFrame | None = None,
    sf_process_name: str = "/system/bin/surfaceflinger",
    vsync_allowance: int = 33333333,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> tuple[pd.DataFrame, float]:
    """Use this function to calculate the average frames per second (fps) value from the FrameTimeline data.

    :trace_filename: The path to a perfetto trace with android.surfaceflinger.frametimeline enabled.
    :df_actual_frametimeline: The pandas DataFrame returned by actual_frame_timeline query.
                              Will be calculated automatically if not provided.
    :sf_process_name: The SurfaceFlinger process name
    :vsync_allowance: FPS is calculated from chunks of frames that are scheduled within vsync_allowance ms the one from the other.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe with the following info for each SurfaceFlinger frame:
      ts_ns: the timestamp the frame started on SurfaceFlinger
      display_frame_token: the frame token
      display_ts_ns: the timestamp the frame was displayed
      drop: filter for keeping the frame in the average fps calculation
      per_frame_fps: FPS between current and next frame
    The function also returns the average fps value (filtered with vsync_allowance).
    """
    if df_actual_frametimeline is None:
        df_actual_frametimeline = run_query(
            trace_filename, qb.actual_frame_timeline, trace_processor=trace_processor
        )
    else:
        df_actual_frametimeline = df_actual_frametimeline.copy()
    if df_actual_frametimeline.empty:
        logging.warning("There are no frames reported in the trace")
        return (pd.DataFrame(), 0)
    df_actual_frametimeline = df_actual_frametimeline.sort_values(
        by=["ts_ns"]
    ).reset_index(drop=True)
    _update_process_name(df_actual_frametimeline)

    # Get SurfaceFlinger frames only
    df_sf = df_actual_frametimeline[
        df_actual_frametimeline["process_name"] == sf_process_name
    ]
    if df_sf.empty:
        logging.warning(
            f"There are no frames reported from SurfaceFlinger process {sf_process_name}."
        )
        return (pd.DataFrame(), 0)

    # Remove invalid entries and calculate display timestamps
    df_sf = df_sf[df_sf["dur_ns"] >= 0]
    df_sf["display_ts_ns"] = df_sf["ts_ns"] + df_sf["dur_ns"]

    # Filter trace based on ts_start_ns and ts_end_ns.
    if ts_start_ns is not None:
        df_sf = df_sf[df_sf.display_ts_ns >= ts_start_ns].reset_index(drop=True)
    if ts_end_ns is not None:
        df_sf = df_sf[df_sf.display_ts_ns <= ts_end_ns].reset_index(drop=True)
    if df_sf.empty:
        logging.warning("There are no frames reported for the filtered trace.")
        return (pd.DataFrame(), 0)

    # Create a column with the next frame's start ts_ns.
    start_ts_ns = list(df_sf["ts_ns"])
    del start_ts_ns[0]
    start_ts_ns.append(0)
    df_sf["next_ts_ns"] = start_ts_ns

    # Is the next frame scheduled in the next vsync_allowance? If not we shouldn't account it for calculating fps
    if vsync_allowance is None:
        df_sf["drop"] = False
    else:
        filter_fps = df_sf.display_ts_ns < (df_sf.next_ts_ns - vsync_allowance)
        df_sf["drop"] = filter_fps

    # Calculate diff display times and remove last row that will be invalid
    diff_displays_ns = list(df_sf["display_ts_ns"].diff().dropna())
    df_sf = df_sf.drop(df_sf.tail(1).index).reset_index(drop=True)
    df_sf["diff_display_ns"] = diff_displays_ns

    # Remove invalid entries
    df_sf = df_sf[df_sf["diff_display_ns"] > 0]

    # Calculate FPS for the filtered frames
    filtered_frames = df_sf[df_sf["drop"] == False]
    fps = 0
    if not filtered_frames.empty:
        total_dur_ns = filtered_frames["diff_display_ns"].sum()
        frame_count = filtered_frames.index.size
        if frame_count:
            fps = 1e9 * frame_count / total_dur_ns
    else:
        logging.warning(
            "No frames scheduled within vsync_allowance window, try using a bigger vsync_allowance."
        )

    df_sf["per_frame_fps"] = 1e9 / df_sf["diff_display_ns"]
    return (
        df_sf[
            ["ts_ns", "display_frame_token", "display_ts_ns", "drop", "per_frame_fps"]
        ],
        fps,
    )


def get_sf_frame_duration_bounded(
    trace_filename: str,
    sf_process_name: str = "/system/bin/surfaceflinger",
    sf_thread_name: str = "surfaceflinger",
    start_slice_str: str = "commit ",
    end_slice_str: str = "composite ",
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Get the actual duration from the SurfaceFlinger frames reported by the its thread

    :trace_filename: The path to a perfetto trace with SurfaceFlinger process running and
                     atrace_categories: "gfx" enabled.
    :sf_process_name: The SurfaceFlinger process name
    :sf_thread_name: The SurfaceFlinger thread name (or just part of the name)
    :start_slice_str: The thread slice name that marks the beginning of the frames on SurfaceFlinger.
    :end_slice_str: The thread slice name that marks the end of the frames on SurfaceFlinger.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe with the following info for each SurfaceFlinger frame:
      sf_token: frame token
      sf_ts_ns: the timestamp the frame started on SurfaceFlinger
      sf_dur_ns: the time it took SurfaceFlinger to prepare the frame
      sf_end_ts_ns: the timestamp the frame was ready to be displayed
    """
    # Get SurfaceFlinger start and end thread slices for all frames
    df_thread_slices = run_query(
        trace_filename,
        qb.slices_by_thread_name_str(thread_name_str=sf_thread_name),
        trace_processor=trace_processor,
    )
    if df_thread_slices.empty:
        logging.warning(f"There are no slices from thread {sf_thread_name}.")
        return pd.DataFrame()
    _update_process_name(df_thread_slices)

    df_start_slice = (
        df_thread_slices.loc[
            (df_thread_slices["slice_name"].str.startswith(start_slice_str))
            & (df_thread_slices["process_name"] == sf_process_name)
        ]
        .copy()
        .reset_index(drop=True)
    )
    if df_start_slice.empty:
        logging.warning(
            f"There are no thread slices with the name {start_slice_str} from thread {sf_thread_name} of process {sf_process_name}."
        )
        return pd.DataFrame()

    df_end_slice = (
        df_thread_slices.loc[
            (df_thread_slices["slice_name"].str.startswith(end_slice_str))
            & (df_thread_slices["process_name"] == sf_process_name)
        ]
        .copy()
        .reset_index(drop=True)
    )
    if df_end_slice.empty:
        logging.warning(
            f"There are no thread slices with the name {end_slice_str} from process {sf_process_name}."
        )
        return pd.DataFrame()
    df_end_slice["end_ts_ns"] = df_end_slice["ts_ns"] + df_end_slice["dur_ns"]

    # Get SurfaceFlinger token for each slice
    sf_tokens_start = [
        x.split(start_slice_str)[1].split(" ")[0]
        for x in list(df_start_slice.slice_name)
    ]
    df_start_slice["sf_token"] = sf_tokens_start
    df_start_slice = df_start_slice.set_index("sf_token", drop=True)
    df_start_slice = df_start_slice[["ts_ns"]]

    sf_tokens_end = [
        x.split(end_slice_str)[1].split(" ")[0] for x in list(df_end_slice.slice_name)
    ]
    df_end_slice["sf_token"] = sf_tokens_end
    df_end_slice = df_end_slice.set_index("sf_token", drop=True)
    df_end_slice = df_end_slice[["end_ts_ns"]]

    # If duplicated tokens, keep only the last reported slice
    df_end_slice = df_end_slice[~(df_end_slice.index.duplicated(keep="last"))]
    df_start_slice = df_start_slice[~(df_start_slice.index.duplicated(keep="last"))]

    # Calculate the duration of each SurfaceFlinger frame
    df_sf_duration = pd.concat([df_start_slice, df_end_slice], axis=1).dropna()
    df_sf_duration["dur_ns"] = df_sf_duration["end_ts_ns"] - df_sf_duration["ts_ns"]
    if ts_start_ns is not None:
        df_sf_duration = df_sf_duration[df_sf_duration.ts_ns >= ts_start_ns]
    if ts_end_ns is not None:
        df_sf_duration = df_sf_duration[df_sf_duration.end_ts_ns <= ts_end_ns]

    df_sf_duration.index = df_sf_duration.index.astype(int)
    df_sf_duration = df_sf_duration[["ts_ns", "dur_ns", "end_ts_ns"]]
    df_sf_duration.columns = ["sf_ts_ns", "sf_dur_ns", "sf_end_ts_ns"]

    return df_sf_duration


def get_app_frame_duration_bounded(
    trace_filename: str,
    app_process_name: str,
    df_actual_frametimeline: pd.DataFrame | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Get the frame duration from an application reported by FrameTimeline

    :trace_filename: The path to a perfetto trace with android.surfaceflinger.frametimeline enabled.
    :app_process_name: The application process name
    :df_actual_frametimeline: The pandas DataFrame returned by actual_frame_timeline query.
                              Will be calculated automatically if not provided.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe with the following info for each application frame:
      sf_token: frame token
      app_ts_ns: the timestamp the frame started on the application
      app_dur_ns: the time it took the application to prepare the frame
      app_end_ts_ns: the timestamp the frame was ready to be passed from the application to SurfaceFlinger
    """
    if df_actual_frametimeline is None:
        df = run_query(
            trace_filename, qb.actual_frame_timeline, trace_processor=trace_processor
        )
    else:
        df = df_actual_frametimeline.copy()
    if df.empty:
        logging.warning("There are no frames reported in the trace")
        return pd.DataFrame()
    df = df.sort_values(by=["ts_ns"]).reset_index(drop=True)
    _update_process_name(df)

    # Get frames from the application
    df_app_duration = df[df["process_name"] == app_process_name]
    if df_app_duration.empty:
        logging.warning(
            f"There are no frames reported for the process {app_process_name}"
        )
        return pd.DataFrame()

    df_app_duration = df_app_duration.set_index("display_frame_token", drop=True)
    df_app_duration.index.name = "sf_token"

    # Calculate and keep only the necessary info
    df_app_duration["end_ts_ns"] = df_app_duration["ts_ns"] + df_app_duration["dur_ns"]
    if ts_start_ns is not None:
        df_app_duration = df_app_duration[df_app_duration.ts_ns >= ts_start_ns]
    if ts_end_ns is not None:
        df_app_duration = df_app_duration[df_app_duration.end_ts_ns <= ts_end_ns]

    df_app_duration = df_app_duration.drop_duplicates("slice_name", keep="last")
    # Don't include dropped or invalid frames
    df_app_duration = df_app_duration[df_app_duration.jank_type != "Dropped Frame"]
    df_app_duration = df_app_duration[df_app_duration.dur_ns > 0]

    df_app_duration = df_app_duration[["ts_ns", "dur_ns", "end_ts_ns"]]
    df_app_duration.columns = ["app_ts_ns", "app_dur_ns", "app_end_ts_ns"]

    return df_app_duration


def get_frame_duration_percentiles(
    df_frame_duration: pd.DataFrame,
    percentiles: list | None = None,
) -> pd.DataFrame:
    """Compute percentile stats from a frame duration DataFrame
    :df_frame_duration: The pandas DataFrame with all the actual frametimeline information
    :percentiles: A list of percentiles that users can pass in. Must be between 0 and 100 e.g. [20,50,80]
    """
    if df_frame_duration.empty:
        logging.warning("There are no frame durations reported in the trace")
        return pd.DataFrame()

    if percentiles is None:
        percentiles = [50, 90, 95]

    if any(p < 0 or p > 100 for p in percentiles):
        raise ValueError("Percentile values must be between 0 and 100")

    # Divide by 100 since quantile accepts values between 0 and 1
    percentiles = [p / 100 for p in percentiles]

    # Filter only the columns with "dur" in the name
    dur_columns = df_frame_duration.columns[
        df_frame_duration.columns.str.contains("dur")
    ]
    if dur_columns.empty:
        logging.warning("No duration columns found in the DataFrame")
        return pd.DataFrame()

    return df_frame_duration[dur_columns].quantile(percentiles)


def get_total_frame_duration_bounded(
    trace_filename: str,
    app_process_name: str,
    df_actual_frametimeline: pd.DataFrame | None = None,
    sf_process_name: str = "/system/bin/surfaceflinger",
    sf_thread_name: str = "surfaceflinger",
    start_slice_str: str = "commit ",
    end_slice_str: str = "composite ",
    df_app_duration: pd.DataFrame | None = None,
    df_sf_duration: pd.DataFrame | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Get the total frame duration

    :trace_filename: The path to a perfetto trace with android.surfaceflinger.frametimeline enabled.
    :app_process_name: The application process name
    :df_actual_frametimeline: The pandas DataFrame returned by actual_frame_timeline query.
                              Will be calculated automatically if not provided.
    :sf_process_name: The SurfaceFlinger process name
    :sf_thread_name: The SurfaceFlinger thread name
    :start_slice_str: The thread slice name that marks the beginning of the frames on SurfaceFlinger.
    :end_slice_str: The thread slice name that marks the end of the frames on SurfaceFlinger.
    :df_app_duration: The pandas DataFrame returned by get_app_frame_duration. Will be calculated automatically if not provided.
    :df_sf_duration: The pandas DataFrame returned by get_sf_frame_duration. Will be calculated automatically if not provided.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe with the following info for each application frame:
      sf_token: frame token
      app_ts_ns: the timestamp the frame started on the application
      app_dur_ns: the time it took the application to prepare the frame
      app_end_ts_ns: the timestamp the frame was ready to be passed from the application to SurfaceFlinger
      sf_ts_ns: the timestamp the frame started on SurfaceFlinger
      sf_dur_ns: the time it took SurfaceFlinger to prepare the frame
      sf_end_ts_ns: the timestamp the frame was ready to be displayed
      total_dur_ns: the total duration of the frame
    """
    if df_app_duration is None:
        df_app_duration = get_app_frame_duration_bounded(
            trace_filename,
            app_process_name,
            df_actual_frametimeline,
            ts_start_ns,
            ts_end_ns,
            trace_processor=trace_processor,
        )
    if df_app_duration.empty:
        return pd.DataFrame()

    if df_sf_duration is None:
        df_sf_duration = get_sf_frame_duration_bounded(
            trace_filename,
            sf_process_name,
            sf_thread_name,
            start_slice_str,
            end_slice_str,
            ts_start_ns,
            ts_end_ns,
            trace_processor=trace_processor,
        )
    if df_sf_duration.empty:
        return pd.DataFrame()

    # If more than one slices contributed for a single frame, keep the first one
    df_app_duration = df_app_duration[~df_app_duration.index.duplicated(keep="first")]
    # Get total duration for preparing each frame
    # We only keep the frames that appear both in the application and in SurfaceFlinger
    df_frame_duration = pd.concat([df_app_duration, df_sf_duration], axis=1).dropna()
    if df_frame_duration.empty:
        return pd.DataFrame()
    df_frame_duration["total_dur_ns"] = (
        df_frame_duration["sf_end_ts_ns"] - df_frame_duration["app_ts_ns"]
    )

    return df_frame_duration


def get_per_frame_metrics_bounded(
    trace_filename: str,
    df_actual_frametimeline: pd.DataFrame | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Get per frame metrics

    :trace_filename: The path to a perfetto trace with android.surfaceflinger.frametimeline and
                     atrace_categories: "view" enabled.
    :df_actual_frametimeline: The pandas DataFrame returned by actual_frame_timeline query.
                              Will be calculated automatically if not provided.
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    This function returns a pandas dataframe with the following info for each frame:
      frame_id: Frame id
      display_frame_token: SurfaceFlinger related frame id
      ts_ns: Timestamp that the actual frame timeline slice starts
      dur_ns: Duration of the actual frame timeline slice
      cpu_dur_ns: Duration of frame spent on cpu work
      rest_dur_ns: Duration of frame spent on no-cpu work
      app_vsync_delay_ns: Difference between actual frame timeline slice and Choreographer#doFrame
      overrun_ns: Difference between expected and actual frame timeline slices
      ui_time_ns: How much time did the frame's Choreographer callbacks take
      do_frame_dur_ns: Duration of Choreographer#doFrame slice
      draw_frame_dur_ns: Duration of DrawFrame slice. Summed duration of all DrawFrame slices, if more than one.
      cpu_time_ns: CPU time across the UI Thread + RenderThread (sum of the two previous values)
      was_jank: Was frame janky
      was_slow_frame: CPU time of the frame took over 20ms
      was_big_jank: CPU time of the frame took over 50ms
      was_huge_jank: CPU time of the frame took over 200ms
      jank_type: Type of jank
      process_name: Name of the process that produced the frame
    """
    # Dataframe with useful metrics for each frame
    df_frame_metrics = run_query(
        trace_filename, qb.per_frame_metrics, trace_processor=trace_processor
    )
    # Dataframe with all related the slices id for each frame
    df_frame_slices = run_query(
        trace_filename, qb.android_frames, trace_processor=trace_processor
    )
    # Dataframe with all slices info
    df_slices = run_query(
        trace_filename, qb.all_slices, trace_processor=trace_processor
    )
    # Dataframe with actual frame timemline slices
    if df_actual_frametimeline is None:
        df_actual_frametimeline = run_query(
            trace_filename, qb.actual_frame_timeline, trace_processor=trace_processor
        )
    else:
        df_actual_frametimeline = df_actual_frametimeline.copy()
    if df_actual_frametimeline.empty:
        logging.warning("There are no frames reported in the trace")
        return pd.DataFrame()
    df_actual_frametimeline = df_actual_frametimeline.sort_values(
        by=["ts_ns"]
    ).reset_index(drop=True)
    _update_process_name(df_actual_frametimeline)

    # Get cpu_ts_end_ns: ts_ns when CPU work is done for each frame.
    df_frame_slices = df_frame_slices.drop_duplicates(subset="frame_id", keep="last")[
        ["frame_id", "draw_frame_id"]
    ]
    df_frame_slices = df_frame_slices.merge(
        df_slices[["ts_ns", "dur_ns", "slice_id"]],
        how="inner",
        left_on="draw_frame_id",
        right_on="slice_id",
    )
    df_frame_slices["cpu_ts_end_ns"] = (
        df_frame_slices["ts_ns"] + df_frame_slices["dur_ns"]
    )
    df_frame_slices = df_frame_slices[["frame_id", "cpu_ts_end_ns"]]

    # Merge all useful info together
    df_actual_frametimeline = df_actual_frametimeline[
        [
            "ts_ns",
            "dur_ns",
            "slice_name",
            "display_frame_token",
            "process_name",
            "jank_type",
        ]
    ]
    df_frame_metrics = df_frame_metrics.merge(
        df_actual_frametimeline, how="inner", left_on="frame_id", right_on="slice_name"
    )
    df_frame_metrics = df_frame_metrics.drop_duplicates(subset="frame_id", keep="last")
    df_frame_metrics = df_frame_metrics.merge(
        df_frame_slices, how="inner", on="frame_id"
    )

    # Filter based on ts_start_ns and ts_end_ns.
    if ts_start_ns is not None:
        df_frame_metrics = df_frame_metrics[df_frame_metrics.ts_ns >= ts_start_ns]
    if ts_end_ns is not None:
        df_frame_metrics = df_frame_metrics.assign(
            ts_end_ns=df_frame_metrics.ts_ns + df_frame_metrics.dur_ns
        )
        df_frame_metrics = df_frame_metrics[df_frame_metrics.ts_end_ns <= ts_end_ns]
        del df_frame_metrics["ts_end_ns"]

    df_frame_metrics["cpu_dur_ns"] = df_frame_metrics["cpu_ts_end_ns"] - (
        df_frame_metrics["ts_ns"] - df_frame_metrics["app_vsync_delay_ns"]
    )
    df_frame_metrics["rest_dur_ns"] = (
        df_frame_metrics["dur_ns"]
        + df_frame_metrics["app_vsync_delay_ns"]
        - df_frame_metrics["cpu_dur_ns"]
    )
    df_frame_metrics = df_frame_metrics[
        [
            "frame_id",
            "display_frame_token",
            "ts_ns",
            "dur_ns",
            "cpu_dur_ns",
            "rest_dur_ns",
            "app_vsync_delay_ns",
            "overrun_ns",
            "ui_time_ns",
            "do_frame_dur_ns",
            "draw_frame_dur_ns",
            "cpu_time_ns",
            "was_jank",
            "was_slow_frame",
            "was_big_jank",
            "was_huge_jank",
            "jank_type",
            "process_name",
        ]
    ]
    df_frame_metrics.loc[df_frame_metrics.rest_dur_ns < 0, "rest_dur_ns"] = 0
    jank_cols = ["was_jank", "was_slow_frame", "was_big_jank", "was_huge_jank"]
    df_frame_metrics[jank_cols] = df_frame_metrics[jank_cols].fillna("0")
    df_frame_metrics[
        ["was_jank", "was_slow_frame", "was_big_jank", "was_huge_jank"]
    ] = df_frame_metrics[
        ["was_jank", "was_slow_frame", "was_big_jank", "was_huge_jank"]
    ].astype(int)
    df_frame_metrics["jank_type"] = df_frame_metrics["jank_type"].fillna("No Jank")

    return df_frame_metrics.reset_index(drop=True)


# NB: Only add your function to this list if it can be used from the command line.
# There's no mechanism to give args from the command line to frametimeline queries yet.
AVAILABLE_FUNCTIONS = []
