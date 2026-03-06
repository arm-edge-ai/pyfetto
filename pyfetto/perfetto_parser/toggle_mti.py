# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandas as pd
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query_with_args, run_query_string


def get_cputime_within_toggle_mti_applaunch_window(
    trace_filename: str, trace_processor: TraceProcessor = None
) -> pd.DataFrame:
    logcat_entries = run_query_string(
        trace_filename, "SELECT * FROM android_logs", trace_processor=trace_processor
    )
    toggle_mti_entries = logcat_entries[logcat_entries.tag == "ToggleMTI"]
    ts_start = toggle_mti_entries.iloc[0].ts
    ts_end = toggle_mti_entries.iloc[1].ts

    return run_query_with_args(
        trace_filename,
        "thread_cpu_runtime_ms_bounded",
        trace_processor=trace_processor,
        start=ts_start,
        end=ts_end,
    )


def get_logcat_toggle_mti_duration_ns(
    trace_filename: str, trace_processor: TraceProcessor = None
) -> int:
    logcat_entries = run_query_string(
        trace_filename, "SELECT * FROM android_logs", trace_processor=trace_processor
    )
    toggle_mti_entries = logcat_entries[logcat_entries.tag == "ToggleMTI"]
    ts_start = toggle_mti_entries.iloc[0].ts
    ts_end = toggle_mti_entries.iloc[1].ts

    return ts_end - ts_start
