# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb


def get_applaunch_time_ms(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> int:
    logcat_entries = run_query(
        trace_filename, qb.android_logs, trace_processor=trace_processor
    )
    fully_drawn_msg = logcat_entries[logcat_entries.msg.str.contains("Fully drawn")]
    str_timestamp = fully_drawn_msg.msg.iloc[0].split()[-1]
    integer_timestamp_ms = int(str_timestamp.replace("+", "").replace("ms", ""))

    return integer_timestamp_ms
