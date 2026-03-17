# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb


def get_renderer_lifetime_bounds(
    trace_filename, trace_processor: TraceProcessor | None = None
):
    pid_tgid_map = run_query(
        trace_filename, qb.pid_tgid_map, trace_processor=trace_processor
    )

    # Find the CrRendererMain thread
    thread_candidates = pid_tgid_map[pid_tgid_map.thread_name == "CrRendererMain"]
    assert len(thread_candidates) == 1
    renderer_pid = thread_candidates.iloc[0].pid

    # We need the UTID to find all of the scheduling slices for that thread.
    renderer_utid = run_query(
        trace_filename,
        qb.thread_utid_by_tid(tid=renderer_pid),
        trace_processor=trace_processor,
    )

    assert len(renderer_utid) == 1
    renderer_utid = renderer_utid.iloc[0].utid

    renderer_slices = run_query(
        trace_filename,
        qb.sched_by_utid(utid=renderer_utid),
        trace_processor=trace_processor,
    )

    # Okay, here's where the magic heuristics come in!

    # Bit of renaming just for legibility...
    sli = renderer_slices

    # Add a column showing the gap between one slice and the next...
    sli["time_to_next_ts"] = sli["ts"].diff().shift(-1)

    # Add a column how much of the runtime we've seen so far in each slice...
    total_dur = sli["dur"].sum()
    sli["cumdur_perc"] = sli["dur"].cumsum() / total_dur

    # Now, take the earliest slice that:
    #  a. has a gap of more than 10ms to the next slice
    #  b. ends with the thread sleeping
    #  c. has already seen 99% of the runtime of the thread
    #
    # et voila:
    the_slice = sli[
        (sli["time_to_next_ts"] > 10000000)
        & (sli["end_state"] == "S")
        & (sli["cumdur_perc"] >= 0.99)
    ].iloc[0]

    # Let's go from the first time we see the renderer, to the end of the slice we found above.
    ts_start = renderer_slices.iloc[0].ts
    ts_end = the_slice.ts_end

    return ts_start, ts_end


def get_cputime_within_renderer_lifetime(
    trace_filename, trace_processor: TraceProcessor | None = None
):
    ts_start, ts_end = get_renderer_lifetime_bounds(
        trace_filename, trace_processor=trace_processor
    )
    return run_query(
        trace_filename,
        qb.thread_cpu_runtime_ms_bounded(start=ts_start, end=ts_end),
        trace_processor=trace_processor,
    )
