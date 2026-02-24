# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

queries = {
    # queries people may wish to use directly
    "start_ts": ("SELECT start_ts FROM trace_bounds"),
    "end_ts": ("SELECT end_ts FROM trace_bounds"),
    "pid_tgid_map": (
        "SELECT thread.tid AS pid, process.pid AS tgid, process.name AS process_name, thread.name AS thread_name "
        "FROM thread INNER JOIN process USING(upid) ORDER BY thread.tid;"
    ),
    "thread_cpu_runtime_ms": (
        "SELECT process.name AS process_name, thread.name AS thread_name, thread.tid AS pid, process.pid AS tgid, tdur/1e6 AS runtime_ms FROM "
        "(SELECT sum(dur) AS tdur, utid FROM sched GROUP BY utid) "
        "INNER JOIN thread USING(utid) INNER JOIN process USING(upid) ORDER BY tdur DESC;"
    ),
    "thread_cpu_runtime_ms_bounded": (
        "SELECT process.name AS process_name, thread.name AS thread_name, thread.tid AS pid, process.pid AS tgid, tdur/1e6 AS runtime_ms FROM "
        "(SELECT sum(dur) AS tdur, utid FROM sched WHERE ts >= {start} AND ts <= {end} GROUP BY utid) "
        "INNER JOIN thread USING(utid) INNER JOIN process USING(upid) ORDER BY tdur DESC;"
    ),
    "thread_info_by_name": (
        "SELECT thread.tid AS pid, process.pid AS tgid, process.name AS process_name, thread.name AS thread_name "
        "FROM thread INNER JOIN process USING(upid) WHERE thread.name = '{name}' ORDER BY thread.tid;"
    ),
    "logs_with_tag_and_msg": (
        "SELECT * FROM android_logs WHERE tag = '{tag}' AND msg = '{msg}'"
    ),
    "logs_with_tag": ("SELECT * FROM android_logs WHERE tag = '{tag}';"),
    "logs_with_msg": ("SELECT * FROM android_logs WHERE msg = '{msg}';"),
    "actual_frame_timeline": (
        "SELECT ts, dur, actual_frame_timeline_slice.name AS slice_name, display_frame_token, jank_type, on_time_finish, present_type, process.name AS process_name, process.pid AS pid "
        "FROM actual_frame_timeline_slice LEFT JOIN process USING(upid)"
    ),
    "battery_capacity": (
        "SELECT ts, t.name, value FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id WHERE t.name = 'batt.capacity_pct'"
    ),
    "battery_current": (
        "SELECT ts, t.name, value FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id WHERE t.name = 'batt.current_ua'"
    ),
    "sched_switch_error": (
        "SELECT * FROM stats WHERE name = 'mismatched_sched_switch_tids' AND value != 0"
    ),
    "slices_by_thread_name_str": (
        "SELECT id AS slice_id, name AS slice_name, ts, dur, ttid, utid, upid, pid, thread_name, process_name FROM slice "
        "INNER JOIN "
        "(SELECT thread_track.id AS ttid, thread.utid AS utid, thread.upid AS upid, "
        "thread.name AS thread_name, process.pid AS pid, process.name AS process_name "
        "FROM thread_track "
        "INNER JOIN thread using(utid) "
        "INNER JOIN process using(upid) "
        "WHERE thread.name GLOB '*{thread_name_str}*') "
        "ON slice.track_id = ttid ORDER BY ts"
    ),
    "offline_cpus": (
        "SELECT cpu FROM cpu WHERE cpu NOT IN (SELECT DISTINCT cpu FROM sched_slice)"
    ),
    "offline_cpus_bounded": (
        "SELECT cpu FROM cpu WHERE cpu NOT IN ("
        "SELECT DISTINCT cpu FROM sched_slice WHERE ts + dur > {ts_start} AND ts < {ts_end})"
    ),
}
