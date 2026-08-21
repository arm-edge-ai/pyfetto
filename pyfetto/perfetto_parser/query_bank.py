# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

# Simple queries (no parameters)

start_ts = "SELECT start_ts FROM trace_bounds"
end_ts = "SELECT end_ts FROM trace_bounds"
trace_bounds = "SELECT start_ts, end_ts FROM trace_bounds"

tid_pid_map = (
    "SELECT thread.tid AS tid, process.pid AS pid, process.name AS process_name, thread.name AS thread_name "
    "FROM thread INNER JOIN process USING(upid) ORDER BY thread.tid;"
)

thread_cpu_runtime_ms = (
    "SELECT process.name AS process_name, thread.name AS thread_name, thread.tid AS tid, process.pid AS pid, tdur/1e6 AS runtime_ms FROM "
    "(SELECT sum(dur) AS tdur, utid FROM sched GROUP BY utid) "
    "INNER JOIN thread USING(utid) INNER JOIN process USING(upid) ORDER BY tdur DESC;"
)

actual_frame_timeline = (
    "SELECT ts, dur, actual_frame_timeline_slice.name AS slice_name, display_frame_token, jank_type, on_time_finish, present_type, process.name AS process_name, process.pid AS pid "
    "FROM actual_frame_timeline_slice LEFT JOIN process USING(upid)"
)

battery_capacity = "SELECT ts, t.name, value FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id WHERE t.name = 'batt.capacity_pct'"

battery_current = "SELECT ts, t.name, value FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id WHERE t.name = 'batt.current_ua'"

sched_switch_error = (
    "SELECT * FROM stats WHERE name = 'mismatched_sched_switch_tids' AND value != 0"
)

offline_cpus = (
    "SELECT cpu FROM cpu WHERE cpu NOT IN (SELECT DISTINCT cpu FROM sched_slice)"
)

sched_switch_ftrace = (
    "SELECT f.ts, f.cpu, t.tid as prev_pid, a.int_value as next_pid "
    "FROM ftrace_event as f "
    "LEFT JOIN args a ON a.arg_set_id=f.arg_set_id "
    "LEFT JOIN thread t on t.utid=f.utid "
    "where f.name='sched_switch' AND a.flat_key='next_pid'"
)

cpuidle_counter_with_name = (
    "SELECT ts, t.name, cpu, value FROM counter AS c "
    "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
    "WHERE t.name = 'cpuidle'"
)

sched_thread_activity = (
    "SELECT process.name AS process_name, thread.name AS thread_name, "
    "ts, ts_end, cpu, thread.tid AS tid, process.pid AS pid, thread.utid AS utid "
    "FROM sched "
    "LEFT JOIN thread USING(utid) "
    "LEFT JOIN process USING(upid) ORDER BY ts ASC"
)

cpufreq_counter = (
    "SELECT ts, cpu, value FROM counter AS c "
    "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
    "WHERE t.name = 'cpufreq'"
)

cpuidle_and_cpufreq_counter = (
    "SELECT ts, CASE WHEN t.name = 'cpufreq' THEN 'cpufreq_khz' ELSE t.name END AS name, cpu, value FROM counter AS c "
    "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
    "WHERE t.name = 'cpuidle' OR t.name = 'cpufreq'"
)

suspend_resume_slices = (
    "SELECT * FROM slice WHERE category='Suspend/Resume Latency' "
    "AND (name LIKE '%syscore_resume%' OR name LIKE '%timekeeping_freeze%')"
)

ftrace_cpus = "SELECT cpu FROM ftrace_event"

counter_track_names = (
    "SELECT t.name FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id"
)

pmu_samples = (
    "SELECT ts, cpu, t.name as counter_name, value as counter_value "
    "FROM counter c "
    "JOIN perf_counter_track t ON c.track_id = t.id "
    "WHERE counter_name != 'sched/sched_switch'"
)

thread_durations = (
    "SELECT SUM(dur) AS duration, t.utid AS utid, "
    "t.name AS thread_name, p.name AS process_name "
    "FROM sched AS s JOIN thread AS t ON s.utid = t.utid "
    "JOIN process AS p ON t.upid = p.upid "
    "WHERE p.name IS NOT NULL "
    "GROUP BY t.utid, t.name, p.name"
)

thread_sched_out_samples = (
    "SELECT ts_end AS ts, cpu, t.utid AS utid, t.name AS thread_name "
    "FROM sched AS s JOIN thread AS t ON s.utid = t.utid"
)

cpuidle_counter = (
    "SELECT ts, cpu, value FROM counter AS c "
    "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
    "WHERE t.name = 'cpuidle'"
)

inst_retired_pmu = (
    "SELECT ts, cpu, value FROM counters AS c "
    "JOIN perf_counter_track AS t ON c.track_id = t.id "
    "WHERE c.name = 'armv8_pmuv3-inst_retired'"
)

power_rails_cpu_energy = (
    "SELECT track_id, ts, value, counter_track.name as name "
    "FROM counter INNER JOIN counter_track "
    "WHERE (track_id == counter_track.id "
    "AND counter_track.name LIKE '%power.rails.cpu%')"
)

android_logs = "SELECT * FROM android_logs"

machine_build_fingerprint = "SELECT android_build_fingerprint FROM machine"

kernel_thread_pids = (
    "SELECT p.pid FROM process p "
    "INNER JOIN process parent ON p.parent_upid = parent.upid "
    "WHERE parent.pid = 2"
)

cpu_cluster_info = "SELECT cluster_id, cpu, processor FROM cpu"

cpu_available_freq_by_cluster = (
    "SELECT cluster_id, freq AS freq_khz FROM cpu as C "
    "LEFT JOIN cpu_available_frequencies as F "
    "ON C.cpu = F.cpu"
)

per_frame_metrics = (
    "INCLUDE PERFETTO MODULE android.frames.per_frame_metrics;\n"
    "SELECT c.frame_id, f.overrun, c.app_vsync_delay, f.ui_time, c.do_frame_dur, c.draw_frame_dur,\n"
    "c.cpu_time, f.was_jank, f.was_slow_frame, f.was_big_jank, f.was_huge_jank \n"
    "FROM android_cpu_time_per_frame as c INNER JOIN android_frame_stats f on c.frame_id=f.frame_id"
)

android_frames = (
    "INCLUDE PERFETTO MODULE android.frames.timeline;\nSELECT * FROM android_frames"
)

all_slices = "SELECT * from slice"

wattson_estimates = (
    "INCLUDE PERFETTO MODULE wattson.estimates; SELECT * FROM _system_state_mw"
)

# Parameterized queries (require arguments)


def thread_cpu_runtime_ms_bounded(start: int, end: int) -> str:
    return (
        f"SELECT process.name AS process_name, thread.name AS thread_name, thread.tid AS tid, process.pid AS pid, tdur/1e6 AS runtime_ms FROM "
        f"(SELECT sum(dur) AS tdur, utid FROM sched WHERE ts >= {start} AND ts <= {end} GROUP BY utid) "
        f"INNER JOIN thread USING(utid) INNER JOIN process USING(upid) ORDER BY tdur DESC;"
    )


def thread_info_by_name(name: str) -> str:
    return (
        f"SELECT thread.tid AS tid, process.pid AS pid, process.name AS process_name, thread.name AS thread_name, "
        f"thread.utid AS utid, process.upid AS upid "
        f"FROM thread INNER JOIN process USING(upid) WHERE thread.name = '{name}' ORDER BY thread.tid;"
    )


def logs_with_tag_and_msg(tag: str, msg: str) -> str:
    return f"SELECT * FROM android_logs WHERE tag = '{tag}' AND msg = '{msg}'"


def logs_with_tag(tag: str) -> str:
    return f"SELECT * FROM android_logs WHERE tag = '{tag}';"


def logs_with_msg(msg: str) -> str:
    return f"SELECT * FROM android_logs WHERE msg = '{msg}';"


def slices_by_thread_name_str(thread_name_str: str) -> str:
    return (
        f"SELECT id AS slice_id, name AS slice_name, ts, dur, ttid, utid, upid, pid, thread_name, process_name FROM slice "
        f"INNER JOIN "
        f"(SELECT thread_track.id AS ttid, thread.utid AS utid, thread.upid AS upid, "
        f"thread.name AS thread_name, process.pid AS pid, process.name AS process_name "
        f"FROM thread_track "
        f"INNER JOIN thread using(utid) "
        f"INNER JOIN process using(upid) "
        f"WHERE thread.name GLOB '*{thread_name_str}*') "
        f"ON slice.track_id = ttid ORDER BY ts"
    )


def offline_cpus_bounded(ts_start: int, ts_end: int) -> str:
    return (
        f"SELECT cpu FROM cpu WHERE cpu NOT IN "
        f"(SELECT DISTINCT cpu FROM sched_slice WHERE ts + dur > {ts_start} AND ts < {ts_end})"
    )


def energy_rail_by_name(rail_name: str) -> str:
    return (
        f"SELECT ts, t.name, value FROM counter AS c "
        f"LEFT JOIN counter_track t ON c.track_id = t.id "
        f"WHERE t.name='{rail_name}'"
    )


def ftrace_event_util(name: str, key: str) -> str:
    return (
        f"SELECT ts, EXTRACT_ARG(arg_set_id, 'cpu') AS cpu, "
        f"EXTRACT_ARG(arg_set_id, '{key}') AS util "
        f"FROM ftrace_event WHERE name='{name}'"
    )


def thread_utid_by_tid(tid: int) -> str:
    return f"SELECT utid FROM thread WHERE tid = {tid};"


def sched_by_utid(utid: int) -> str:
    return f"SELECT * FROM sched WHERE utid = {utid} ORDER BY ts;"


def sched_thread_activity_bounded(ts_start: int, ts_end: int) -> str:
    """sched_thread_activity with overlap filter: keeps slices that intersect [ts_start, ts_end]."""
    return (
        f"SELECT process.name AS process_name, thread.name AS thread_name, "
        f"ts, ts_end, cpu, thread.tid AS tid, process.pid AS pid, thread.utid AS utid "
        f"FROM sched "
        f"LEFT JOIN thread USING(utid) "
        f"LEFT JOIN process USING(upid) "
        f"WHERE ts_end > {ts_start} AND ts < {ts_end} "
        f"ORDER BY ts ASC"
    )


def cpufreq_counter_bounded(ts_start: int, ts_end: int) -> str:
    """cpufreq_counter filtered to [ts_start, ts_end], plus last event per CPU before ts_start."""
    return (
        f"SELECT ts, cpu, value FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpufreq' AND ts >= {ts_start} AND ts <= {ts_end} "
        f"UNION ALL "
        f"SELECT ts, cpu, value FROM ("
        f"SELECT c.ts, t.cpu, c.value, "
        f"ROW_NUMBER() OVER (PARTITION BY t.cpu ORDER BY c.ts DESC) AS rn "
        f"FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpufreq' AND c.ts < {ts_start}"
        f") WHERE rn = 1 "
        f"ORDER BY ts ASC"
    )


def cpuidle_counter_bounded(ts_start: int, ts_end: int) -> str:
    """cpuidle_counter filtered to [ts_start, ts_end], plus last event per CPU before ts_start."""
    return (
        f"SELECT ts, cpu, value FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpuidle' AND ts >= {ts_start} AND ts <= {ts_end} "
        f"UNION ALL "
        f"SELECT ts, cpu, value FROM ("
        f"SELECT c.ts, t.cpu, c.value, "
        f"ROW_NUMBER() OVER (PARTITION BY t.cpu ORDER BY c.ts DESC) AS rn "
        f"FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpuidle' AND c.ts < {ts_start}"
        f") WHERE rn = 1 "
        f"ORDER BY ts ASC"
    )


def cpuidle_counter_with_name_bounded(ts_start: int, ts_end: int) -> str:
    """cpuidle_counter_with_name filtered to [ts_start, ts_end], plus last event per CPU before ts_start."""
    return (
        f"SELECT ts, t.name, cpu, value FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpuidle' AND ts >= {ts_start} AND ts <= {ts_end} "
        f"UNION ALL "
        f"SELECT ts, name, cpu, value FROM ("
        f"SELECT c.ts, t.name, t.cpu, c.value, "
        f"ROW_NUMBER() OVER (PARTITION BY t.cpu ORDER BY c.ts DESC) AS rn "
        f"FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE t.name = 'cpuidle' AND c.ts < {ts_start}"
        f") WHERE rn = 1 "
        f"ORDER BY ts ASC"
    )


def cpuidle_and_cpufreq_counter_bounded(ts_start: int, ts_end: int) -> str:
    """cpuidle_and_cpufreq_counter filtered to [ts_start, ts_end], plus last event per CPU per type before ts_start."""
    return (
        f"SELECT ts, CASE WHEN t.name = 'cpufreq' THEN 'cpufreq_khz' ELSE t.name END AS name, cpu, value FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE (t.name = 'cpuidle' OR t.name = 'cpufreq') "
        f"AND ts >= {ts_start} AND ts <= {ts_end} "
        f"UNION ALL "
        f"SELECT ts, name, cpu, value FROM ("
        f"SELECT c.ts, CASE WHEN t.name = 'cpufreq' THEN 'cpufreq_khz' ELSE t.name END AS name, t.cpu, c.value, "
        f"ROW_NUMBER() OVER (PARTITION BY t.cpu, t.name ORDER BY c.ts DESC) AS rn "
        f"FROM counter AS c "
        f"LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        f"WHERE (t.name = 'cpuidle' OR t.name = 'cpufreq') AND c.ts < {ts_start}"
        f") WHERE rn = 1 "
        f"ORDER BY ts ASC"
    )


def ftrace_marker_events(pattern: str) -> str:
    """Find ftrace print events whose string_value matches a SQL LIKE pattern.

    Returns (ts, string_value) rows ordered by timestamp.
    First match = earliest marker, last match = latest marker.
    """
    return (
        f"SELECT f.ts, a.string_value "
        f"FROM ftrace_event AS f "
        f"JOIN args AS a ON a.arg_set_id = f.arg_set_id "
        f"WHERE f.name LIKE '%print%' "
        f"AND a.string_value LIKE '{pattern}' "
        f"ORDER BY f.ts"
    )


def process_start_timestamps(process_pattern):
    """Find start timestamps for processes whose name matches a SQL LIKE pattern.

    Returns (name, start_ts) rows ordered by start timestamp.
    First match = earliest timestamp, last match = latest timestamp.
    """
    return (
        "SELECT name, start_ts "
        "FROM process "
        f"WHERE name LIKE '{process_pattern}'"
        "AND start_ts IS NOT NULL "
        "ORDER BY start_ts "
    )


def slice_startup_timestamps(process_pattern, startup_slice_pattern="Startup"):
    """Find start timestamps for startup slices of processes whose name matches a SQL LIKE pattern.
    :startup_slice_pattern: is used to define the slice pattern for SQL LIKE matching.

    Returns (process_name, slice_name, start_ts) rows ordered by start timestamp.
    First match = earliest timestamp, last match = latest timestamp.
    """
    return (
        "SELECT p.name AS process_name, s.name AS slice_name, ts "
        "FROM thread_track t "
        "LEFT JOIN thread th ON t.utid = th.utid "
        "LEFT JOIN process p ON th.upid = p.upid "
        "LEFT JOIN slice s ON t.id = s.track_id "
        f"WHERE p.name LIKE '{process_pattern}' "
        f"AND s.name LIKE '{startup_slice_pattern}' "
        "AND ts IS NOT NULL "
        "ORDER BY ts"
    )


def jank_frames_percentage(process_pattern):
    """Find and calculate janky frame count and percentage for a process pattern.
    This is the preferred query for a particular process. Ideally, the frametimeline.py
    function `get_jank_frames_per_process_bounded` should be used.

    Returns (jank_ratio_percentage, jank_frame_count, total_frame_count)
    """
    return (
        "INCLUDE PERFETTO module android.frames.timeline; "
        "WITH frames AS ( "
        "SELECT f.ts, f.dur, f.jank_type, p.name, f.layer_name "
        "FROM actual_frame_timeline_slice AS f "
        "JOIN process AS p ON p.upid=f.upid "
        f"WHERE p.name LIKE '{process_pattern}' "
        ") "
        "SELECT "
        "100.0 * SUM(CASE WHEN jank_type != 'None' THEN 1 ELSE 0 END) / COUNT(*) AS jank_ratio_percentage, "
        "SUM(CASE WHEN jank_type != 'None' THEN 1 ELSE 0 END) AS jank_frame_count, "
        "COUNT(*) AS total_frame_count "
        "FROM frames "
    )


def jank_frames_percentage_by_layer(layer_pattern):
    """Find and calculate janky frames for layers matching a SQL LIKE pattern.

    This measures compositor frame rows by ``layer_name``. It is distinct from
    :func:`jank_frames_percentage`, which attributes rows to processes via
    ``actual_frame_timeline_slice.upid``.

    Returns (jank_ratio_percentage, jank_frame_count, total_frame_count)
    """
    return (
        "INCLUDE PERFETTO module android.frames.timeline; "
        "WITH frames AS ( "
        "SELECT ts, dur, jank_type, layer_name "
        "FROM actual_frame_timeline_slice "
        f"WHERE layer_name LIKE '{layer_pattern}' "
        ") "
        "SELECT "
        "100.0 * SUM(CASE WHEN jank_type != 'None' THEN 1 ELSE 0 END) / COUNT(*) AS jank_ratio_percentage, "
        "SUM(CASE WHEN jank_type != 'None' THEN 1 ELSE 0 END) AS jank_frame_count, "
        "COUNT(*) AS total_frame_count "
        "FROM frames "
    )
