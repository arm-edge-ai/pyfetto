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
    # --- complex.py queries (previously inline) ---
    "sched_switch_ftrace": (
        "SELECT f.ts, f.cpu, t.tid as prev_pid, a.int_value as next_pid "
        "FROM ftrace_event as f "
        "LEFT JOIN args a ON a.arg_set_id=f.arg_set_id "
        "LEFT JOIN thread t on t.utid=f.utid "
        "where f.name='sched_switch' AND a.flat_key='next_pid'"
    ),
    "cpuidle_counter_with_name": (
        "SELECT ts, t.name, cpu, value FROM counter AS c "
        "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        "WHERE t.name = 'cpuidle'"
    ),
    "sched_thread_activity": (
        "SELECT process.name AS process_name, thread.name AS thread_name, "
        "ts, ts_end, cpu, thread.tid AS pid, process.pid AS tgid "
        "FROM sched "
        "LEFT JOIN thread USING(utid) "
        "LEFT JOIN process USING(upid) ORDER BY ts ASC"
    ),
    "cpufreq_counter": (
        "SELECT ts, cpu, value FROM counter AS c "
        "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        "WHERE t.name = 'cpufreq'"
    ),
    "cpuidle_and_cpufreq_counter": (
        "SELECT ts, t.name, cpu, value FROM counter AS c "
        "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        "WHERE t.name = 'cpuidle' OR t.name = 'cpufreq'"
    ),
    "suspend_resume_slices": (
        "SELECT * FROM slice WHERE category='Suspend/Resume Latency' "
        "AND (name LIKE '%syscore_resume%' OR name LIKE '%timekeeping_freeze%')"
    ),
    "ftrace_cpus": (
        "SELECT cpu FROM ftrace_event"
    ),
    "counter_track_names": (
        "SELECT t.name FROM counter AS c "
        "LEFT JOIN counter_track t ON c.track_id = t.id"
    ),
    "energy_rail_by_name": (
        "SELECT ts, t.name, value FROM counter AS c "
        "LEFT JOIN counter_track t ON c.track_id = t.id "
        "WHERE t.name=\"{rail_name}\""
    ),
    "pmu_samples": (
        "SELECT ts, cpu, t.name as counter_name, value as counter_value "
        "FROM counter c "
        "JOIN perf_counter_track t ON c.track_id = t.id "
        "WHERE counter_name != 'sched/sched_switch'"
    ),
    "cpufreq_samples": (
        "SELECT ts, cpu, value AS freq FROM counter AS c "
        "JOIN cpu_counter_track AS t ON c.track_id = t.id "
        "WHERE t.name = 'cpufreq'"
    ),
    "thread_durations": (
        "SELECT SUM(dur) AS duration, t.utid AS utid, "
        "t.name AS thread_name, p.name AS process_name "
        "FROM sched AS s JOIN thread AS t ON s.utid = t.utid "
        "JOIN process AS p ON t.upid = p.upid "
        "WHERE p.name IS NOT NULL "
        "GROUP BY t.utid, t.name, p.name"
    ),
    "thread_sched_out_samples": (
        "SELECT ts_end AS ts, cpu, t.utid AS utid, t.name AS thread_name "
        "FROM sched AS s JOIN thread AS t ON s.utid = t.utid"
    ),
    "ftrace_event_util": (
        "SELECT ts, EXTRACT_ARG(arg_set_id, 'cpu') AS cpu, "
        "EXTRACT_ARG(arg_set_id, '{key}') AS util "
        "FROM ftrace_event WHERE name='{name}'"
    ),
    "cpuidle_counter": (
        "SELECT ts, cpu, value FROM counter AS c "
        "LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id "
        "WHERE t.name = 'cpuidle'"
    ),
    "inst_retired_pmu": (
        "SELECT ts, cpu, value FROM counters AS c "
        "JOIN perf_counter_track AS t ON c.track_id = t.id "
        "WHERE c.name = 'armv8_pmuv3-inst_retired'"
    ),
    "power_rails_cpu_energy": (
        "SELECT track_id, ts, value, counter_track.name as name "
        "FROM counter INNER JOIN counter_track "
        "WHERE (track_id == counter_track.id "
        "AND counter_track.name LIKE '%power.rails.cpu%')"
    ),
    # --- applaunch.py / toggle_mti.py queries ---
    "android_logs": (
        "SELECT * FROM android_logs"
    ),
    # --- device_config.py queries ---
    "machine_build_fingerprint": (
        "SELECT android_build_fingerprint FROM machine"
    ),
    "cpu_cluster_info": (
        "SELECT cluster_id, cpu, processor FROM cpu"
    ),
    "cpu_available_freq_by_cluster": (
        "SELECT cluster_id, freq FROM cpu as C "
        "LEFT JOIN cpu_available_frequencies as F "
        "ON C.cpu = F.cpu"
    ),
    # --- renderer.py queries ---
    "thread_utid_by_tid": (
        "SELECT utid FROM thread WHERE tid = {tid};"
    ),
    "sched_by_utid": (
        "SELECT * FROM sched WHERE utid = {utid} ORDER BY ts;"
    ),
    # --- frametimeline.py queries ---
    "per_frame_metrics": (
        "INCLUDE PERFETTO MODULE android.frames.per_frame_metrics;\n"
        "SELECT c.frame_id, f.overrun, c.app_vsync_delay, f.ui_time, c.do_frame_dur, c.draw_frame_dur,\n"
        "c.cpu_time, f.was_jank, f.was_slow_frame, f.was_big_jank, f.was_huge_jank \n"
        "FROM android_cpu_time_per_frame as c INNER JOIN android_frame_stats f on c.frame_id=f.frame_id"
    ),
    "android_frames": (
        "INCLUDE PERFETTO MODULE android.frames.timeline;\n"
        "SELECT * FROM android_frames"
    ),
    "all_slices": (
        "SELECT * from slice"
    ),
    # --- wattson.py queries ---
    "wattson_estimates": (
        "INCLUDE PERFETTO MODULE wattson.estimates; SELECT * FROM _system_state_mw"
    ),
}
