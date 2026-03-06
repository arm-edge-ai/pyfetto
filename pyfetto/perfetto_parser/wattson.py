# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import subprocess
from warnings import warn
import pandas as pd
import numpy as np
import json

from perfetto.trace_processor import TraceProcessor

import pyfetto.perfetto_parser.query_runner as qr

WATTSON_ESTIMATES_QUERY = (
    "INCLUDE PERFETTO MODULE wattson.estimates; SELECT * FROM _system_state_mw"
)


def get_timestamp_estimates(
    trace_file, fill_null: float = np.nan, trace_processor: TraceProcessor = None
):
    """
    Get Wattson power estimates for the given trace per timestamp

    :trace_file: The path to the trace file containing wattson power estimates
    :fill_null: (default: np.nan) The float replacement for `[NULL]` values in the Wattson Estimates table. Set to None to skip this step.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_file)).

    This function returns a pandas.DataFrame with the following columns:
        ts: int
        dur: int
        cpu0_mw: object
        cpu1_mw: object
        ... (other cpus)
        dsu_scu_mw: object
        gpu_mw: object
    """
    NULL = "[NULL]"
    estimates_df = qr.run_query_string(
        trace_file, WATTSON_ESTIMATES_QUERY, trace_processor=trace_processor
    )

    if fill_null is None:
        return estimates_df

    estimates_df = estimates_df.replace(
        to_replace=NULL, value=fill_null
    ).infer_objects()

    return estimates_df


def _run_wattson_metric(wattson_cmd, trace_file):
    binary = qr.get_trace_processor_shell_binary_command()

    output = "--metrics-output=json"
    cmd = [binary, "--run-metrics", wattson_cmd, trace_file, output]
    try:
        proc_trace_res = subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as e:
        warn(e.stderr.decode("utf-8"))

    stdout = qr._filter_out_non_ascii_bytes(proc_trace_res.stdout)
    str_json = stdout.decode("utf-8")

    json_data = json.loads(str_json)

    if json_data is None:
        warn(f"No wattson data found for {trace_file}")
        return None

    try:
        if wattson_cmd not in json_data:
            raise KeyError(wattson_cmd)
        wattson_data = json_data[wattson_cmd]
        return wattson_data
    except KeyError as ke:
        warn(ke)


def _parse_wattson_json(json_data, source_trace_file):
    PERIOD_INFO = "period_info"
    if PERIOD_INFO not in json_data:
        warn(f"{source_trace_file} did not have wattson data")
        raise KeyError(PERIOD_INFO)

    periods = json_data[PERIOD_INFO]

    data = []

    for period_data in periods:
        cpus = period_data["cpu_subsystem"]
        cores = cpus["policy0"]
        dsu = cpus["dsu_scu"]

        POWER_KEY = "estimated_mw"  # the key for power in the metric json data
        ENERGY_KEY = "estimated_mws"  # the key for energy in the metric json data

        COMPONENT = "component"
        POWER = "power"
        ENERGY = "energy"

        for key in cores.keys():
            if key not in {POWER_KEY, ENERGY_KEY}:
                cpu = cores[key]
                data.append(
                    {
                        COMPONENT: key,
                        POWER: cpu[POWER_KEY],
                        ENERGY: cpu[ENERGY_KEY],
                    }
                )

        data.append({COMPONENT: "dsu", POWER: dsu[POWER_KEY], ENERGY: dsu[ENERGY_KEY]})

    data_df = pd.DataFrame(data)

    return data_df


def get_wattson_rails_sum_over_trace(trace_file):
    """
    Get summed up values of wattson power estimates for entire trace for each device (cpu/dsu)

    :trace_file: the path for the trace file with the wattson metrics

    This returns a pandas.DataFrame with the following columns:
        component: object
        power: float (unit: mW)
        energy: float (unit: mWs)
    """
    METRIC = "wattson_trace_rails"
    json_data = _run_wattson_metric(METRIC, trace_file)
    return _parse_wattson_json(json_data, trace_file)


def get_wattson_rails_sum_over_marker(trace_file):
    """
    Get summed up values of wattson power estimates for marked trace for each device (cpu/dsu)

    :trace_file: the path for the trace file with the wattson metrics

    This returns a pandas.DataFrame with the following columns:
        component: object
        power: float (unit: mW)
        energy: float (unit: mWs)
    """
    METRIC = "wattson_marker_rails"
    json_data = _run_wattson_metric(METRIC, trace_file)
    return _parse_wattson_json(json_data, trace_file)
