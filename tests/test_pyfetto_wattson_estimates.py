# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for Wattson power estimation parsing and null handling."""

import pytest
import pandas as pd
import numpy as np
import json

from pyfetto.perfetto_parser import wattson
import pyfetto.perfetto_parser.query_bank as qb

wattson_estimates_df = pd.DataFrame(
    [
        {
            "index": 0,
            "ts_ns": 1459062048661,
            "dur_ns": 3158437,
            "cpu0_mw": 39.69,
            "cpu1_mw": np.nan,
            "cpu2_mw": np.nan,
            "cpu3_mw": np.nan,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 1,
            "ts_ns": 1459065207098,
            "dur_ns": 52,
            "cpu0_mw": 39.69,
            "cpu1_mw": np.nan,
            "cpu2_mw": np.nan,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 2,
            "ts_ns": 1459065207150,
            "dur_ns": 3229,
            "cpu0_mw": 39.69,
            "cpu1_mw": 1.340000,
            "cpu2_mw": np.nan,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 3,
            "ts_ns": 1459065210379,
            "dur_ns": 27500,
            "cpu0_mw": 39.69,
            "cpu1_mw": 1.340000,
            "cpu2_mw": np.nan,
            "cpu3_mw": 39.690000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 4,
            "ts_ns": 1459065237879,
            "dur_ns": 231771,
            "cpu0_mw": 39.69,
            "cpu1_mw": 1.340000,
            "cpu2_mw": np.nan,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 5,
            "ts_ns": 1462666090118,
            "dur_ns": 93125,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 1.340000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 6,
            "ts_ns": 1462666183243,
            "dur_ns": 21562,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 39.690000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 7,
            "ts_ns": 1462666204805,
            "dur_ns": 863646,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 1.340000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 8,
            "ts_ns": 1462667068451,
            "dur_ns": 13906,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 1.340000,
            "cpu3_mw": 39.690000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
        {
            "index": 9,
            "ts_ns": 1462667082357,
            "dur_ns": 9104844,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 1.340000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": np.nan,
        },
    ]
)

no_null_wattson_estimates_df = pd.DataFrame(
    [
        {
            "index": 0,
            "ts_ns": 1462666090118,
            "dur_ns": 93125,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 1.340000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": 0.0,
        },
        {
            "index": 1,
            "ts_ns": 1462666183243,
            "dur_ns": 21562,
            "cpu0_mw": 39.69,
            "cpu1_mw": 39.690000,
            "cpu2_mw": 39.690000,
            "cpu3_mw": 1.340000,
            "cpu4_mw": 0.0,
            "cpu5_mw": 0.0,
            "cpu6_mw": 0.0,
            "cpu7_mw": 0.0,
            "dsu_scu_mw": 18.390000,
            "gpu_mw": 0.0,
        },
    ]
)

wattson_trace_metric_json = """
{
    "metric_version": 4,
    "power_model_version": 1,
    "is_crude_estimate": false,
    "period_info": [
        {
            "period_id": 1,
            "period_dur": 1318164075070,
            "cpu_subsystem": {
                "estimated_mw": 38.061703,
                "estimated_mws": 50171.570312,
                "policy0": {
                    "estimated_mw": 31.495974,
                    "estimated_mws": 41516.863281,
                    "cpu0": {
                        "estimated_mw": 8.846391,
                        "estimated_mws": 11660.994141
                    },
                    "cpu1": {
                        "estimated_mw": 7.699915,
                        "estimated_mws": 10149.751953
                    },
                    "cpu2": {
                        "estimated_mw": 7.684611,
                        "estimated_mws": 10129.578125
                    },
                    "cpu3": {
                        "estimated_mw": 7.265058,
                        "estimated_mws": 9576.538086
                    }
                },
                "dsu_scu": {
                    "estimated_mw": 6.56573,
                    "estimated_mws": 8654.708984
                }
            }
        }
    ]
}
"""

wattson_metric_over_trace_df = pd.DataFrame(
    {
        "component": {0: "cpu0", 1: "cpu1", 2: "cpu2", 3: "cpu3", 4: "dsu"},
        "power_mw": {0: 8.846391, 1: 7.699915, 2: 7.684611, 3: 7.265058, 4: 6.56573},
        "energy_mws": {
            0: 11660.994141,
            1: 10149.751953,
            2: 10129.578125,
            3: 9576.538086,
            4: 8654.708984,
        },
    }
)


@pytest.mark.parametrize(
    "estimates_df",
    [wattson_estimates_df, no_null_wattson_estimates_df],
    ids=["wattson_estimates", "no_null_wattson_estimates"],
)
def test_wattson_estimates_null_behaviour(monkeypatch, estimates_df):
    TRACE_FILE = "dummy_test.pftrace"

    def mock_run_query(trace_file, query_sql, *args, **kwargs):
        if trace_file == TRACE_FILE and query_sql == qb.wattson_estimates:
            return estimates_df
        else:
            raise NotImplementedError("Non wattson query mock")

    monkeypatch.setattr("pyfetto.perfetto_parser.wattson.run_query", mock_run_query)

    data_df = mock_run_query(TRACE_FILE, qb.wattson_estimates)
    has_missing = data_df.isna().any().any()

    nofill = wattson.get_timestamp_estimates(TRACE_FILE, fill_null=None)
    assert not has_missing or nofill["cpu1_mw"].isna().any(), (
        "No missing values found in dummy data"
    )

    fillnan = wattson.get_timestamp_estimates(TRACE_FILE)
    assert (
        not has_missing
        or fillnan["cpu1_mw"].isna().any()
        and not fillnan["cpu1_mw"].isna().all()
    ), "Missing values not replaced with NaN"

    fill_zeros = wattson.get_timestamp_estimates(TRACE_FILE, fill_null=0)
    assert (
        not has_missing
        or 0 in fill_zeros["cpu1_mw"].values
        and not fill_zeros["cpu1_mw"].isna().any()
    ), "Missing values not replaced with zeros"


@pytest.mark.parametrize(
    "metric_df, metric_name",
    [(wattson_metric_over_trace_df, "wattson_trace_rails")],
    ids=["wattson_metric_over_trace"],
)
def test_wattson_parse_json(monkeypatch, metric_df, metric_name):
    TRACE_FILE = "dummy_test.pftrace"

    def new_run_wattson_metric(wattson_cmd, trace_file, *args, **kwargs):
        if trace_file == TRACE_FILE and wattson_cmd == metric_name:
            return json.loads(wattson_trace_metric_json)
        else:
            raise NotImplementedError(f"Wrong dummy trace file: {trace_file}")

    monkeypatch.setattr(wattson, "_run_wattson_metric", new_run_wattson_metric)
    data_df = wattson.get_wattson_rails_sum_over_trace(TRACE_FILE)

    assert data_df.equals(metric_df), "Metric data mismatch"
