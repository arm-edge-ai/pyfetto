# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandas as pd
import pytest

from pyfetto.graphs import (
    create_cpu_util_timeline_per_core_graph,
    create_cpu_util_timeline_per_thread_graph,
)
import pyfetto.perfetto_parser.cpu_utilisation as cpu_utilisation


def _cpu_timeline() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cpu_id": [0, 1],
            "ts_ns": [1_000_000_000, 1_000_000_000],
            "utilization_pct": [25.0, 75.0],
        }
    )


def _thread_timeline() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "utid": [10],
            "tid": [20],
            "thread_name": ["worker"],
            "process_name": ["app"],
            "ts_ns": [1_000_000_000],
            "utilization_pct": [50.0],
        }
    )


def _thread_per_cpu_timeline() -> pd.DataFrame:
    return _thread_timeline().assign(cpu_id=1)


@pytest.mark.parametrize(
    ("analysis_function", "raw_timeline"),
    [
        (
            cpu_utilisation.get_cpu_utilisation_timeline_per_core_bounded,
            _cpu_timeline(),
        ),
        (
            cpu_utilisation.get_cpu_utilisation_timeline_per_thread_per_core_bounded,
            _thread_per_cpu_timeline(),
        ),
    ],
)
def test_cpu_timelines_resolve_cluster_map_from_trace(
    monkeypatch, analysis_function, raw_timeline
):
    cluster_map_calls = []

    def fake_get_cluster_map(trace, trace_processor=None):
        cluster_map_calls.append((trace, trace_processor))
        return {"little": [0], "big": [1]}

    monkeypatch.setattr(cpu_utilisation, "get_cluster_map", fake_get_cluster_map)
    monkeypatch.setattr(
        cpu_utilisation,
        "_get_raw_timeline",
        lambda *args, **kwargs: (raw_timeline.copy(), 1_000_000_000),
    )

    result = analysis_function("trace.pftrace")

    assert cluster_map_calls == [("trace.pftrace", None)]
    assert result["cluster"].tolist() == [
        "little" if cpu == 0 else "big" for cpu in result["cpu"]
    ]


def test_explicit_cluster_map_skips_trace_lookup(monkeypatch):
    monkeypatch.setattr(
        cpu_utilisation,
        "get_cluster_map",
        lambda *args, **kwargs: pytest.fail("unexpected cluster-map lookup"),
    )
    monkeypatch.setattr(
        cpu_utilisation,
        "_get_raw_timeline",
        lambda *args, **kwargs: (_cpu_timeline(), 1_000_000_000),
    )

    result = cpu_utilisation.get_cpu_utilisation_timeline_per_core_bounded(
        "trace.pftrace",
        cluster_map={"provided": [0, 1]},
    )

    assert result["cluster"].tolist() == ["provided", "provided"]


def test_per_thread_timeline_does_not_require_cpu_or_cluster_map(monkeypatch):
    monkeypatch.setattr(
        cpu_utilisation,
        "get_cluster_map",
        lambda *args, **kwargs: pytest.fail("unexpected cluster-map lookup"),
    )
    monkeypatch.setattr(
        cpu_utilisation,
        "_get_raw_timeline",
        lambda *args, **kwargs: (_thread_timeline(), 1_000_000_000),
    )

    result = cpu_utilisation.get_cpu_utilisation_timeline_per_thread_bounded(
        "trace.pftrace"
    )

    assert "cpu" not in result
    assert "cluster" not in result
    assert result.loc[0, "thread_label"] == "app:worker (tid=20, utid=10)"


def test_prepared_timelines_render_with_existing_graphs(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cpu_utilisation,
        "get_cluster_map",
        lambda *args, **kwargs: {"little": [0], "big": [1]},
    )
    monkeypatch.setattr(
        cpu_utilisation,
        "_get_raw_timeline",
        lambda *args, **kwargs: (_cpu_timeline(), 1_000_000_000),
    )
    per_core = cpu_utilisation.get_cpu_utilisation_timeline_per_core_bounded(
        "trace.pftrace"
    )

    monkeypatch.setattr(
        cpu_utilisation,
        "_get_raw_timeline",
        lambda *args, **kwargs: (_thread_timeline(), 1_000_000_000),
    )
    per_thread = cpu_utilisation.get_cpu_utilisation_timeline_per_thread_bounded(
        "trace.pftrace"
    )

    create_cpu_util_timeline_per_core_graph(
        per_core,
        filename="per-core",
        savepath=str(tmp_path),
        hide_plot=True,
    )
    create_cpu_util_timeline_per_thread_graph(
        per_thread,
        filename="per-thread",
        savepath=str(tmp_path),
        hide_plot=True,
    )

    assert (tmp_path / "cpuutil-cores-per-core.png").exists()
    assert (tmp_path / "cpuutil-threads-per-thread.png").exists()
