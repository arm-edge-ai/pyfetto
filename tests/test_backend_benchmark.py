# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Benchmark comparing CLI subprocess vs Python API query execution times.

Requires ``--run-integration``, ``--run-benchmark`` and a ``trace_processor_shell``
binary (either via ``TRACE_PROCESSOR_SHELL`` env var or on ``PATH``).

Usage:
    uv run pytest tests/test_backend_benchmark.py --run-integration --run-benchmark -s
"""

import os
import shutil
import time
from pathlib import Path

import pytest

import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.query_runner import (
    get_trace_processor,
    run_query_using_cli_subprocess,
    run_query_using_tp_python_api,
)

_has_cli_binary = bool(
    os.environ.get("TRACE_PROCESSOR_SHELL") or shutil.which("trace_processor_shell")
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.benchmark,
    pytest.mark.skipif(
        not _has_cli_binary,
        reason="trace_processor_shell binary not available; benchmark needs both backends",
    ),
]

DIR_TRACE = Path(__file__).parent / "traces"
TRACE_PATH = str(DIR_TRACE / "pixel9-youtube-sched-power.pftrace")

_STATIC_QUERIES = {
    name: getattr(qb, name)
    for name in dir(qb)
    if not name.startswith("_") and isinstance(getattr(qb, name), str)
}


@pytest.fixture(scope="module")
def trace_processor():
    """Shared TraceProcessor -- trace loading cost is paid once."""
    tp = get_trace_processor(TRACE_PATH)
    yield tp


def _time_call(func, *args, **kwargs):
    """Return (result, elapsed_seconds)."""
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    except RuntimeError:
        result = None
    elapsed = time.perf_counter() - start
    return result, elapsed


def test_benchmark_all_queries(trace_processor, capsys):
    """Run every static query on both backends and print a timing comparison."""
    results = []

    for name in sorted(_STATIC_QUERIES):
        sql = _STATIC_QUERIES[name]

        _, t_python = _time_call(
            run_query_using_tp_python_api, TRACE_PATH, sql, trace_processor
        )
        _, t_cli = _time_call(run_query_using_cli_subprocess, TRACE_PATH, sql)

        speedup = t_cli / t_python if t_python > 0 else float("inf")
        results.append((name, t_cli, t_python, speedup))

    # Print summary table
    with capsys.disabled():
        print("\n")
        print(f"{'Query':<45} {'CLI (s)':>9} {'API (s)':>9} {'Speedup':>9}")
        print("-" * 75)

        total_cli = 0.0
        total_api = 0.0
        for name, t_cli, t_python, speedup in sorted(results, key=lambda r: -r[3]):
            total_cli += t_cli
            total_api += t_python
            print(f"{name:<45} {t_cli:>9.4f} {t_python:>9.4f} {speedup:>8.1f}x")

        print("-" * 75)
        overall = total_cli / total_api if total_api > 0 else float("inf")
        print(f"{'TOTAL':<45} {total_cli:>9.4f} {total_api:>9.4f} {overall:>8.1f}x")
        print(f"\n{len(results)} queries benchmarked")
