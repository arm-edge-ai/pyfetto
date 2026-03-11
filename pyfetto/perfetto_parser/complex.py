# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

# Backwards-compatibility shim: re-exports all symbols from domain modules
# so that existing ``from pyfetto.perfetto_parser.complex import X`` continues
# to work.

from pyfetto.perfetto_parser.utils import *  # noqa: F401,F403
from pyfetto.perfetto_parser.idle_freq import *  # noqa: F401,F403
from pyfetto.perfetto_parser.thread import *  # noqa: F401,F403
from pyfetto.perfetto_parser.cluster import *  # noqa: F401,F403
from pyfetto.perfetto_parser.power import *  # noqa: F401,F403
from pyfetto.perfetto_parser.perf import *  # noqa: F401,F403

# Private helpers that tests/plugins import directly — star-import skips these
from pyfetto.perfetto_parser.thread import (  # noqa: F401
    _fetch_sched_switch_error,
    _fetch_sched_thread_activity,
    _fetch_cpufreq_counter,
    _transform_thread_activity,
    _compute_thread_cluster_residency,
)
from pyfetto.perfetto_parser.idle_freq import (  # noqa: F401
    _compute_per_cpu_breakdown,
    build_trace_single_dfs,
)
from pyfetto.perfetto_parser.perf import (  # noqa: F401
    _get_freq_samples,
    _get_pmu_samples,
    _get_top_threads,
    _get_top_thread_utids,
    _get_thread_durations,
    _get_thread_sched_out_samples,
    _merge_pmus_and_thread_samples,
)

# NB: Only add your function to this list if it can be used from the command line.
# There's no mechanism to give args from the command line to complex queries yet.
AVAILABLE_FUNCTIONS = []
