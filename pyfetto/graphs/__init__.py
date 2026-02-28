# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

from pyfetto.graphs.graphs import (
    create_freq_and_idle_graph,
    create_cluster_parallelism_graph,
    create_thread_summary_graph,
    create_power_rails_graph,
    create_thread_ipc_graphs,
    create_thread_freq_summary_graph,
    create_thread_summary_comparison_graph,
    create_freq_and_idle_comparison_graph,
    create_utility_heatmap_graph,
    create_throughput_heatmap_graph,
)

__all__ = [
    "create_freq_and_idle_graph",
    "create_cluster_parallelism_graph",
    "create_thread_summary_graph",
    "create_power_rails_graph",
    "create_thread_ipc_graphs",
    "create_thread_freq_summary_graph",
    "create_thread_summary_comparison_graph",
    "create_freq_and_idle_comparison_graph",
    "create_utility_heatmap_graph",
    "create_throughput_heatmap_graph",
]
