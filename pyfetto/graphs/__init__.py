# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
from typing import Any

from pyfetto.graphs.graphs import (
    create_freq_and_idle_graph,
    create_cluster_parallelism_graph,
    create_thread_summary_graph,
    create_thread_freq_summary_graph,
    create_thread_summary_comparison_graph,
    create_freq_and_idle_comparison_graph,
    create_utility_heatmap_graph,
    create_throughput_heatmap_graph,
    create_cpu_util_timeline_per_core_graph,
    create_cpu_util_timeline_per_thread_graph,
)

__all__ = [
    "create_freq_and_idle_graph",
    "create_cluster_parallelism_graph",
    "create_thread_summary_graph",
    "create_thread_freq_summary_graph",
    "create_thread_summary_comparison_graph",
    "create_freq_and_idle_comparison_graph",
    "create_utility_heatmap_graph",
    "create_throughput_heatmap_graph",
    "create_cpu_util_timeline_per_core_graph",
    "create_cpu_util_timeline_per_thread_graph",
]

_plugin_graphs_loaded = False


def __getattr__(name: str) -> Any:
    global _plugin_graphs_loaded
    if not _plugin_graphs_loaded:
        _plugin_graphs_loaded = True
        try:
            from pyfetto.plugin_loader import discover_plugins

            for plugin in discover_plugins():
                for func_name, func in plugin.graph_functions.items():
                    if func_name not in globals():
                        globals()[func_name] = func
                        __all__.append(func_name)
        except Exception:
            logging.debug("Failed to load graph plugins", exc_info=True)
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module 'pyfetto.graphs' has no attribute {name!r}")
