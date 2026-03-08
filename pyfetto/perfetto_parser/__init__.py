# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

__all__ = [
    "run_query_string",
    "run_query",
    "run_query_with_args",
    "complex",
    "frametimeline",
    "query_runner",
]

from pyfetto.perfetto_parser.query_runner import (
    run_query_string,
    run_query,
    run_query_with_args,
)
from pyfetto.perfetto_parser import complex, frametimeline, query_runner

_plugin_parsers_loaded = False


def __getattr__(name):
    global _plugin_parsers_loaded
    if not _plugin_parsers_loaded:
        _plugin_parsers_loaded = True
        try:
            from pyfetto.plugin_loader import discover_plugins

            for plugin in discover_plugins():
                for func_name, func in plugin.parser_functions.items():
                    if func_name not in globals():
                        globals()[func_name] = func
                        __all__.append(func_name)
        except Exception:
            pass
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module 'pyfetto.perfetto_parser' has no attribute {name!r}")
