# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
from typing import Callable

__all__ = [
    "run_query",
    "complex",
    "frametimeline",
    "query_runner",
    "query_bank",
]

from pyfetto.perfetto_parser.query_runner import run_query
from pyfetto.perfetto_parser import complex, frametimeline, query_runner, query_bank

_plugin_parsers_loaded = False


def __getattr__(name: str) -> Callable[..., object]:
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
            logging.debug("Failed to load parser plugins", exc_info=True)
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module 'pyfetto.perfetto_parser' has no attribute {name!r}")
