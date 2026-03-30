# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Lightweight decorator for exposing analysis functions to the CLI.

Usage in domain modules::

    from pyfetto.perfetto_parser.cli_registry import cli_function

    @cli_function
    def get_energy_rails(trace_filename: str, ...) -> dict:
        ...

The decorator does not alter the function's behaviour. It attaches a
``_cli_meta`` attribute and registers the function in the global
``REGISTRY`` dict so the CLI can discover it at runtime.

Parameters named ``trace_filename`` and ``trace_processor`` are always
handled by the CLI dispatcher and never shown to the user.  Parameters
whose type hint resolves to ``pd.DataFrame`` with a ``None`` default are
treated as internal caching inputs and likewise hidden.

``cluster_map`` is marked as *auto-resolvable* — the CLI will query
``device_config.get_cluster_map()`` unless the user provides an explicit
override via ``--cluster-map-json``.
"""

from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

# Global registry populated by @cli_function at import time.
REGISTRY: dict[str, CliMeta] = {}

# Params the CLI fills in automatically (never shown to the user).
_INTERNAL_PARAMS = {"trace_filename", "trace_processor"}


@dataclass(frozen=True)
class CliParam:
    """Descriptor for a single CLI-visible parameter."""

    name: str
    python_type: type | None = None
    default: object = inspect.Parameter.empty
    auto_resolve: bool = False


@dataclass(frozen=True)
class CliMeta:
    """Metadata attached to a decorated function."""

    func: Callable
    name: str
    module: str
    params: tuple[CliParam, ...] = field(default_factory=tuple)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _unwrap_optional(hint):
    """Return the inner type of Optional[X] / X | None, else hint itself."""
    origin = typing.get_origin(hint)
    if origin is typing.Union:
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return args[0] if len(args) == 1 else hint
    return hint


def _is_dataframe_hint(hint) -> bool:
    if hint is None:
        return False
    return _unwrap_optional(hint) is pd.DataFrame


# ------------------------------------------------------------------
# Decorator
# ------------------------------------------------------------------


def cli_function(func: Callable) -> Callable:
    """Mark *func* as available from the ``pyfetto analyze`` CLI command."""

    sig = inspect.signature(func)
    try:
        hints = typing.get_type_hints(func)
    except (NameError, AttributeError, TypeError):
        hints = {}

    params: list[CliParam] = []
    for pname, param in sig.parameters.items():
        if pname in _INTERNAL_PARAMS:
            continue

        hint = hints.get(pname)

        # Skip optional DataFrame caching inputs (typed or untyped).
        if param.default is None:
            if _is_dataframe_hint(hint) or hint is None:
                continue

        params.append(
            CliParam(
                name=pname,
                python_type=_unwrap_optional(hint) if hint else None,
                default=param.default,
                auto_resolve=(pname == "cluster_map"),
            )
        )

    module = getattr(func, "__module__", "").rsplit(".", 1)[-1]
    meta = CliMeta(
        func=func,
        name=func.__name__,
        module=module,
        params=tuple(params),
    )
    func._cli_meta = meta  # noqa: B010
    REGISTRY[func.__name__] = meta
    return func
