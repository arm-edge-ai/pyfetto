# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unified pyfetto CLI with plugin auto-discovery."""

import inspect
import json
import logging
import re
import typing
from collections.abc import Callable
from enum import Enum
from io import StringIO
from typing import Annotated, Optional

import pandas as pd
import typer
from dotenv import load_dotenv

import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.query_runner import (
    TraceProcessor,
    get_trace_processor,
    run_query,
)

# Importing complex triggers the star-imports which register @cli_function
# decorated functions into the global REGISTRY.
import pyfetto.perfetto_parser.complex  # noqa: F401
from pyfetto.perfetto_parser.cli_registry import REGISTRY, _INTERNAL_PARAMS
from pyfetto.plugin_loader import discover_plugins

FORMATTER_REGEX = re.compile("{[^}]+}")
logger = logging.getLogger(__name__)

app = typer.Typer(
    name="pyfetto",
    help="Device-neutral Perfetto trace analysis and visualisation toolkit",
    no_args_is_help=True,
)


def _parse_query_args(value: str) -> dict[str, str]:
    """Typer callback: parse 'key=value,key=value' into a dict."""
    if not value:
        return {}
    pairs = {}
    for item in value.split(","):
        if "=" not in item:
            raise typer.BadParameter(f"Expected key=value format, got '{item}'")
        key, val = item.split("=", 1)
        pairs[key] = val
    return pairs


class Backend(str, Enum):
    cli = "cli"
    api = "api"


def _get_available_queries() -> tuple[list[str], dict[str, list[str]]]:
    """Get sorted list of available queries and their arguments.

    Simple queries (module-level strings) have no args.
    Parameterized queries (functions) have args derived from their signature.
    """
    simple = {}
    parameterized = {}
    for name in sorted(dir(qb)):
        if name.startswith("_"):
            continue
        attr = getattr(qb, name)
        if isinstance(attr, str):
            simple[name] = None
        elif callable(attr):
            sig = inspect.signature(attr)
            parameterized[name] = list(sig.parameters.keys())
    available = sorted(list(simple.keys()) + list(parameterized.keys()))
    return available, parameterized


def _get_available_complex_queries() -> list[str]:
    """Get sorted list of available complex query function names."""
    return sorted(REGISTRY.keys())


def _get_all_analysis_functions() -> dict[str, Callable[..., object]]:
    """Collect analysis functions from registry and plugins."""
    funcs = {name: meta.func for name, meta in REGISTRY.items()}
    for plugin in discover_plugins():
        for name, func in plugin.available_functions.items():
            if name not in funcs:
                funcs[name] = func
    return funcs


# Argument building for analysis functions


def _unwrap_optional(hint: object) -> object:
    """Unwrap Optional[X] / X | None to X. Returns None if not optional."""
    origin = typing.get_origin(hint)
    if origin is typing.Union:
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return args[0] if len(args) == 1 else hint
    return hint


def _coerce_value(
    value_str: str, target_type: object
) -> str | bool | int | float | None | list[object] | dict[str, object]:
    """Coerce a string CLI arg to the target Python type."""
    if target_type is None:
        return value_str
    if target_type is bool or target_type is type(True):
        return value_str.lower() in ("true", "1", "yes")
    if target_type is int:
        return int(value_str)
    if target_type is float:
        return float(value_str)
    if target_type is str:
        return value_str
    if typing.get_origin(target_type) is list or target_type is list:
        return json.loads(value_str)
    if target_type is dict or typing.get_origin(target_type) is dict:
        return json.loads(value_str)
    return value_str


def _build_function_kwargs(
    func: Callable[..., object],
    input_file: str,
    trace_processor: TraceProcessor | None,
    user_args: dict[str, str],
    cluster_map_json: str | None,
) -> dict[str, object]:
    """Build kwargs for an analysis function from CLI args + auto-resolution."""
    meta = getattr(func, "_cli_meta", None)
    sig = inspect.signature(func)

    kwargs = {}

    # Fill in internal params.
    for name in _INTERNAL_PARAMS:
        if name in sig.parameters:
            if name == "trace_filename":
                kwargs[name] = input_file
            elif name == "trace_processor":
                kwargs[name] = trace_processor

    if meta is not None:
        # Use the pre-computed CliParam list — it already excludes internal
        # and DataFrame-caching params.
        for cli_param in meta.params:
            name = cli_param.name

            if cli_param.auto_resolve:
                if cluster_map_json:
                    with open(cluster_map_json, encoding="utf-8") as f:
                        kwargs[name] = json.load(f)
                elif name in user_args:
                    kwargs[name] = json.loads(user_args.pop(name))
                else:
                    from pyfetto.perfetto_parser.device_config import get_cluster_map

                    kwargs[name] = get_cluster_map(
                        input_file, trace_processor=trace_processor
                    )
                continue

            if name in user_args:
                kwargs[name] = _coerce_value(user_args[name], cli_param.python_type)
            elif cli_param.default is not inspect.Parameter.empty:
                pass  # let the function use its own default
            else:
                typer.echo(f"Missing required argument: {name}")
                raise typer.Exit(code=1)
    else:
        # Fallback for plugin functions without _cli_meta.
        try:
            hints = typing.get_type_hints(func)
        except (NameError, AttributeError, TypeError):
            hints = {}
        for name, param in sig.parameters.items():
            if name in _INTERNAL_PARAMS or name in kwargs:
                continue
            hint = hints.get(name)
            unwrapped = _unwrap_optional(hint) if hint else None
            if unwrapped is pd.DataFrame and param.default is None:
                continue
            if name in user_args:
                kwargs[name] = _coerce_value(user_args[name], unwrapped)
            elif param.default is not inspect.Parameter.empty:
                pass
            else:
                typer.echo(f"Missing required argument: {name}")
                raise typer.Exit(code=1)

    return kwargs


def _output_result(result: object, output_path: str | None) -> None:
    """Write analysis result to stdout or file."""
    if isinstance(result, pd.DataFrame):
        buf = StringIO() if output_path is None else output_path
        result.to_csv(buf, index=False)
        if output_path is None:
            print(buf.getvalue())
    else:
        text = json.dumps(result, indent=2, default=str)
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text)
        else:
            print(text)


# Commands


@app.command()
def query(
    input_file: Annotated[
        str, typer.Option("--input", "-i", help="Input perfetto trace")
    ],
    query_name: Annotated[
        str, typer.Option("--query", "-q", help="Name of query to run")
    ],
    query_args: Annotated[
        str,
        typer.Option(
            "--args",
            "-a",
            help="Arguments for parameterized queries (key=value,key=value)",
            callback=_parse_query_args,
        ),
    ] = "",
    output: Annotated[
        Optional[str], typer.Option("--output", "-o", help="Output file path")
    ] = None,
    confluence_table: Annotated[
        bool,
        typer.Option(
            "--confluence-table", "-c", help="Output as confluence table format"
        ),
    ] = False,
    backend: Annotated[
        Optional[Backend],
        typer.Option(
            help="Query backend: 'cli' uses trace_processor_shell binary, "
            "'api' uses the Perfetto Python API. "
            "Defaults to cli if not specified."
        ),
    ] = None,
) -> None:
    """Process a trace query."""
    trace_processor = None
    backend_value = backend.value if backend else None

    if backend_value == "api":
        trace_processor = get_trace_processor(input_file)
    elif backend_value == "cli":
        from pyfetto.perfetto_parser.query_runner import (
            get_trace_processor_shell_binary_command,
        )

        get_trace_processor_shell_binary_command()

    available_queries, _ = _get_available_queries()
    complex_queries = _get_available_complex_queries()

    if query_name in complex_queries:
        meta = REGISTRY.get(query_name)
        if meta is None:
            typer.echo(f"Complex query '{query_name}' not found")
            raise typer.Exit(code=1)
        df = meta.func(input_file, trace_processor=trace_processor)
    elif query_name in available_queries:
        attr = getattr(qb, query_name)
        if callable(attr):
            sql = attr(**query_args)
        else:
            sql = attr
        df = run_query(input_file, sql, trace_processor=trace_processor)
    else:
        typer.echo(f"Query '{query_name}' not found")
        raise typer.Exit(code=1)

    if confluence_table:
        buf = StringIO()
        buf.write("||" + "||".join(df.columns) + "||\n")
        for _, row in df.iterrows():
            buf.write("|" + "|".join([str(x) for x in row]) + "|\n")

        if output is not None:
            with open(output, "w", encoding="utf-8") as f:
                f.write(buf.getvalue())
        else:
            print(buf.getvalue())
    else:
        output_location = output
        if output_location is None:
            output_location = StringIO()

        df.to_csv(output_location, index=False)

        if not output:
            print(output_location.getvalue())


@app.command()
def analyze(
    input_file: Annotated[
        str, typer.Option("--input", "-i", help="Input perfetto trace")
    ],
    function_name: Annotated[
        str,
        typer.Option("--function", "-f", help="Analysis function name"),
    ],
    function_args: Annotated[
        str,
        typer.Option(
            "--args",
            "-a",
            help="Function arguments (key=value,key=value)",
        ),
    ] = "",
    cluster_map_json: Annotated[
        Optional[str],
        typer.Option(
            "--cluster-map-json",
            help="JSON file with cluster map (overrides auto-detection)",
        ),
    ] = None,
    output: Annotated[
        Optional[str], typer.Option("--output", "-o", help="Output file path")
    ] = None,
    backend: Annotated[
        Optional[Backend],
        typer.Option(
            help="Query backend: 'cli' uses trace_processor_shell binary, "
            "'api' uses the Perfetto Python API. "
            "Defaults to cli if not specified."
        ),
    ] = None,
) -> None:
    """Run a complex analysis function on a trace."""
    all_funcs = _get_all_analysis_functions()

    if function_name not in all_funcs:
        typer.echo(f"Analysis function '{function_name}' not found")
        raise typer.Exit(code=1)

    trace_processor = None
    backend_value = backend.value if backend else None
    if backend_value == "api":
        trace_processor = get_trace_processor(input_file)
    elif backend_value == "cli":
        from pyfetto.perfetto_parser.query_runner import (
            get_trace_processor_shell_binary_command,
        )

        get_trace_processor_shell_binary_command()

    func = all_funcs[function_name]
    user_args = _parse_query_args(function_args)

    kwargs = _build_function_kwargs(
        func, input_file, trace_processor, user_args, cluster_map_json
    )
    result = func(**kwargs)
    _output_result(result, output)


@app.command("list")
def list_queries() -> None:
    """List available queries, analysis functions, and plugins."""
    available_queries, available_args = _get_available_queries()
    complex_queries = _get_available_complex_queries()
    all_queries = available_queries + complex_queries

    for query_name in all_queries:
        print(f"query: {query_name}")
        if query_name in available_args:
            for arg_name in available_args[query_name]:
                print(f"      arg: {arg_name}")

    # Analysis functions grouped by source module
    if REGISTRY:
        print()
        by_module: dict[str, list[str]] = {}
        for name, meta in sorted(REGISTRY.items()):
            by_module.setdefault(meta.module, []).append(name)
        for module, names in sorted(by_module.items()):
            print(f"analysis: {module}")
            for name in names:
                meta = REGISTRY[name]
                print(f"  function: {name}")
                for p in meta.params:
                    type_name = (
                        getattr(p.python_type, "__name__", "str")
                        if p.python_type
                        else "str"
                    )
                    auto = " [auto-resolved]" if p.auto_resolve else ""
                    print(f"      arg: {p.name} ({type_name}){auto}")

    plugins = discover_plugins()
    if plugins:
        print()
        for plugin in plugins:
            if plugin.error:
                print(f"plugin: [error] {plugin.error}")
            elif plugin.meta:
                meta = plugin.meta
                name = getattr(meta, "name", "unknown")
                platform = getattr(meta, "platform", "unknown")
                print(f"plugin: {name} (pyfetto {platform})")
                for func_name in plugin.available_functions:
                    print(f"      function: {func_name}")


@app.command()
def graph() -> None:
    """Generate graphs."""
    print("Not implemented")


def create_app() -> typer.Typer:
    """Register plugin commands once, retaining core and first-plugin precedence."""
    names = {group.name for group in app.registered_groups if group.name}
    for command in app.registered_commands:
        if command.name:
            names.add(command.name)
        elif command.callback is not None:
            names.add(command.callback.__name__.replace("_", "-"))
    plugins = discover_plugins()
    for plugin in plugins:
        if isinstance(plugin.typer_app, typer.Typer):
            name = plugin.typer_app.info.name
            if not isinstance(name, str) or not name.strip():
                logger.warning("Plugin CLI must have an explicit non-empty name")
            elif name not in names:
                app.add_typer(plugin.typer_app, name=name)
                names.add(name)
    return app


def main() -> None:
    """Main CLI entry point."""
    load_dotenv()
    create_app()()


if __name__ == "__main__":
    main()
