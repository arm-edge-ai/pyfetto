# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unified pyfetto CLI with plugin auto-discovery."""

import re
from enum import Enum
from io import StringIO
from typing import Annotated, Optional

import typer
from dotenv import load_dotenv

from pyfetto.perfetto_parser.databank_of_queries import queries
from pyfetto.perfetto_parser.query_runner import (
    get_trace_processor,
    run_query,
    run_query_with_args,
)
import pyfetto.perfetto_parser.complex
from pyfetto.plugin_loader import discover_plugins

FORMATTER_REGEX = re.compile("{[^}]+}")

app = typer.Typer(
    name="pyfetto",
    help="Performance trace processing and visualization toolkit",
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


def _get_available_queries():
    """Get sorted list of available simple queries and their arguments."""
    available = sorted([q for q in queries.keys() if not q.startswith("_")])
    available_args = {}
    for query_name in available:
        query = queries[query_name]
        matches = FORMATTER_REGEX.findall(query)
        if matches:
            available_args[query_name] = [m[1:-1] for m in matches]
    return available, available_args


def _get_available_complex_queries():
    """Get sorted list of available complex query function names."""
    return sorted(
        [q.__name__ for q in pyfetto.perfetto_parser.complex.AVAILABLE_FUNCTIONS]
    )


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
):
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
        func = pyfetto.perfetto_parser.complex.__dict__.get(query_name, None)
        if func is None:
            typer.echo(f"Complex query '{query_name}' not found")
            raise typer.Exit(code=1)
        df = func(input_file, trace_processor=trace_processor)
    elif query_args:
        df = run_query_with_args(
            input_file, query_name, trace_processor=trace_processor, **query_args
        )
    elif query_name in available_queries:
        df = run_query(input_file, query_name, trace_processor=trace_processor)
    else:
        typer.echo(f"Query '{query_name}' not found")
        raise typer.Exit(code=1)

    if confluence_table:
        output_location = output
        to_file = output_location is not None

        if to_file:
            output_location = open(output_location, "w")
        else:
            output_location = StringIO()

        output_location.write("||" + "||".join(df.columns) + "||\n")
        for _, row in df.iterrows():
            output_location.write("|" + "|".join([str(x) for x in row]) + "|\n")

        if to_file:
            output_location.close()
        else:
            print(output_location.getvalue())
    else:
        output_location = output
        if output_location is None:
            output_location = StringIO()

        df.to_csv(output_location, index=False)

        if not output:
            print(output_location.getvalue())


@app.command("list")
def list_queries():
    """List available queries and plugins."""
    available_queries, available_args = _get_available_queries()
    complex_queries = _get_available_complex_queries()
    all_queries = available_queries + complex_queries

    for query_name in all_queries:
        print(f"query: {query_name}")
        if query_name in available_args:
            for arg_name in available_args[query_name]:
                print(f"      arg: {arg_name}")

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
def graph():
    """Generate graphs."""
    print("Not implemented")


def create_app() -> typer.Typer:
    """Create fully configured CLI app with plugins registered."""
    plugins = discover_plugins()
    for plugin in plugins:
        if plugin.typer_app:
            app.add_typer(plugin.typer_app)
    return app


def main():
    """Main CLI entry point."""
    load_dotenv()
    create_app()()


if __name__ == "__main__":
    main()
