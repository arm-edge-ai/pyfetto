# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unified pyfetto CLI with plugin auto-discovery."""

import argparse
import logging
import re
import sys
from io import StringIO

from dotenv import load_dotenv
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.databank_of_queries import queries
from pyfetto.perfetto_parser.query_runner import (
    get_trace_processor,
    get_trace_processor_shell_binary_command,
    run_query,
    run_query_with_args,
)
import pyfetto.perfetto_parser.complex
from pyfetto.plugin_loader import discover_plugins

FORMATTER_REGEX = re.compile("{[^}]+}")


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


def build_base_parser():
    """Build the base argument parser with core subcommands."""
    parser = argparse.ArgumentParser(
        prog="pyfetto",
        description="Performance trace processing and visualization toolkit",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Core: query command
    query_parser = subparsers.add_parser("query", help="Run a trace query")
    query_parser.add_argument(
        "--input", "-i", required=True, help="Input perfetto trace"
    )
    query_parser.add_argument(
        "--query", "-q", required=True, help="Name of query to run"
    )
    query_parser.add_argument(
        "--args", "-a", default="", help="Arguments for parameterized queries"
    )
    query_parser.add_argument("--output", "-o", default=None, help="Output file path")
    query_parser.add_argument(
        "--confluence-table",
        "-c",
        action="store_true",
        help="Output as confluence table format",
    )

    # Core: list command
    subparsers.add_parser("list", help="List available queries and plugins")

    # Core: graph command
    subparsers.add_parser("graph", help="Generate graphs")

    return parser, subparsers


def _handle_query(args, trace_processor: TraceProcessor | None = None):
    """Handle the query subcommand.

    :args: Parsed CLI arguments for the query subcommand.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(args.input)).
    """
    available_queries, _ = _get_available_queries()
    complex_queries = _get_available_complex_queries()

    if args.query in complex_queries:
        func = pyfetto.perfetto_parser.complex.__dict__.get(args.query, None)
        if func is None:
            print(f"Complex query '{args.query}' not found")
            sys.exit(1)
        df = func(args.input, trace_processor=trace_processor)
    elif args.args:
        arg_elems = args.args.split(",")
        kwargs = {x.split("=")[0]: x.split("=")[1] for x in arg_elems}
        df = run_query_with_args(
            args.input, args.query, trace_processor=trace_processor, **kwargs
        )
    elif args.query in available_queries:
        df = run_query(args.input, args.query, trace_processor=trace_processor)
    else:
        print(f"Query '{args.query}' not found")
        sys.exit(1)

    if args.confluence_table:
        output_location = args.output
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
        output_location = args.output
        if output_location is None:
            output_location = StringIO()

        df.to_csv(output_location, index=False)

        if not args.output:
            print(output_location.getvalue())


def _handle_list(args, plugins=None):
    """Handle the list subcommand."""
    available_queries, available_args = _get_available_queries()
    complex_queries = _get_available_complex_queries()
    all_queries = available_queries + complex_queries

    for query_name in all_queries:
        print(f"query: {query_name}")
        if query_name in available_args:
            for arg_name in available_args[query_name]:
                print(f"      arg: {arg_name}")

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


def main():
    """Main CLI entry point."""
    load_dotenv()

    parser, subparsers = build_base_parser()

    # Auto-discover and register plugins
    plugins = discover_plugins()
    for plugin in plugins:
        if plugin.build_parser:
            plugin.build_parser(subparsers)

    args = parser.parse_args()

    if args.command == "query":
        trace_processor = None
        try:
            get_trace_processor_shell_binary_command()
        except RuntimeError:
            logging.info("trace_processor_shell binary not found; using Python API instead")
            trace_processor = get_trace_processor(args.input)
        _handle_query(args, trace_processor=trace_processor)
    elif args.command == "list":
        _handle_list(args, plugins)
    elif hasattr(args, "handler"):
        args.handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
