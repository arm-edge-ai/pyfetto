# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import io
import os
import subprocess
import sys
import tempfile
from warnings import warn

import pyfetto.perfetto_parser.databank_of_queries as databank_of_queries

import pandas as pd

TRACE_PROCESSOR_SHELL = os.environ.get("TRACE_PROCESSOR_SHELL", None)
VERBOSE = os.environ.get("PYFETTO_VERBOSE", None) == "1"
NON_STRICT = os.environ.get("PYFETTO_NON_STRICT", None) == "1"


def _filter_out_non_ascii_bytes(b):
    return bytes([x for x in b if x < 0x80])


def _may_contain_json(encoded: bytes) -> bool:
    # For now, let's assume we need only scan through when ,"json" is somewhere
    # in the line, because perfetto records tend to store the value type
    # somewhere.  (For example, in the 'args' table, the final entry is
    # value_type, which may be "json"
    return b',"json"' in encoded


def _quote_json(b: bytes) -> bytes:
    """
    This function takes a bytes object, and returns a new bytes object where
    every double-quote between ,"[ or ,"{ and the corresponding closing ] or }
    have been replaced with two double-quotes.
    """
    COMMA = ord(",")
    DQUOTE = ord('"')
    LBRACE = ord("{")
    RBRACE = ord("}")
    LBRACKET = ord("[")
    RBRACKET = ord("]")

    OPPOSITE = {LBRACE: RBRACE, LBRACKET: RBRACKET}

    new_b = []

    idx = 0

    in_json = False

    # this tracks how 'nested' we are
    nest_level = 0
    # these are set during in_json=True to indicate which token increases or
    # decreases the nest level
    inc_nest_level_token = None
    dec_nest_level_token = None

    while idx < len(b):
        if in_json:
            if b[idx] == dec_nest_level_token:
                nest_level -= 1
                if nest_level == 0:
                    in_json = False
                    inc_nest_level_token = None
                    dec_nest_level_token = None
            elif b[idx] == inc_nest_level_token:
                nest_level += 1
            elif b[idx] == DQUOTE:
                # Duplicating the double-quote.
                new_b.append(b[idx])

            new_b.append(b[idx])

        else:
            # Searching for the magical three token sequence that may indicate we're entering JSON.
            if (
                b[idx] == COMMA
                and b[idx + 1] == DQUOTE
                and (b[idx + 2] == LBRACE or b[idx + 2] == LBRACKET)
            ):
                in_json = True
                nest_level = 1
                inc_nest_level_token = b[idx + 2]
                dec_nest_level_token = OPPOSITE[inc_nest_level_token]

                # Skip past this ,"{ or ,"[ so we don't duplicate the initial double quote.
                new_b.append(b[idx])
                new_b.append(b[idx + 1])
                new_b.append(b[idx + 2])
                idx += 2
            else:
                new_b.append(b[idx])

        idx += 1

    return bytes(new_b)


def get_trace_processor_shell_binary_command():
    binary_in_path = (
        subprocess.run(
            ["which", "trace_processor_shell"], stdout=subprocess.DEVNULL
        ).returncode
        == 0
    )

    binary = None

    if TRACE_PROCESSOR_SHELL is not None:
        binary = TRACE_PROCESSOR_SHELL
    elif binary_in_path:
        binary = "trace_processor_shell"
    else:
        raise RuntimeError(
            "Please point $TRACE_PROCESSOR_SHELL to your trace_processor_shell, "
            "or add it to your PATH!"
        )

    return binary


def run_query_string(trace_filename: str, query_string: str) -> pd.DataFrame:
    """Run a query on a perfetto trace and return it as a pandas DataFrame

    :trace_filename: The path to the perfetto trace on the filesystem
    :query_string:   A valid SQL query for perfetto

    For example:

    query = "SELECT pid, tid, thread.name AS thread_name, process.name AS process_name FROM thread LEFT JOIN process USING(upid)"
    pyfetto.run_query_string("my_trace.pftrace", query)
    """

    binary = get_trace_processor_shell_binary_command()

    with tempfile.TemporaryDirectory() as tempdir:
        query_fname = f"{tempdir}/query"
        with open(query_fname, "w") as fh:
            fh.write(query_string)

        cmd = [binary, "-q", query_fname, trace_filename]

        try:
            proc_trace_res = subprocess.run(
                cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as e:
            warn(e.stderr.decode("utf-8"))
            raise

        stdout = proc_trace_res.stdout
        stderr = proc_trace_res.stderr

        if len(stdout) == 0:
            raise RuntimeError("trace_processor_shell returned no output?")

        if VERBOSE:
            sys.stderr.write(stderr.decode("utf-8"))
            sys.stderr.flush()

        on_bad_lines = "error"
        if NON_STRICT:
            on_bad_lines = "warn"
            stdout = _filter_out_non_ascii_bytes(stdout)

        if _may_contain_json(stdout):
            stdout = _quote_json(stdout)

        try:
            df = pd.read_csv(
                io.BytesIO(stdout),
                sep=",",
                quotechar='"',
                on_bad_lines=on_bad_lines,
            )
        except pd.errors.ParserError as exc:
            print("ERROR: Pandas returned ParserError, dumping to .bad_data")
            with open(".bad_data", "wb") as fh:
                fh.write(stdout)
            raise exc

        return df


def run_query(trace_filename, query_name):
    query_string = databank_of_queries.queries.get(query_name, None)

    if query_string is None:
        raise RuntimeError("No query found with name '{}'".format(query_name))

    return run_query_string(trace_filename, query_string)


def run_query_with_args(trace_filename, query_name, **kwargs):
    query = databank_of_queries.queries.get(query_name, None)

    if query is None:
        raise RuntimeError("No query found with name '{}'".format(query_name))

    expanded_query = query.format(**kwargs)

    return run_query_string(trace_filename, expanded_query)
