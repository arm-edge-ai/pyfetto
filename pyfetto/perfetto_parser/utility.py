# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

from typing import Any
import logging
import pandas as pd


# ---------------------- Data Transformation Operations ---------------------- #


def append_df_with_overwrite_check(
    df: pd.DataFrame,
    cols_overwrite_check: list[str],
    rows_data: list[dict[str, Any]],
    rows_msgs: list[str],
    ts_col: str = "ts_ns",
) -> pd.DataFrame:
    """
    Append `rows_data` to `df` while checking whether there is earlier data in
    the same categories as `cols_overwrite_check`. If earlier data is detected,
    the corresponding warning message in `rows_msgs` will be logged.
    """
    if len(rows_data) != len(rows_msgs):
        raise ValueError(
            f"rows_data ({len(rows_data)}) and rows_msgs ({len(rows_msgs)}) must have the same length"
        )

    if ts_col not in df.columns:
        raise ValueError(f"DataFrame must contain a '{ts_col}' column")

    missing_cols = [c for c in cols_overwrite_check if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"cols_overwrite_check columns not in DataFrame: {missing_cols}"
        )

    for data, msg in zip(rows_data, rows_msgs):
        # Check if this row is overwriting something
        query_string = f"{ts_col} <= {data[ts_col]}"
        for col in cols_overwrite_check:
            if isinstance(data[col], str):
                query_string += f"and {col} == '{data[col]}'"
            else:
                query_string += f"and {col} == {data[col]}"
        df_prev = df.query(query_string)
        if not df_prev.empty:
            logging.warning(msg)

        # If there is an exact match remove from input dataframe
        if not df_prev[df_prev[ts_col] == data[ts_col]].empty:
            query_string = f"not ({ts_col} == {data[ts_col]}"
            for col in cols_overwrite_check:
                if isinstance(data[col], str):
                    query_string += f"and {col} == '{data[col]}'"
                else:
                    query_string += f"and {col} == {data[col]}"
            query_string += ")"
            df = df.query(query_string)

    df_append = pd.DataFrame(rows_data)
    df = pd.concat([df, df_append])
    df.sort_values(by=ts_col, inplace=True)
    return df.reset_index(drop=True)


def demo_append_df_with_overwrite_check() -> None:
    """
    Short program to demonstrate how `append_df_with_overwrite_check` works.
    """

    df_original = pd.DataFrame(
        [
            {"ts_ns": 0, "cpu": 0, "val": 20},
            {"ts_ns": 1, "cpu": 1, "val": 20},
            {"ts_ns": 2, "cpu": 0, "val": 20},
        ]
    )
    print("Original DataFrame:")
    print(df_original)

    df_appended = append_df_with_overwrite_check(
        df=df_original,
        cols_overwrite_check=["cpu"],
        rows_data=[{"ts_ns": 1, "cpu": 1, "val": 10}],
        rows_msgs=["Data for CPU1 at ts_ns = 1 has been overwritten"],
    )

    print("Appended DataFrame:")
    print(df_appended)
