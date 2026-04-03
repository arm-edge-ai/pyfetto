# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be found in the LICENSE file.

import logging
from typing import TypedDict
import pandas as pd


class ThreadCensorRule(TypedDict):
    substitute_string: str
    substitute_whole_string: bool
    thread_search_string: str


REQUIRED_RULE_KEYS = [
    "substitute_string",
    "substitute_whole_string",
    "thread_search_string",
]


def validate_rules(rules: list[ThreadCensorRule]) -> bool:
    """
    Validate that the |rules| given contains all required information.
    Returns a bool indicating whether lists are all valid.
    """
    for rule in rules:
        rule_keys = [key for key in rule.keys()]
        rule_keys.sort()
        if REQUIRED_RULE_KEYS != rule_keys:
            return False
    return True


def clean_rules(rules: list[ThreadCensorRule]) -> list[ThreadCensorRule]:
    """
    Filter out invalid rules within |rules|. Returns list with valid rules.
    """
    cleaned_rules = []
    for rule in rules:
        rule_keys = [key for key in rule.keys()]
        rule_keys.sort()
        if REQUIRED_RULE_KEYS == rule_keys:
            cleaned_rules.append(rule)
    return cleaned_rules


def censor_thread_str(thread_str: str, rules: list[ThreadCensorRule]) -> str:
    """
    Censors an individual |thread_str| with |rules|. Returns censored string.
    """
    for rule in rules:
        if rule["thread_search_string"] in thread_str:
            if rule["substitute_whole_string"]:
                thread_str = rule["substitute_string"]
            else:
                thread_str = thread_str.replace(
                    rule["thread_search_string"], rule["substitute_string"]
                )
    return thread_str


def censor_thread_df(
    thread_df: pd.DataFrame, thread_column: str, rules: list[ThreadCensorRule]
) -> pd.DataFrame:
    """
    Censors the |thread_column| within |thread_df| with |rules|. Returns censored dataframe.
    """
    # Check if thread_df contains specified column
    if thread_column not in thread_df.columns:
        logging.warning(
            f'Provided thread_df does not contain a "{thread_column}" column'
        )
        return thread_df

    # Apply rules
    for rule in rules:
        pat = rule["thread_search_string"]
        sub = rule["substitute_string"]
        if rule["substitute_whole_string"]:
            thread_idx = thread_df[thread_column].apply(lambda thread: pat in thread)
            thread_df.loc[thread_idx, thread_column] = sub
        else:
            thread_df.loc[:, thread_column] = thread_df[thread_column].apply(
                lambda thread: thread.replace(pat, sub)
            )

    return thread_df
