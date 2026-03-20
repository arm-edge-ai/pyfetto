# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandas as pd
import pytest

from pyfetto.graphs.censor import (
    censor_thread_df,
    censor_thread_str,
    clean_rules,
    validate_rules,
)


def _make_rule(search, substitute, whole=False):
    return {
        "thread_search_string": search,
        "substitute_string": substitute,
        "substitute_whole_string": whole,
    }


# -- validate_rules ----------------------------------------------------------


class TestValidateRules:
    def test_valid_single_rule(self):
        rules = [_make_rule("secret", "REDACTED")]
        assert validate_rules(rules) is True

    def test_valid_multiple_rules(self):
        rules = [
            _make_rule("secret", "REDACTED"),
            _make_rule("internal", "HIDDEN", whole=True),
        ]
        assert validate_rules(rules) is True

    def test_empty_list(self):
        assert validate_rules([]) is True

    def test_missing_key(self):
        rules = [{"thread_search_string": "x", "substitute_string": "y"}]
        assert validate_rules(rules) is False

    def test_extra_key(self):
        rule = _make_rule("secret", "REDACTED")
        rule["extra_key"] = "unexpected"
        assert validate_rules([rule]) is False

    def test_mixed_valid_and_invalid(self):
        rules = [
            _make_rule("secret", "REDACTED"),
            {"thread_search_string": "x"},
        ]
        assert validate_rules(rules) is False


# -- clean_rules -------------------------------------------------------------


class TestCleanRules:
    def test_all_valid(self):
        rules = [_make_rule("a", "b"), _make_rule("c", "d")]
        assert clean_rules(rules) == rules

    def test_filters_invalid(self):
        valid = _make_rule("a", "b")
        invalid = {"thread_search_string": "x"}
        assert clean_rules([valid, invalid]) == [valid]

    def test_all_invalid(self):
        assert clean_rules([{"bad": "rule"}]) == []

    def test_empty_list(self):
        assert clean_rules([]) == []

    def test_extra_key_filtered(self):
        rule = _make_rule("a", "b")
        rule["extra"] = True
        assert clean_rules([rule]) == []


# -- censor_thread_str -------------------------------------------------------


class TestCensorThreadStr:
    def test_partial_substitution(self):
        rules = [_make_rule("Secret", "REDACTED")]
        assert (
            censor_thread_str("com.app:SecretThread", rules) == "com.app:REDACTEDThread"
        )

    def test_whole_string_substitution(self):
        rules = [_make_rule("Secret", "REDACTED", whole=True)]
        assert censor_thread_str("com.app:SecretThread", rules) == "REDACTED"

    def test_no_match(self):
        rules = [_make_rule("Missing", "REDACTED")]
        assert (
            censor_thread_str("com.app:NormalThread", rules) == "com.app:NormalThread"
        )

    def test_multiple_rules_applied_in_order(self):
        rules = [
            _make_rule("com.app", "com.public"),
            _make_rule("Secret", "REDACTED"),
        ]
        result = censor_thread_str("com.app:SecretThread", rules)
        assert result == "com.public:REDACTEDThread"

    def test_whole_string_stops_further_partial_matches(self):
        rules = [
            _make_rule("Secret", "CLEAN", whole=True),
            _make_rule("CLEAN", "DOUBLE"),
        ]
        # First rule replaces entire string with "CLEAN",
        # second rule partially matches "CLEAN" and replaces it.
        result = censor_thread_str("com.app:SecretThread", rules)
        assert result == "DOUBLE"

    def test_empty_rules(self):
        assert censor_thread_str("unchanged", []) == "unchanged"


# -- censor_thread_df --------------------------------------------------------


class TestCensorThreadDf:
    @pytest.fixture()
    def thread_df(self):
        return pd.DataFrame(
            {"Thread": ["com.app:SecretThread", "com.app:PublicThread", "other:Worker"]}
        )

    def test_partial_substitution(self, thread_df):
        rules = [_make_rule("Secret", "REDACTED")]
        result = censor_thread_df(thread_df, "Thread", rules)
        assert result["Thread"].tolist() == [
            "com.app:REDACTEDThread",
            "com.app:PublicThread",
            "other:Worker",
        ]

    def test_whole_string_substitution(self, thread_df):
        rules = [_make_rule("Secret", "REDACTED", whole=True)]
        result = censor_thread_df(thread_df, "Thread", rules)
        assert result["Thread"].tolist() == [
            "REDACTED",
            "com.app:PublicThread",
            "other:Worker",
        ]

    def test_missing_column_returns_unchanged(self, thread_df):
        rules = [_make_rule("Secret", "REDACTED")]
        result = censor_thread_df(thread_df, "NonExistent", rules)
        pd.testing.assert_frame_equal(result, thread_df)

    def test_multiple_rows_match(self):
        df = pd.DataFrame({"Thread": ["com.app:A", "com.app:B", "org.other:C"]})
        rules = [_make_rule("com.app", "HIDDEN", whole=True)]
        result = censor_thread_df(df, "Thread", rules)
        assert result["Thread"].tolist() == ["HIDDEN", "HIDDEN", "org.other:C"]

    def test_empty_rules(self, thread_df):
        result = censor_thread_df(thread_df.copy(), "Thread", [])
        pd.testing.assert_frame_equal(result, thread_df)
