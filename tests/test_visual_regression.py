# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Visual regression diff tests.

Compares graph PNGs from the current branch against the main baseline.
Uses a two-pass approach: deterministic image diff, then OpenAI vision
review for any changed images.

Usage:
    uv run pytest --run-visual-diff

Requires:
    - tests/graph_output/main/ baseline (run visual tests on main first)
    - OPENAI_API_KEY in .env or environment (skipped if not set)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.visual_diff import (
    discover_image_pairs,
    format_report,
    get_git_diff,
    review_with_openai,
    run_deterministic_diff,
)

pytestmark = pytest.mark.visual_diff

GRAPH_OUTPUT = Path("tests/graph_output")
BASELINE_DIR = GRAPH_OUTPUT / "main"


def _get_branch_name() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip().replace("/", "_")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


@pytest.fixture(scope="session")
def branch_dir():
    """Resolve the branch output directory. Skip if no PNGs exist."""
    branch = _get_branch_name()
    path = GRAPH_OUTPUT / branch
    if not path.exists() or not any(path.rglob("*.png")):
        pytest.skip(
            f"No branch output at {path} -- visual tests may not have generated PNGs"
        )
    return path


@pytest.fixture(scope="session")
def baseline_dir():
    """Resolve baseline directory. Skip if not present."""
    if not BASELINE_DIR.exists() or not any(BASELINE_DIR.rglob("*.png")):
        pytest.skip(
            f"No baseline at {BASELINE_DIR} -- run 'uv run pytest --run-visual' on main first"
        )
    return BASELINE_DIR


@pytest.fixture(scope="session")
def diff_report(baseline_dir, branch_dir):
    """Run deterministic comparison and return the report."""
    pairs, baseline_only, branch_only = discover_image_pairs(baseline_dir, branch_dir)
    diff_output = GRAPH_OUTPUT / "diffs"
    diff_output.mkdir(parents=True, exist_ok=True)
    report = run_deterministic_diff(pairs, tol=2.0, diff_output_dir=diff_output)
    report.baseline_only = baseline_only
    report.branch_only = branch_only
    return report


def test_no_comparison_errors(diff_report):
    """No images should fail to compare (e.g. size mismatch)."""
    assert not diff_report.errors, (
        f"{len(diff_report.errors)} comparison errors:\n"
        + "\n".join(f"  {p.relative_path}: {e}" for p, e in diff_report.errors)
    )


def test_all_diffs_explained(diff_report):
    """All changed images must be explained by the code diff."""
    if not diff_report.changed:
        return  # No diffs, nothing to review

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set -- skipping AI review")

    git_diff = get_git_diff(None)
    model = os.environ.get("OPENAI_MODEL", "gpt-5.1")
    results = review_with_openai(diff_report.changed, git_diff, model)

    report_text = format_report(diff_report, results, no_ai=False)

    unexplained = [r for r in results if r.verdict == "UNEXPLAINED"]
    assert not unexplained, (
        f"{len(unexplained)}/{len(results)} diffs unexplained:\n{report_text}"
    )
