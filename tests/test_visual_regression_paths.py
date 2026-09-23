"""Keep visual generation and comparison within the configured output tree."""

from pathlib import Path
import shlex
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from tests import test_graphs as rendering
from tests import test_visual_regression as comparison


BRANCH = "feature_example"


@pytest.fixture(autouse=True)
def isolated_output_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use synthetic branch names and forbid any external review."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rendering, "_get_branch_name", lambda: BRANCH)
    monkeypatch.setattr(comparison, "_get_branch_name", lambda: BRANCH)
    monkeypatch.setattr(
        comparison,
        "review_with_openai",
        Mock(side_effect=AssertionError("No AI calls")),
    )
    monkeypatch.setattr(
        comparison, "get_git_diff", Mock(side_effect=AssertionError("No Git calls"))
    )


def _config(root: Path) -> Mock:
    config = Mock(spec=pytest.Config)
    config.getoption.side_effect = {"--graph-output-dir": str(root)}.__getitem__
    return config


def _png(path: Path, colour: str = "red") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), colour).save(path)


@pytest.mark.parametrize("location", ["default", "relative", "absolute"])
def test_rendering_and_diff_use_the_same_complete_output_tree(
    tmp_path: Path, location: str
) -> None:
    root = (
        Path("tests/graph_output")
        if location == "default"
        else Path("custom graphs")
        if location == "relative"
        else tmp_path / "absolute graphs"
    )
    config = _config(root)
    output_root = comparison.graph_output_root.__wrapped__(config)
    generated = rendering.graph_output_dir.__wrapped__(SimpleNamespace(config=config))
    assert output_root == root and generated == root / BRANCH
    _png(root / "main" / "nested" / "example.png")
    _png(generated / "nested" / "example.png", colour="blue")

    baseline = comparison.baseline_dir.__wrapped__(output_root)
    branch = comparison.branch_dir.__wrapped__(output_root)
    report = comparison.diff_report.__wrapped__(baseline, branch, output_root)

    assert baseline == root / "main" and branch == generated
    assert not report.errors and not report.matched and len(report.changed) == 1
    assert report.changed[0].pair.baseline == baseline / "nested" / "example.png"
    assert report.changed[0].pair.branch == generated / "nested" / "example.png"
    assert report.changed[0].diff_image == root / "diffs" / "nested" / "example.png"
    assert report.changed[0].diff_image.is_file()
    if location != "default":
        assert not Path("tests/graph_output").exists()


@pytest.mark.parametrize("missing", ["main", BRANCH])
def test_custom_root_never_falls_back_to_existing_default_images(missing: str) -> None:
    for branch in ("main", BRANCH):
        _png(Path("tests/graph_output") / branch / "example.png")
    root = Path("chosen graphs")
    other = BRANCH if missing == "main" else "main"
    _png(root / other / "example.png")
    output_root = comparison.graph_output_root.__wrapped__(_config(root))
    fixture = comparison.baseline_dir if missing == "main" else comparison.branch_dir

    with pytest.raises(pytest.skip.Exception) as skipped:
        fixture.__wrapped__(output_root)

    message = str(skipped.value)
    assert str(root / missing) in message
    if missing == "main":
        assert f"--graph-output-dir {shlex.quote(str(root))}" in message


def test_main_branch_still_skips_and_hints_at_the_configured_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path("chosen graphs")
    monkeypatch.setattr(comparison, "_get_branch_name", lambda: "main")
    with pytest.raises(pytest.skip.Exception, match="nothing to diff") as skipped:
        comparison.branch_dir.__wrapped__(root)
    assert f"--graph-output-dir {shlex.quote(str(root))}" in str(skipped.value)


def test_unmatched_images_keep_the_existing_warning_and_report() -> None:
    root = Path("chosen graphs")
    _png(root / "main" / "old.png")
    _png(root / BRANCH / "new.png")
    baseline = comparison.baseline_dir.__wrapped__(root)
    branch = comparison.branch_dir.__wrapped__(root)

    with pytest.warns(UserWarning, match="No matching image pairs") as warnings:
        report = comparison.diff_report.__wrapped__(baseline, branch, root)

    assert f"--graph-output-dir {shlex.quote(str(root))}" in str(warnings[0].message)
    assert report.baseline_only == ["old.png"] and report.branch_only == ["new.png"]
    assert not report.matched and not report.changed and not report.errors
    comparison.test_no_comparison_errors(report)
    comparison.test_all_diffs_explained(report)
    assert (root / "diffs").is_dir()
