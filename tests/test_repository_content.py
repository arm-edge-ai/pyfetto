"""Enforce the documentation-only plugin directory using Git's index."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def plugin_content_violations(root: Path) -> list[str]:
    """Return disallowed indexed entries, including symlinks and Git links.

    Untracked or ignored installations are deliberately not inspected. Git
    errors propagate: a missing index/repository is not a successful check.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", "plugins"],
        check=True,
        capture_output=True,
        text=True,
        # Hooks supply repository variables that otherwise override -C. Preserve
        # GIT_INDEX_FILE: partial commits can deliberately use another index.
        env={
            name: value
            for name, value in os.environ.items()
            if name not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"}
        },
    )
    violations = []
    for record in result.stdout.split("\0"):
        if not record:
            continue
        header, path = record.split("\t", 1)
        mode, _object_id, stage = header.split()
        if path != "plugins/README.md" or mode != "100644" or stage != "0":
            violations.append(path)
    return violations


def test_repository_contains_only_plugin_documentation():
    root = Path(__file__).parents[1]
    assert plugin_content_violations(root) == []
    tracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--", "plugins/README.md"], text=True
    )
    assert tracked.strip() == "plugins/README.md"


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "plugins").mkdir()
    (tmp_path / ".gitignore").write_text(
        "!/plugins/\n/plugins/*\n!/plugins/README.md\n", encoding="utf-8"
    )
    (tmp_path / ".git" / "info" / "exclude").write_text("/plugins\n", encoding="utf-8")
    (tmp_path / "plugins" / "README.md").write_text("Contract\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    assert (
        subprocess.check_output(
            ["git", "-C", str(tmp_path), "ls-files", "--", "plugins/README.md"],
            text=True,
        ).strip()
        == "plugins/README.md"
    )
    return tmp_path


def test_documentation_and_ignored_installation_are_allowed(repository):
    package = repository / "plugins" / "external"
    package.mkdir()
    (package / "__init__.py").write_text("AVAILABLE_FUNCTIONS = {}\n", encoding="utf-8")
    assert plugin_content_violations(repository) == []


@pytest.mark.parametrize("name", ["__init__.py", "external/parser.py", "odd\tname.py"])
def test_force_added_implementation_is_rejected(repository, name):
    source = repository / "plugins" / name
    source.parent.mkdir(exist_ok=True)
    source.write_text("pass\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "-f", str(source)], check=True)
    assert plugin_content_violations(repository) == [f"plugins/{name}"]


@pytest.mark.parametrize("path", ["plugins/external", "plugins/README.md", "plugins"])
def test_git_link_is_rejected(repository, path):
    # update-index accepts a gitlink OID without fetching a submodule or creating a commit.
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "update-index",
            "--force-remove",
            "plugins/README.md",
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{'1' * 40},{path}",
        ],
        check=True,
    )
    assert plugin_content_violations(repository) == [path]


def test_symlink_readme_is_rejected(repository):
    blob = subprocess.run(
        ["git", "-C", str(repository), "hash-object", "-w", "--stdin"],
        input="external/README.md",
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "update-index",
            "--cacheinfo",
            f"120000,{blob},plugins/README.md",
        ],
        check=True,
    )
    assert plugin_content_violations(repository) == ["plugins/README.md"]


def test_explicit_staged_index_is_preserved(repository, monkeypatch):
    alternate = repository / ".git" / "alternate-index"
    shutil.copyfile(repository / ".git" / "index", alternate)
    monkeypatch.setenv("GIT_INDEX_FILE", str(alternate))
    implementation = repository / "plugins" / "implementation.py"
    implementation.write_text("pass\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repository), "add", "-f", str(implementation)], check=True
    )
    assert plugin_content_violations(repository) == ["plugins/implementation.py"]
    monkeypatch.delenv("GIT_INDEX_FILE")
    assert plugin_content_violations(repository) == []


def test_git_failure_is_not_a_pass(tmp_path, monkeypatch):
    root = Path(__file__).parents[1]
    git_dir = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--absolute-git-dir"], text=True
    ).strip()
    monkeypatch.setenv("GIT_DIR", git_dir)
    monkeypatch.setenv("GIT_WORK_TREE", str(root))
    with pytest.raises(subprocess.CalledProcessError):
        plugin_content_violations(tmp_path)
