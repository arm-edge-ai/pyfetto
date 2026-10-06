"""Keep local plugin installations out of the core repository's Git index."""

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
        _header, path = record.split("\t", 1)
        violations.append(path)
    return violations


def test_repository_tracks_no_plugin_installation_files():
    root = Path(__file__).parents[1]
    assert plugin_content_violations(root) == []


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "plugins").mkdir()
    (tmp_path / ".gitignore").write_text("/plugins/\n", encoding="utf-8")
    (tmp_path / ".git" / "info" / "exclude").write_text("/plugins\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    assert (
        subprocess.check_output(
            ["git", "-C", str(tmp_path), "ls-files", "--", "plugins"],
            text=True,
        ).strip()
        == ""
    )
    return tmp_path


def test_ignored_installation_is_allowed(repository):
    package = repository / "plugins" / "external"
    package.mkdir()
    (package / "__init__.py").write_text("AVAILABLE_FUNCTIONS = {}\n", encoding="utf-8")
    assert plugin_content_violations(repository) == []


@pytest.mark.parametrize(
    "name",
    ["README.md", ".gitkeep", "__init__.py", "external/parser.py", "odd\tname.py"],
)
def test_force_added_plugin_entry_is_rejected(repository, name):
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
            "--add",
            "--cacheinfo",
            f"120000,{blob},plugins/README.md",
        ],
        check=True,
    )
    assert plugin_content_violations(repository) == ["plugins/README.md"]


@pytest.mark.parametrize("existing_directory", [False, True])
def test_clone_into_plugins_stays_ignored(repository, tmp_path, existing_directory):
    """A local plugin repository can be cloned without adding a core gitlink."""
    source = tmp_path / "plugin-source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "README.md").write_text("Plugin-owned documentation\n", encoding="utf-8")
    package = source / "example_adapter"
    package.mkdir()
    (package / "__init__.py").write_text("AVAILABLE_FUNCTIONS = {}\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test Author",
            "-c",
            "user.email=author@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "test: create plugin fixture",
        ],
        check=True,
    )
    checkout = tmp_path / "core-checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    shutil.copyfile(repository / ".gitignore", checkout / ".gitignore")
    destination = checkout / "plugins"
    if existing_directory:
        destination.mkdir()
    subprocess.run(
        ["git", "clone", "-q", "--no-hardlinks", str(source), str(destination)],
        check=True,
    )
    assert (destination / "README.md").read_bytes() == (
        source / "README.md"
    ).read_bytes()
    assert (destination / "example_adapter" / "__init__.py").is_file()
    subprocess.run(["git", "-C", str(checkout), "add", "."], check=True)
    assert plugin_content_violations(checkout) == []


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
