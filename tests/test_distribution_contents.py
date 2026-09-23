"""Validate pre-built release archives without rebuilding during pytest."""

from email.parser import BytesParser
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
import zipfile

import pytest


ALLOWED_SDIST_ROOTS = {
    "LICENSE",
    "MANIFEST.in",
    "PKG-INFO",
    "README.md",
    "pyfetto",
    "pyfetto.egg-info",
    "pyproject.toml",
    "setup.cfg",
}
FORBIDDEN_PARTS = {".ci", "plugins", "tests"}


@pytest.fixture(scope="module")
def distributions(request: pytest.FixtureRequest) -> tuple[Path, Path]:
    distribution_dir_option = request.config.getoption("--distribution-dir")
    if distribution_dir_option is None:
        pytest.skip("requires pre-built archives via --distribution-dir")

    distribution_dir = Path(distribution_dir_option).resolve()
    wheels = sorted(distribution_dir.glob("pyfetto-*.whl"))
    sdists = sorted(distribution_dir.glob("pyfetto-*.tar.gz"))
    assert len(wheels) == 1, f"expected one wheel in {distribution_dir}: {wheels}"
    assert len(sdists) == 1, f"expected one sdist in {distribution_dir}: {sdists}"
    return wheels[0], sdists[0]


def _assert_safe_package_paths(paths: set[PurePosixPath]) -> None:
    for path in paths:
        assert not path.is_absolute(), f"absolute archive member: {path}"
        assert ".." not in path.parts, f"parent traversal archive member: {path}"
        assert "\\" not in str(path) and ":" not in str(path), (
            f"non-portable archive member: {path}"
        )
        assert FORBIDDEN_PARTS.isdisjoint(path.parts), (
            f"optional or test payload in release archive: {path}"
        )
        assert not any(
            part == ".env" or part.startswith(".env.") for part in path.parts
        ), f"dotenv payload in release archive: {path}"


def _wheel_paths(wheel: Path) -> set[PurePosixPath]:
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            kind = stat.S_IFMT(member.external_attr >> 16)
            assert kind in {0, stat.S_IFREG, stat.S_IFDIR}, (
                f"unsupported wheel entry: {member.filename}"
            )
        paths = {PurePosixPath(name) for name in archive.namelist()}
    _assert_safe_package_paths(paths)
    metadata_path = _wheel_metadata_path(paths)
    roots = {path.parts[0] for path in paths if path.parts}
    assert roots == {"pyfetto", metadata_path.parts[0]}, (
        f"unexpected wheel roots: {roots}"
    )
    return paths


def _wheel_metadata_path(paths: set[PurePosixPath]) -> PurePosixPath:
    metadata_paths = [
        path
        for path in paths
        if len(path.parts) == 2
        and path.parts[0].endswith(".dist-info")
        and path.name == "METADATA"
    ]
    assert len(metadata_paths) == 1, "expected one wheel metadata entry"
    return metadata_paths[0]


def _sdist_paths(sdist: Path) -> set[PurePosixPath]:
    with tarfile.open(sdist, mode="r:gz") as archive:
        entries = archive.getmembers()
        for entry in entries:
            assert entry.isfile() or entry.isdir(), (
                f"unsupported sdist entry: {entry.name}"
            )
        members = {PurePosixPath(member.name) for member in entries}

    _assert_safe_package_paths(members)
    roots = {path.parts[0] for path in members if path.parts}
    assert len(roots) == 1, f"expected one sdist root: {roots}"
    return {PurePosixPath(*path.parts[1:]) for path in members if len(path.parts) > 1}


def test_release_archives_contain_only_package_payload(distributions):
    wheel, sdist = distributions
    wheel_paths = _wheel_paths(wheel)
    sdist_paths = _sdist_paths(sdist)

    _assert_safe_package_paths(wheel_paths)
    _assert_safe_package_paths(sdist_paths)

    sdist_roots = {path.parts[0] for path in sdist_paths if path.parts}
    assert "pyfetto" in sdist_roots
    assert sdist_roots <= ALLOWED_SDIST_ROOTS, (
        f"unexpected sdist roots: {sdist_roots - ALLOWED_SDIST_ROOTS}"
    )


def test_release_archives_preserve_licence_and_readme(distributions):
    wheel, sdist = distributions
    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    readme_name = project["readme"]
    assert isinstance(readme_name, str)
    expected_files = {
        name: (root / name).read_bytes() for name in ("LICENSE", readme_name)
    }

    metadata_path = _wheel_metadata_path(_wheel_paths(wheel))
    with zipfile.ZipFile(wheel) as archive:
        licence = archive.read(str(metadata_path.parent / "licenses" / "LICENSE"))
        assert licence == expected_files["LICENSE"]
        metadata = BytesParser().parsebytes(archive.read(str(metadata_path)))
    assert metadata.get_all("License-File") == ["LICENSE"]
    assert metadata["License-Expression"] == project["license"]
    assert metadata["Description-Content-Type"] == "text/markdown"
    description = metadata.get_payload(decode=True)
    assert isinstance(description, bytes)
    assert description.rstrip(b"\r\n") == expected_files[readme_name].rstrip(b"\r\n")

    _sdist_paths(sdist)
    with tarfile.open(sdist, mode="r:gz") as archive:
        archive_root = PurePosixPath(archive.getmembers()[0].name).parts[0]
        for name, expected in expected_files.items():
            stream = archive.extractfile(f"{archive_root}/{name}")
            assert stream is not None
            with stream:
                assert stream.read() == expected


def test_built_wheel_imports_from_clean_environment(distributions, tmp_path):
    wheel, _sdist = distributions
    uv = shutil.which("uv")
    assert uv is not None, "uv is required for the distribution checks"
    environment = tmp_path / "environment"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    clean_cwd = tmp_path / "clean-cwd"
    clean_cwd.mkdir()
    process_environment = {
        "PATH": os.defpath,
        "UV_NO_CONFIG": "1",
        "UV_NO_ENV_FILE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
    }

    created = subprocess.run(
        [uv, "venv", "--python", sys.executable, environment],
        cwd=clean_cwd,
        env=process_environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert created.returncode == 0, created.stdout + created.stderr
    install = subprocess.run(
        [uv, "pip", "install", "--python", python, "--no-deps", "--no-index", wheel],
        cwd=clean_cwd,
        env=process_environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    imported = subprocess.run(
        [
            python,
            "-I",
            "-c",
            "from importlib.metadata import version; from pathlib import Path; "
            "import pyfetto, sys; "
            "assert Path(pyfetto.__file__).is_relative_to(sys.prefix); "
            "assert pyfetto.__version__ == version('pyfetto'); "
            "print(version('pyfetto'))",
        ],
        cwd=clean_cwd,
        env=process_environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert imported.returncode == 0, imported.stdout + imported.stderr
    with zipfile.ZipFile(wheel) as archive:
        metadata_path = _wheel_metadata_path(
            {PurePosixPath(name) for name in archive.namelist()}
        )
        metadata = BytesParser().parsebytes(archive.read(str(metadata_path)))
    assert imported.stdout.strip() == metadata["Version"]


@pytest.mark.parametrize(
    "name",
    ["/pyfetto/module.py", "../pyfetto/module.py", "release/../module.py"],
)
def test_sdist_validates_paths_before_removing_root(tmp_path, name):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.addfile(tarfile.TarInfo(name))
    with pytest.raises(AssertionError, match="archive member"):
        _sdist_paths(archive)


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE])
def test_sdist_rejects_links_and_special_files(tmp_path, kind):
    archive = tmp_path / "unsafe.tar.gz"
    member = tarfile.TarInfo("release/pyfetto/module.py")
    member.type = kind
    member.linkname = "../outside"
    with tarfile.open(archive, "w:gz") as stream:
        stream.addfile(member)
    with pytest.raises(AssertionError, match="unsupported sdist entry"):
        _sdist_paths(archive)


@pytest.mark.parametrize(
    "name", ["../pyfetto/module.py", "C:\\module.py", "pyfetto/.env"]
)
def test_wheel_rejects_unsafe_paths(tmp_path, name):
    archive = tmp_path / "unsafe.whl"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(name, "")
    with pytest.raises(AssertionError, match="archive member|dotenv payload"):
        _wheel_paths(archive)


def test_wheel_rejects_symbolic_links(tmp_path):
    archive = tmp_path / "unsafe.whl"
    member = zipfile.ZipInfo("pyfetto/module.py")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(member, "../outside")
    with pytest.raises(AssertionError, match="unsupported wheel entry"):
        _wheel_paths(archive)


def test_wheel_rejects_extra_metadata_tree(tmp_path):
    archive = tmp_path / "extra.whl"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("pyfetto/__init__.py", "")
        stream.writestr("pyfetto-1.0.dist-info/METADATA", "Version: 1.0\n")
        stream.writestr("other-1.0.dist-info/RECORD", "")
    with pytest.raises(AssertionError, match="unexpected wheel roots"):
        _wheel_paths(archive)
