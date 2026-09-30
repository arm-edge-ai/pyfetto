"""Exercise Docker installation control flow without downloads or Linux binaries."""

from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


# Official v52.0 manifest, rolled in google/perfetto commit 937683c2affde0e6.
PROCESSORS = (
    (
        "amd64",
        "linux-amd64",
        "411402424f34f2ac1fafa819493c13827ae5a10e335d9387a483c4b696b7f6e1",
    ),
    (
        "arm64",
        "linux-arm64",
        "e52888ab9b7d4f3d2620a6f803402e60a11230536d048d0ece4f33b78dd7c368",
    ),
    (
        "armhf",
        "linux-arm",
        "e45b30a268e2a68f528cb181414383a02317b0e9ab530edb72041faf9fa60468",
    ),
)

FAKE_TOOLS = r"""
dpkg() {
    printf 'dpkg\n' >> events
    [ "$1" = --print-architecture ] || return 2
    [ "$FAILURE" != architecture ] || return 7
    printf '%s\n' "$ARCHITECTURE"
}
curl() {
    printf 'curl\n' >> events
    printf '%s\n' "$@" > curl-args
    [ "$FAILURE" != download ] || return 22
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --output) printf 'synthetic processor\n' > "$2"; shift 2 ;;
            *) shift ;;
        esac
    done
}
sha256sum() {
    printf 'sha256sum\n' >> events
    printf '%s\n' "$@" > checksum-args
    IFS= read -r checksum
    printf '%s\n' "$checksum" > checksum-input
    [ "$FAILURE" != checksum ]
}
chmod() {
    printf 'chmod\n' >> events
    printf '%s\n' "$@" > chmod-args
}
"""


def _run_installer(
    tmp_path: Path, *, architecture: str, failure: str = ""
) -> subprocess.CompletedProcess[str]:
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("Docker installation contract requires a POSIX shell")
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text(encoding="utf-8")
    instructions = dockerfile.replace("\\\n", "").splitlines()
    installers = [
        line.removeprefix("RUN ")
        for line in instructions
        if line.startswith("RUN ") and "trace_processor_shell" in line
    ]
    assert len(installers) == 1, "expected one processor installation RUN instruction"
    # Relocate only the destination; execute the actual Dockerfile shell logic.
    installer = installers[0].replace(
        "/usr/local/bin/trace_processor_shell", shlex.quote(str(tmp_path / "processor"))
    )
    return subprocess.run(
        [shell, "-c", FAKE_TOOLS + installer],
        cwd=tmp_path,
        env={"PATH": "", "ARCHITECTURE": architecture, "FAILURE": failure},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(("architecture", "artefact", "sha256"), PROCESSORS)
def test_install_selects_and_checks_processor_before_chmod(
    tmp_path: Path, architecture: str, artefact: str, sha256: str
) -> None:
    result = _run_installer(tmp_path, architecture=architecture)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "events").read_text(encoding="utf-8").splitlines() == [
        "dpkg",
        "curl",
        "sha256sum",
        "chmod",
    ]
    assert (tmp_path / "curl-args").read_text(encoding="utf-8").splitlines() == [
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--output",
        str(tmp_path / "processor"),
        "https://commondatastorage.googleapis.com/perfetto-luci-artifacts/"
        f"v52.0/{artefact}/trace_processor_shell",
    ]
    assert (tmp_path / "processor").read_text(
        encoding="utf-8"
    ) == "synthetic processor\n"
    assert (tmp_path / "checksum-args").read_text(encoding="utf-8").splitlines() == [
        "--check",
        "--strict",
    ]
    assert (tmp_path / "checksum-input").read_text(encoding="utf-8") == (
        f"{sha256}  {tmp_path / 'processor'}\n"
    )
    assert (tmp_path / "chmod-args").read_text(encoding="utf-8").splitlines() == [
        "+x",
        str(tmp_path / "processor"),
    ]


@pytest.mark.parametrize("architecture", ["i386", "ppc64el"])
def test_install_rejects_unsupported_architecture_before_download(
    tmp_path: Path, architecture: str
) -> None:
    result = _run_installer(tmp_path, architecture=architecture)

    assert result.returncode != 0
    assert "Unsupported Perfetto architecture" in result.stderr
    assert (tmp_path / "events").read_text(encoding="utf-8").splitlines() == ["dpkg"]
    assert not (tmp_path / "processor").exists()


@pytest.mark.parametrize(
    ("failure", "events"),
    [
        ("architecture", ["dpkg"]),
        ("download", ["dpkg", "curl"]),
        ("checksum", ["dpkg", "curl", "sha256sum"]),
    ],
)
def test_install_failure_stops_before_chmod(
    tmp_path: Path, failure: str, events: list[str]
) -> None:
    result = _run_installer(tmp_path, architecture="arm64", failure=failure)

    assert result.returncode != 0
    assert (tmp_path / "events").read_text(encoding="utf-8").splitlines() == events
    assert not (tmp_path / "chmod-args").exists()
