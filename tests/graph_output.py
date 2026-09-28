"""Validate fresh gallery images before replacing a previous local rendering."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
import shutil

from PIL import Image


@contextmanager
def validated_graph_output(
    *, destination: Path, staging_dir: Path, expected_names: Sequence[str]
) -> Iterator[Path]:
    """Render into a new directory and copy only a complete, readable PNG set.

    The caller declares every expected filename before rendering. Temporary
    outputs remain available for diagnosis when rendering or validation fails.
    Existing gallery files are neither evidence for this case nor removed.
    """
    expected = set(expected_names)
    if not expected or len(expected) != len(expected_names):
        raise ValueError("Expected PNG filenames must be non-empty and unique")
    if any(
        Path(name).name != name or "\\" in name or not name.endswith(".png")
        for name in expected
    ):
        raise ValueError("Expected PNG filenames must be plain filenames")

    staging_dir.mkdir(parents=True, exist_ok=False)
    yield staging_dir

    actual = {
        path.relative_to(staging_dir).as_posix() for path in staging_dir.rglob("*.png")
    }
    if actual != expected:
        raise AssertionError(
            f"Graph output mismatch: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    for name in sorted(expected):
        path = staging_dir / name
        if not path.is_file() or path.is_symlink():
            raise AssertionError(f"Not a regular PNG: {name}")
        with Image.open(path) as image:
            if image.format != "PNG":
                raise AssertionError(f"Not a PNG image: {name}")
            image.load()

    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(expected):
        shutil.copyfile(staging_dir / name, destination / name)
