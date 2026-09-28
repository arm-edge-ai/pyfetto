"""Exercise gallery output validation without traces or external services."""

from pathlib import Path

from PIL import Image
import pytest

from tests.graph_output import validated_graph_output


def _png(path: Path, colour: str = "red") -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), colour).save(path)
    return path.read_bytes()


def test_complete_case_replaces_only_its_declared_gallery_images(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "gallery"
    old = _png(destination / "first.png")
    unrelated = _png(destination / "unselected.png")
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=["first.png", "second.png"],
    ) as output:
        first = _png(output / "first.png", "blue")
        second = _png(output / "second.png", "green")
        assert (destination / "first.png").read_bytes() == old

    assert (destination / "first.png").read_bytes() == first
    assert (destination / "second.png").read_bytes() == second
    assert (destination / "unselected.png").read_bytes() == unrelated


@pytest.mark.parametrize("missing", [["first.png"], ["first.png", "second.png"]])
def test_missing_current_images_cannot_reuse_the_previous_gallery(
    tmp_path: Path, missing: list[str]
) -> None:
    destination = tmp_path / "gallery"
    old = {name: _png(destination / name) for name in ["first.png", "second.png"]}
    with pytest.raises(AssertionError, match="missing="):
        with validated_graph_output(
            destination=destination,
            staging_dir=tmp_path / "rendered",
            expected_names=list(old),
        ) as output:
            for name in old.keys() - set(missing):
                _png(output / name, "blue")

    assert {name: (destination / name).read_bytes() for name in old} == old


@pytest.mark.parametrize(
    "failure", [RuntimeError("Render failed"), pytest.skip.Exception("No fixture")]
)
def test_render_failure_or_skip_does_not_publish_partial_images(
    tmp_path: Path, failure: BaseException
) -> None:
    destination = tmp_path / "gallery"
    old = _png(destination / "first.png")
    with pytest.raises(type(failure)):
        with validated_graph_output(
            destination=destination,
            staging_dir=tmp_path / "rendered",
            expected_names=["first.png"],
        ) as output:
            _png(output / "first.png", "blue")
            raise failure

    assert (destination / "first.png").read_bytes() == old
    assert (tmp_path / "rendered" / "first.png").exists()


@pytest.mark.parametrize(
    "invalid", ["extra", "corrupt", "disguised", "symlink", "directory"]
)
def test_invalid_output_never_partially_updates_the_gallery(
    tmp_path: Path, invalid: str
) -> None:
    destination = tmp_path / "gallery"
    old = {name: _png(destination / name) for name in ["first.png", "second.png"]}
    with pytest.raises((AssertionError, OSError)):
        with validated_graph_output(
            destination=destination,
            staging_dir=tmp_path / "rendered",
            expected_names=list(old),
        ) as output:
            _png(output / "first.png", "blue")
            second = output / "second.png"
            if invalid == "extra":
                _png(second)
                _png(output / "extra.png")
            elif invalid == "corrupt":
                second.write_bytes(_png(second)[:50])
            elif invalid == "disguised":
                Image.new("RGB", (4, 4)).save(second, format="GIF")
            elif invalid == "symlink":
                second.symlink_to(destination / "second.png")
            else:
                second.mkdir()

    if invalid == "corrupt":
        with Image.open(tmp_path / "rendered" / "second.png") as image:
            assert image.format == "PNG"
    assert {name: (destination / name).read_bytes() for name in old} == old


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["same.png", "same.png"],
        ["../outside.png"],
        ["/outside.png"],
        ["nested/name.png"],
        ["nested\\name.png"],
        ["wrong.jpg"],
    ],
)
def test_invalid_expectations_are_rejected_before_rendering(
    tmp_path: Path, names: list[str]
) -> None:
    with pytest.raises(ValueError):
        with validated_graph_output(
            destination=tmp_path / "gallery",
            staging_dir=tmp_path / "rendered",
            expected_names=names,
        ):
            pytest.fail("Invalid expectations must not reach the renderer")
    assert not (tmp_path / "rendered").exists()


def test_reused_staging_directory_is_rejected_before_rendering(tmp_path: Path) -> None:
    staging = tmp_path / "rendered"
    old = _png(staging / "first.png")
    with pytest.raises(FileExistsError):
        with validated_graph_output(
            destination=tmp_path / "gallery",
            staging_dir=staging,
            expected_names=["first.png"],
        ):
            pytest.fail("Stale output must not reach the renderer")
    assert (staging / "first.png").read_bytes() == old
    assert not (tmp_path / "gallery").exists()
