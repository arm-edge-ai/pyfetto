# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unit tests for tests/visual_diff.py."""

from __future__ import annotations

from pathlib import Path
import ssl
from unittest.mock import MagicMock, patch

import certifi
import httpx
from PIL import Image
import pytest

from tests.visual_diff import (
    ChangedImage,
    DiffReport,
    ImagePair,
    ReviewResult,
    _create_openai_client,
    _parse_verdict,
    discover_image_pairs,
    format_report,
    main,
    review_with_openai,
    run_deterministic_diff,
)


# Helpers


def _create_png(path: Path, color: tuple = (255, 0, 0), size: tuple = (100, 100)):
    """Create a solid-color PNG at the given path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    img.save(path)


# discover_image_pairs


class TestDiscoverImagePairs:
    def test_matching_pairs(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "freq_idle" / "a.png")
        _create_png(baseline / "freq_idle" / "b.png")
        _create_png(branch / "freq_idle" / "a.png")
        _create_png(branch / "freq_idle" / "b.png")

        pairs, bl_only, br_only = discover_image_pairs(baseline, branch)
        assert len(pairs) == 2
        assert bl_only == []
        assert br_only == []

    def test_baseline_only(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png")
        _create_png(baseline / "b.png")
        _create_png(branch / "a.png")
        branch.mkdir(parents=True, exist_ok=True)

        pairs, bl_only, br_only = discover_image_pairs(baseline, branch)
        assert len(pairs) == 1
        assert bl_only == ["b.png"]
        assert br_only == []

    def test_branch_only(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png")
        _create_png(branch / "a.png")
        _create_png(branch / "new.png")

        pairs, bl_only, br_only = discover_image_pairs(baseline, branch)
        assert len(pairs) == 1
        assert bl_only == []
        assert br_only == ["new.png"]

    def test_empty_directories(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        baseline.mkdir()
        branch.mkdir()

        pairs, bl_only, br_only = discover_image_pairs(baseline, branch)
        assert pairs == []
        assert bl_only == []
        assert br_only == []

    def test_nested_structure(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "cat1" / "sub" / "img.png")
        _create_png(branch / "cat1" / "sub" / "img.png")

        pairs, _, _ = discover_image_pairs(baseline, branch)
        assert len(pairs) == 1
        assert pairs[0].relative_path == "cat1/sub/img.png"


# run_deterministic_diff


class TestRunDeterministicDiff:
    def test_identical_images_match(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png", color=(128, 128, 128))
        _create_png(branch / "a.png", color=(128, 128, 128))

        pairs = [ImagePair("a.png", baseline / "a.png", branch / "a.png")]
        report = run_deterministic_diff(pairs, tol=0, diff_output_dir=None)
        assert len(report.matched) == 1
        assert len(report.changed) == 0

    def test_different_images_detected(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png", color=(255, 0, 0))
        _create_png(branch / "a.png", color=(0, 0, 255))

        pairs = [ImagePair("a.png", baseline / "a.png", branch / "a.png")]
        report = run_deterministic_diff(pairs, tol=0, diff_output_dir=None)
        assert len(report.matched) == 0
        assert len(report.changed) == 1
        assert report.changed[0].rms > 0

    def test_diff_images_saved(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        diff_dir = tmp_path / "diffs"

        _create_png(baseline / "cat" / "a.png", color=(255, 0, 0))
        _create_png(branch / "cat" / "a.png", color=(0, 255, 0))

        pairs = [
            ImagePair("cat/a.png", baseline / "cat" / "a.png", branch / "cat" / "a.png")
        ]
        report = run_deterministic_diff(pairs, tol=0, diff_output_dir=diff_dir)
        assert len(report.changed) == 1
        assert (diff_dir / "cat" / "a.png").exists()

    def test_tolerance_allows_small_diffs(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        # Create images with a very small difference
        _create_png(baseline / "a.png", color=(128, 128, 128))
        _create_png(branch / "a.png", color=(129, 128, 128))

        pairs = [ImagePair("a.png", baseline / "a.png", branch / "a.png")]
        # High tolerance should pass
        report = run_deterministic_diff(pairs, tol=10, diff_output_dir=None)
        assert len(report.matched) == 1
        assert len(report.changed) == 0


# _parse_verdict


class TestParseVerdict:
    def test_explained(self):
        verdict, explanation = _parse_verdict(
            "VERDICT: EXPLAINED\nThe label change matches the code diff."
        )
        assert verdict == "EXPLAINED"
        assert "label change" in explanation

    def test_unexplained(self):
        verdict, explanation = _parse_verdict(
            "VERDICT: UNEXPLAINED\nThe colour shift is not in the diff."
        )
        assert verdict == "UNEXPLAINED"
        assert "colour shift" in explanation

    def test_case_insensitive(self):
        verdict, _ = _parse_verdict("Verdict: explained\nLooks fine.")
        assert verdict == "EXPLAINED"

    def test_no_verdict_line(self):
        verdict, explanation = _parse_verdict("This is a random response.")
        assert verdict == "UNEXPLAINED"
        assert "Could not parse" in explanation

    def test_explained_no_explanation(self):
        verdict, explanation = _parse_verdict("VERDICT: EXPLAINED")
        assert verdict == "EXPLAINED"
        # Falls back to the full response text
        assert "EXPLAINED" in explanation

    def test_multiline_response(self):
        verdict, explanation = _parse_verdict(
            "Looking at the images...\n"
            "VERDICT: UNEXPLAINED\n"
            "The axis scale changed but there is no code touching axis limits."
        )
        assert verdict == "UNEXPLAINED"
        assert "axis" in explanation


# format_report


class TestFormatReport:
    def test_clean_report(self):
        report = DiffReport(
            matched=[ImagePair("a.png", Path("a"), Path("b"))],
        )
        text = format_report(report, None, no_ai=False)
        assert "Matched:       1" in text
        assert "Changed:       0" in text

    def test_changed_no_ai(self):
        img = ChangedImage(
            pair=ImagePair("a.png", Path("a"), Path("b")),
            rms=5.0,
            diff_image=None,
        )
        report = DiffReport(changed=[img])
        text = format_report(report, None, no_ai=True)
        assert "FAIL" in text
        assert "no AI review" in text

    def test_changed_with_ai(self):
        img = ChangedImage(
            pair=ImagePair("a.png", Path("a"), Path("b")),
            rms=5.0,
            diff_image=None,
        )
        result = ReviewResult(img, "EXPLAINED", "Label updated per code change.")
        report = DiffReport(changed=[img])
        text = format_report(report, [result], no_ai=False)
        assert "PASS" in text
        assert "Label updated" in text

    def test_baseline_only_listed(self):
        report = DiffReport(baseline_only=["removed.png"])
        text = format_report(report, None, no_ai=False)
        assert "removed.png" in text
        assert "BASELINE ONLY" in text

    def test_branch_only_listed(self):
        report = DiffReport(branch_only=["new.png"])
        text = format_report(report, None, no_ai=False)
        assert "new.png" in text
        assert "BRANCH ONLY" in text


class TestCreateOpenaiClient:
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=True)
    @patch("openai.OpenAI")
    def test_default_endpoint_keeps_sdk_transport(self, mock_openai):
        _create_openai_client()

        mock_openai.assert_called_once_with(api_key="test-key")

    @pytest.mark.parametrize("custom_ca", [False, True])
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=True)
    @patch("openai.OpenAI")
    def test_custom_endpoint_verifies_tls(
        self, mock_openai, monkeypatch, tmp_path, custom_ca
    ):
        endpoint = "https://proxy.example.invalid/v1"
        monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
        ca_file = certifi.where()
        if custom_ca:
            bundle = tmp_path / "ca-bundle.pem"
            bundle.write_bytes(Path(ca_file).read_bytes())
            ca_file = str(bundle)
            monkeypatch.setenv("SSL_CERT_FILE", ca_file)
        contexts = []
        create_context = ssl.create_default_context

        def capture_context(*args, **kwargs):
            context = create_context(*args, **kwargs)
            contexts.append(context)
            return context

        with patch("ssl.create_default_context", side_effect=capture_context) as create:
            _create_openai_client()

        transport = mock_openai.call_args.kwargs["http_client"]
        with transport:
            assert isinstance(transport, httpx.Client)
            mock_openai.assert_called_once_with(
                api_key="test-key", base_url=endpoint, http_client=transport
            )
            create.assert_called_once_with(cafile=ca_file)
            assert contexts[0].check_hostname is True
            assert contexts[0].verify_mode == ssl.CERT_REQUIRED
            assert transport.follow_redirects is False

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=True)
    @patch("openai.OpenAI")
    def test_invalid_ca_bundle_fails_before_sdk_construction(
        self, mock_openai, monkeypatch, tmp_path
    ):
        bundle = tmp_path / "invalid-ca.pem"
        bundle.write_text("not a certificate\n", encoding="utf-8")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.invalid/v1")
        monkeypatch.setenv("SSL_CERT_FILE", str(bundle))

        with pytest.raises(ssl.SSLError):
            _create_openai_client()

        mock_openai.assert_not_called()


# review_with_openai (mocked)


class TestReviewWithOpenai:
    def _make_changed_image(self, tmp_path, name="a.png"):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        _create_png(baseline / name, color=(255, 0, 0))
        _create_png(branch / name, color=(0, 0, 255))
        pair = ImagePair(name, baseline / name, branch / name)
        return ChangedImage(pair=pair, rms=10.0, diff_image=None)

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_explained_verdict(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[
            0
        ].message.content = "VERDICT: EXPLAINED\nThe label text was updated."
        mock_client.chat.completions.create.return_value = mock_response

        img = self._make_changed_image(tmp_path)
        results = review_with_openai([img], "diff --git a/foo.py", "gpt-4o")

        assert len(results) == 1
        assert results[0].verdict == "EXPLAINED"
        assert "label" in results[0].explanation

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_unexplained_verdict(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[
            0
        ].message.content = (
            "VERDICT: UNEXPLAINED\nColors changed without code justification."
        )
        mock_client.chat.completions.create.return_value = mock_response

        img = self._make_changed_image(tmp_path)
        results = review_with_openai([img], "diff --git a/foo.py", "gpt-4o")

        assert len(results) == 1
        assert results[0].verdict == "UNEXPLAINED"

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_api_error_marks_unexplained(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client
        mock_client.chat.completions.create.side_effect = RuntimeError("timeout")

        img = self._make_changed_image(tmp_path)
        results = review_with_openai([img], "diff --git a/foo.py", "gpt-4o")

        assert len(results) == 1
        assert results[0].verdict == "UNEXPLAINED"
        assert "timeout" in results[0].explanation

    @patch.dict("os.environ", {}, clear=False)
    def test_missing_api_key(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        img = self._make_changed_image(tmp_path)
        results = review_with_openai([img], "diff --git a/foo.py", "gpt-4o")

        assert len(results) == 1
        assert results[0].verdict == "UNEXPLAINED"
        assert "not set" in results[0].explanation

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_multiple_images_reviewed(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "VERDICT: EXPLAINED\nOK."
        mock_client.chat.completions.create.return_value = mock_response

        imgs = [
            self._make_changed_image(tmp_path / "set1", "a.png"),
            self._make_changed_image(tmp_path / "set2", "b.png"),
        ]
        results = review_with_openai(imgs, "diff", "gpt-4o")

        assert len(results) == 2
        assert all(r.verdict == "EXPLAINED" for r in results)
        assert mock_client.chat.completions.create.call_count == 2


# main (integration-level) with AI


class TestMainWithAi:
    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_diff_explained_passes(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "VERDICT: EXPLAINED\nOK."
        mock_client.chat.completions.create.return_value = mock_response

        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        _create_png(baseline / "a.png", color=(255, 0, 0))
        _create_png(branch / "a.png", color=(0, 0, 255))

        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(branch),
                "--git-diff-file",
                "/dev/null",
            ]
        )
        assert exit_code == 0

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("tests.visual_diff._create_openai_client")
    def test_diff_unexplained_fails(self, mock_create_client, tmp_path):
        mock_client = MagicMock()
        mock_create_client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[
            0
        ].message.content = "VERDICT: UNEXPLAINED\nNo matching code change."
        mock_client.chat.completions.create.return_value = mock_response

        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        _create_png(baseline / "a.png", color=(255, 0, 0))
        _create_png(branch / "a.png", color=(0, 0, 255))

        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(branch),
                "--git-diff-file",
                "/dev/null",
            ]
        )
        assert exit_code == 1


# main (integration-level)


class TestMain:
    def test_missing_baseline_dir(self, tmp_path):
        exit_code = main(
            [
                "--baseline-dir",
                str(tmp_path / "nope"),
                "--branch-dir",
                str(tmp_path),
                "--no-ai",
            ]
        )
        assert exit_code == 2

    def test_missing_branch_dir(self, tmp_path):
        baseline = tmp_path / "baseline"
        baseline.mkdir()
        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(tmp_path / "nope"),
                "--no-ai",
            ]
        )
        assert exit_code == 2

    def test_identical_images_pass(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png", color=(100, 100, 100))
        _create_png(branch / "a.png", color=(100, 100, 100))

        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(branch),
                "--no-ai",
            ]
        )
        assert exit_code == 0

    def test_different_images_fail_no_ai(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"

        _create_png(baseline / "a.png", color=(255, 0, 0))
        _create_png(branch / "a.png", color=(0, 0, 255))

        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(branch),
                "--no-ai",
            ]
        )
        assert exit_code == 1

    def test_empty_dirs_pass(self, tmp_path):
        baseline = tmp_path / "baseline"
        branch = tmp_path / "branch"
        baseline.mkdir()
        branch.mkdir()

        exit_code = main(
            [
                "--baseline-dir",
                str(baseline),
                "--branch-dir",
                str(branch),
                "--no-ai",
            ]
        )
        assert exit_code == 0
