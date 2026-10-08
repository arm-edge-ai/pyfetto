# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unit tests for tests/visual_diff.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import ssl
from unittest.mock import MagicMock, patch

import certifi
import httpx
from PIL import Image
import pytest

from tests import test_visual_regression as regression
from tests.visual_diff import (
    DEFAULT_OPENAI_MODEL,
    build_parser,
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
        mock_response.choices = [MagicMock(finish_reason="stop")]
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
        mock_response.choices = [MagicMock(finish_reason="stop")]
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
        mock_response.choices = [MagicMock(finish_reason="stop")]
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
        mock_response.choices = [MagicMock(finish_reason="stop")]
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
        mock_response.choices = [MagicMock(finish_reason="stop")]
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


@pytest.fixture
def visual_review(tmp_path, monkeypatch):
    """Provide synthetic images and a client that never reaches the network."""
    baseline = tmp_path / "baseline.png"
    branch = tmp_path / "branch.png"
    _create_png(baseline, color=(255, 0, 0))
    _create_png(branch, color=(0, 0, 255))
    changed = ChangedImage(ImagePair("graph.png", baseline, branch), 10.0, None)
    client = MagicMock()
    client.chat.completions.create.return_value = _completion(
        "VERDICT: EXPLAINED\nThe colour change matches the diff."
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("tests.visual_diff._create_openai_client", lambda: client)
    monkeypatch.setattr("tests.visual_diff.get_git_diff", lambda _: "synthetic diff")
    return changed, client


def _completion(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


@pytest.mark.parametrize(
    ("model", "expected_options", "image_detail"),
    [
        (
            "gpt-6-astra",
            {"max_completion_tokens": 25_000, "reasoning_effort": "high"},
            "original",
        ),
        ("gpt-6.1-sol", {"max_completion_tokens": 25_000}, "high"),
        ("gpt-5.4", {"max_completion_tokens": 25_000}, "high"),
        ("o3", {"max_completion_tokens": 25_000}, "high"),
        ("o4-mini", {"max_completion_tokens": 25_000}, "high"),
        ("gpt-4o", {"max_tokens": 500}, "high"),
    ],
)
def test_review_preserves_model_specific_request_compatibility(
    visual_review, model, expected_options, image_detail
):
    changed, client = visual_review
    results = review_with_openai([changed], "synthetic diff", model)

    assert results[0].verdict == "EXPLAINED"
    client.chat.completions.create.assert_called_once()
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == model
    assert {key: value for key, value in request.items() if key != "messages"} == {
        "model": model,
        **expected_options,
    }
    images = request["messages"][1]["content"][1:]
    assert len(images) == 2
    assert all(image["image_url"]["detail"] == image_detail for image in images)


@pytest.mark.parametrize(
    "finish_reason", ["length", "content_filter", "tool_calls", None]
)
def test_incomplete_review_cannot_pass_with_a_partial_verdict(
    visual_review, finish_reason
):
    changed, client = visual_review
    client.chat.completions.create.return_value = _completion(
        "VERDICT: EXPLAINED\nThe first difference is expected but",
        finish_reason=finish_reason,
    )

    result = review_with_openai([changed], "synthetic diff", "gpt-6-astra")[0]

    assert result.verdict == "UNEXPLAINED"
    assert "did not complete" in result.explanation
    client.chat.completions.create.assert_called_once()


@pytest.mark.parametrize("unparseable", [None, "", "I cannot determine a verdict."])
def test_complete_unparseable_review_retries_once(visual_review, unparseable):
    changed, client = visual_review
    client.chat.completions.create.side_effect = [
        _completion(unparseable),
        _completion("VERDICT: EXPLAINED\nThe label matches the diff."),
    ]

    result = review_with_openai([changed], "synthetic diff", "gpt-6-astra")[0]

    assert result.verdict == "EXPLAINED"
    assert client.chat.completions.create.call_count == 2


def test_repeated_unparseable_review_fails_closed(visual_review):
    changed, client = visual_review
    client.chat.completions.create.return_value = _completion("")

    result = review_with_openai([changed], "synthetic diff", "gpt-6-astra")[0]

    assert result.verdict == "UNEXPLAINED"
    assert "Could not parse" in result.explanation
    assert client.chat.completions.create.call_count == 2


@pytest.mark.parametrize(
    ("environment_model", "cli_model", "expected_model"),
    [
        (None, None, "gpt-6-astra"),
        ("", None, "gpt-6-astra"),
        ("gpt-5.4", None, "gpt-5.4"),
        ("gpt-5.4", "gpt-4o", "gpt-4o"),
    ],
)
def test_cli_model_selection(
    visual_review, tmp_path, monkeypatch, environment_model, cli_model, expected_model
):
    changed, client = visual_review
    if environment_model is not None:
        monkeypatch.setenv("OPENAI_MODEL", environment_model)
    args = [
        "--baseline-dir",
        str(tmp_path / "baseline"),
        "--branch-dir",
        str(tmp_path / "branch"),
    ]
    _create_png(tmp_path / "baseline" / "graph.png", color=(255, 0, 0))
    _create_png(tmp_path / "branch" / "graph.png", color=(0, 0, 255))
    if cli_model is not None:
        args.extend(["--openai-model", cli_model])

    assert main(args) == 0
    assert client.chat.completions.create.call_args.kwargs["model"] == expected_model


@pytest.mark.parametrize("environment_model", [None, "", "gpt-5.4"])
def test_pytest_review_uses_the_same_default_and_honours_overrides(
    visual_review, monkeypatch, environment_model
):
    changed, client = visual_review
    if environment_model is not None:
        monkeypatch.setenv("OPENAI_MODEL", environment_model)
    monkeypatch.setattr(regression, "get_git_diff", lambda _: "synthetic diff")

    regression.test_all_diffs_explained(DiffReport(changed=[changed]))

    assert client.chat.completions.create.call_args.kwargs["model"] == (
        environment_model or "gpt-6-astra"
    )


def test_cli_help_matches_the_default_reviewer():
    assert DEFAULT_OPENAI_MODEL in build_parser().format_help()


def test_astra_request_round_trips_through_the_openai_sdk(visual_review, monkeypatch):
    from openai import OpenAI

    changed, _ = visual_review
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "synthetic-review",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6-astra",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "VERDICT: EXPLAINED\nThe colour change matches.",
                        },
                    }
                ],
            },
        )

    with OpenAI(
        api_key="test-key",
        base_url="https://api.example.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        max_retries=0,
    ) as client:
        monkeypatch.setattr("tests.visual_diff._create_openai_client", lambda: client)
        result = review_with_openai([changed], "synthetic diff", "gpt-6-astra")[0]

    assert result.verdict == "EXPLAINED"
    assert len(requests) == 1
    assert requests[0].url.path == "/v1/chat/completions"
    payload = json.loads(requests[0].content)
    assert payload["model"] == "gpt-6-astra"
    assert payload["reasoning_effort"] == "high"
    assert payload["max_completion_tokens"] == 25_000
    assert "max_tokens" not in payload
    assert all(
        image["image_url"]["detail"] == "original"
        for image in payload["messages"][1]["content"][1:]
    )
