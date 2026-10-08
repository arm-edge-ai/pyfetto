#!/usr/bin/env python3
# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Two-pass visual regression comparison for graph outputs.

Pass 1 (deterministic): matplotlib compare_images() identifies changed graphs.
Pass 2 (AI review): OpenAI vision determines if changes are explained by code diff.

See tests/test_graphs.py for usage examples.

Exit codes: 0 = pass, 1 = unexplained diffs, 2 = script error.
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from matplotlib.testing.compare import compare_images

load_dotenv()

log = logging.getLogger("visual_diff")

DEFAULT_OPENAI_MODEL = "gpt-6-astra"
REASONING_COMPLETION_TOKENS = 25_000


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ImagePair:
    relative_path: str
    baseline: Path
    branch: Path


@dataclass
class ChangedImage:
    pair: ImagePair
    rms: float
    diff_image: Path | None


@dataclass
class ReviewResult:
    image: ChangedImage
    verdict: str  # "EXPLAINED" or "UNEXPLAINED"
    explanation: str


@dataclass
class DiffReport:
    matched: list[ImagePair] = field(default_factory=list)
    changed: list[ChangedImage] = field(default_factory=list)
    baseline_only: list[str] = field(default_factory=list)
    branch_only: list[str] = field(default_factory=list)
    errors: list[tuple[ImagePair, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_image_pairs(
    baseline_dir: Path, branch_dir: Path
) -> tuple[list[ImagePair], list[str], list[str]]:
    """Match PNGs by relative path between baseline and branch directories.

    Returns (pairs, baseline_only, branch_only).
    """
    baseline_pngs = {
        p.relative_to(baseline_dir).as_posix() for p in baseline_dir.rglob("*.png")
    }
    branch_pngs = {
        p.relative_to(branch_dir).as_posix() for p in branch_dir.rglob("*.png")
    }

    common = sorted(baseline_pngs & branch_pngs)
    baseline_only = sorted(baseline_pngs - branch_pngs)
    branch_only = sorted(branch_pngs - baseline_pngs)

    pairs = [
        ImagePair(
            relative_path=rel,
            baseline=baseline_dir / rel,
            branch=branch_dir / rel,
        )
        for rel in common
    ]

    return pairs, baseline_only, branch_only


# ---------------------------------------------------------------------------
# Deterministic comparison (Pass 1)
# ---------------------------------------------------------------------------


def _both_images_readable(pair: ImagePair) -> bool:
    """Return True if both images in a pair can be opened as valid PNGs."""
    from PIL import Image

    for path in (pair.baseline, pair.branch):
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            return False
    return True


def run_deterministic_diff(
    pairs: list[ImagePair],
    tol: float,
    diff_output_dir: Path | None,
) -> DiffReport:
    """Run matplotlib compare_images on each pair.

    Returns a DiffReport with matched/changed/error lists.
    """
    report = DiffReport()

    for pair in pairs:
        try:
            result = compare_images(
                str(pair.baseline), str(pair.branch), tol, in_decorator=True
            )
        except Exception as exc:
            if _both_images_readable(pair):
                log.info(
                    "DIFF (comparison failed, images readable): %s -- %s",
                    pair.relative_path,
                    exc,
                )
                report.changed.append(
                    ChangedImage(pair=pair, rms=float("inf"), diff_image=None)
                )
            else:
                log.error("Error comparing %s: %s", pair.relative_path, exc)
                report.errors.append((pair, str(exc)))
            continue

        if result is None:
            log.debug("MATCH: %s", pair.relative_path)
            report.matched.append(pair)
        else:
            rms = result["rms"]
            diff_image_path = Path(result.get("diff", ""))
            log.info("DIFF (rms=%.2f): %s", rms, pair.relative_path)

            # Copy diff image to output dir if requested
            if diff_output_dir and diff_image_path.exists():
                dest = diff_output_dir / pair.relative_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                import shutil

                shutil.copy2(diff_image_path, dest)
                diff_image_path = dest

            report.changed.append(
                ChangedImage(pair=pair, rms=rms, diff_image=diff_image_path)
            )

    return report


# ---------------------------------------------------------------------------
# Git diff helper
# ---------------------------------------------------------------------------


def get_git_diff(diff_file: str | None, max_chars: int = 30_000) -> str:
    """Get the git diff, either from a file or by running git diff."""
    diff_text = ""

    if diff_file:
        path = Path(diff_file)
        if path.exists():
            diff_text = path.read_text(encoding="utf-8", errors="replace")
            log.info("Read git diff from %s (%d chars)", diff_file, len(diff_text))
        else:
            log.warning("Diff file %s not found, falling back to git diff", diff_file)

    if not diff_text:
        try:
            result = subprocess.run(
                ["git", "diff", "main..HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            diff_text = result.stdout
            log.info("Generated git diff (%d chars)", len(diff_text))
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            log.warning("Could not get git diff: %s", exc)
            return ""

    if len(diff_text) > max_chars:
        log.info("Truncating git diff from %d to %d chars", len(diff_text), max_chars)
        diff_text = diff_text[:max_chars] + "\n... [truncated]"

    return diff_text


# ---------------------------------------------------------------------------
# OpenAI vision review (Pass 2)
# ---------------------------------------------------------------------------


def _encode_image(path: Path) -> str:
    """Base64-encode a PNG for the OpenAI vision API."""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _build_vision_messages(
    baseline_path: Path,
    branch_path: Path,
    rms: float,
    git_diff: str,
    *,
    image_detail: str = "high",
) -> list[dict]:
    """Build the messages payload for an OpenAI vision API call."""
    system_msg = (
        "You are a visual regression reviewer for a Python data visualization "
        "library. You compare graph images to determine if visual differences "
        "are explained by code changes."
    )

    baseline_b64 = _encode_image(baseline_path)
    branch_b64 = _encode_image(branch_path)

    user_content = [
        {
            "type": "text",
            "text": (
                "The first image is the BASELINE (main branch) and the second "
                "is the BRANCH (current MR). "
                f"The RMS pixel difference is {rms:.2f}.\n\n"
                "Below is the git diff between main and this branch:\n\n"
                f"```diff\n{git_diff}\n```\n\n"
                "Analyse whether the visual differences in these graph images "
                "are fully explained by the code changes shown in the diff. "
                "Consider: axis labels, colours, data layout, legends, titles, "
                "and numerical values.\n\n"
                "Respond with exactly one line in this format:\n"
                "VERDICT: EXPLAINED or VERDICT: UNEXPLAINED\n"
                "Then a brief explanation on the next line."
            ),
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{baseline_b64}",
                "detail": image_detail,
            },
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{branch_b64}",
                "detail": image_detail,
            },
        },
    ]

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_content},
    ]


def _parse_verdict(response_text: str) -> tuple[str, str]:
    """Parse the verdict from an OpenAI response.

    Returns (verdict, explanation) where verdict is EXPLAINED or UNEXPLAINED.
    """
    lines = response_text.strip().splitlines()
    for line in lines:
        upper = line.upper().strip()
        if "VERDICT:" in upper:
            if "UNEXPLAINED" in upper:
                explanation = "\n".join(lines[lines.index(line) + 1 :]).strip()
                return "UNEXPLAINED", explanation or response_text
            if "EXPLAINED" in upper:
                explanation = "\n".join(lines[lines.index(line) + 1 :]).strip()
                return "EXPLAINED", explanation or response_text

    # Could not parse -- treat as unexplained
    return "UNEXPLAINED", f"Could not parse verdict from response: {response_text}"


def _create_openai_client():
    """Create an OpenAI client with an optional custom API endpoint."""
    import httpx
    from openai import OpenAI

    client_kwargs = {"api_key": os.environ["OPENAI_API_KEY"]}
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url
        client_kwargs["http_client"] = httpx.Client(verify=True)

    return OpenAI(**client_kwargs)


def _review_single_image(client, img, git_diff, model, request_kwargs, image_detail):
    """Review a single changed image via the OpenAI vision API.

    Retries once if the model response is unparseable.
    """
    log.info("Reviewing with OpenAI: %s", img.pair.relative_path)

    messages = _build_vision_messages(
        baseline_path=img.pair.baseline,
        branch_path=img.pair.branch,
        rms=img.rms,
        git_diff=git_diff,
        image_detail=image_detail,
    )

    verdict = "UNEXPLAINED"
    explanation = ""
    max_attempts = 2

    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                **request_kwargs,
            )
            choice = response.choices[0]
            if choice.finish_reason != "stop":
                explanation = (
                    "OpenAI review did not complete "
                    f"(finish reason: {choice.finish_reason})"
                )
                break
            response_text = choice.message.content or ""
            verdict, explanation = _parse_verdict(response_text)

            if verdict == "UNEXPLAINED" and "Could not parse" in explanation:
                if attempt < max_attempts - 1:
                    log.info(
                        "Model refused/unparseable for %s, retrying...",
                        img.pair.relative_path,
                    )
                    continue

            log.info(
                "%s: %s -- %s",
                verdict,
                img.pair.relative_path,
                explanation[:120],
            )
            break
        except Exception as exc:
            log.error("OpenAI call failed for %s: %s", img.pair.relative_path, exc)
            verdict = "UNEXPLAINED"
            explanation = f"OpenAI API error: {exc}"
            break

    return ReviewResult(image=img, verdict=verdict, explanation=explanation)


def review_with_openai(
    changed_images: list[ChangedImage],
    git_diff: str,
    model: str,
) -> list[ReviewResult]:
    """Send each changed image to OpenAI vision for contextual review.

    Reviews are dispatched concurrently via a thread pool (the OpenAI API
    calls are I/O-bound and independent of each other).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        log.error(
            "OPENAI_API_KEY not set -- cannot review %d diffs", len(changed_images)
        )
        return [
            ReviewResult(
                image=img,
                verdict="UNEXPLAINED",
                explanation="OPENAI_API_KEY not set",
            )
            for img in changed_images
        ]

    client = _create_openai_client()

    # Completion limits include hidden reasoning as well as the short verdict.
    request_kwargs: dict[str, int | str] = (
        {"max_completion_tokens": REASONING_COMPLETION_TOKENS}
        if model.startswith(("gpt-5", "gpt-6", "o3", "o4"))
        else {"max_tokens": 500}
    )
    is_astra = model == "gpt-6-astra" or model.startswith("gpt-6-astra-")
    image_detail = "original" if is_astra else "high"
    if is_astra:
        request_kwargs["reasoning_effort"] = "high"

    max_workers = min(len(changed_images), 4)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _review_single_image,
                client=client,
                img=img,
                git_diff=git_diff,
                model=model,
                request_kwargs=request_kwargs,
                image_detail=image_detail,
            )
            for img in changed_images
        ]
        results = [f.result() for f in futures]

    return results


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


def format_report(
    diff_report: DiffReport,
    review_results: list[ReviewResult] | None,
    no_ai: bool,
) -> str:
    """Format a structured plain-text report."""
    lines: list[str] = []
    lines.append("")
    lines.append("=" * 70)
    lines.append("VISUAL REGRESSION REPORT")
    lines.append("=" * 70)

    # Summary counts
    n_matched = len(diff_report.matched)
    n_changed = len(diff_report.changed)
    n_errors = len(diff_report.errors)
    n_baseline_only = len(diff_report.baseline_only)
    n_branch_only = len(diff_report.branch_only)

    lines.append(f"  Matched:       {n_matched}")
    lines.append(f"  Changed:       {n_changed}")
    lines.append(f"  Baseline only: {n_baseline_only}")
    lines.append(f"  Branch only:   {n_branch_only}")
    lines.append(f"  Errors:        {n_errors}")
    lines.append("")

    # Changed images with verdicts
    if n_changed > 0:
        lines.append("-" * 70)
        if no_ai:
            lines.append("CHANGED IMAGES (no AI review -- all treated as failures)")
        else:
            lines.append("CHANGED IMAGES (AI review verdicts)")
        lines.append("-" * 70)

        if no_ai:
            for img in diff_report.changed:
                lines.append(f"  FAIL  rms={img.rms:.2f}  {img.pair.relative_path}")
        elif review_results:
            for result in review_results:
                marker = "PASS" if result.verdict == "EXPLAINED" else "FAIL"
                lines.append(
                    f"  {marker}  rms={result.image.rms:.2f}  "
                    f"{result.image.pair.relative_path}"
                )
                lines.append(f"        {result.explanation[:200]}")
        lines.append("")

    # Baseline-only (removed graphs)
    if n_baseline_only > 0:
        lines.append("-" * 70)
        lines.append("BASELINE ONLY (graphs removed in branch)")
        lines.append("-" * 70)
        for path in diff_report.baseline_only:
            lines.append(f"  {path}")
        lines.append("")

    # Branch-only (new graphs)
    if n_branch_only > 0:
        lines.append("-" * 70)
        lines.append("BRANCH ONLY (new graphs)")
        lines.append("-" * 70)
        for path in diff_report.branch_only:
            lines.append(f"  {path}")
        lines.append("")

    # Errors
    if n_errors > 0:
        lines.append("-" * 70)
        lines.append("ERRORS")
        lines.append("-" * 70)
        for pair, err in diff_report.errors:
            lines.append(f"  {pair.relative_path}: {err}")
        lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visual regression comparison for graph outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--baseline-dir",
        required=True,
        help="Directory containing baseline (main) graph PNGs",
    )
    parser.add_argument(
        "--branch-dir",
        required=True,
        help="Directory containing branch graph PNGs",
    )
    parser.add_argument(
        "--diff-output-dir",
        default=None,
        help="Directory to save diff images (optional, for CI artifact archiving)",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=2.0,
        help="RMS tolerance for compare_images (default: 2.0)",
    )
    parser.add_argument(
        "--openai-model",
        default=None,
        help=(
            "OpenAI model for vision review "
            f"(default: env OPENAI_MODEL or {DEFAULT_OPENAI_MODEL})"
        ),
    )
    parser.add_argument(
        "--git-diff-file",
        default=None,
        help="Path to a pre-generated git diff file",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Skip OpenAI review; any deterministic diff is a hard failure",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Main entry point. Returns exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    baseline_dir = Path(args.baseline_dir)
    branch_dir = Path(args.branch_dir)

    if not baseline_dir.is_dir():
        log.error("Baseline directory does not exist: %s", baseline_dir)
        return 2
    if not branch_dir.is_dir():
        log.error("Branch directory does not exist: %s", branch_dir)
        return 2

    diff_output_dir = Path(args.diff_output_dir) if args.diff_output_dir else None
    if diff_output_dir:
        diff_output_dir.mkdir(parents=True, exist_ok=True)

    # --- Discovery ---
    log.info("Discovering image pairs...")
    pairs, baseline_only, branch_only = discover_image_pairs(baseline_dir, branch_dir)
    log.info(
        "Found %d pairs, %d baseline-only, %d branch-only",
        len(pairs),
        len(baseline_only),
        len(branch_only),
    )

    if not pairs and not baseline_only:
        log.info("No images to compare")
        return 0

    # --- Pass 1: Deterministic diff ---
    log.info("Pass 1: Deterministic comparison (tol=%.1f)...", args.tol)
    report = run_deterministic_diff(pairs, args.tol, diff_output_dir)
    report.baseline_only = baseline_only
    report.branch_only = branch_only

    log.info(
        "Pass 1 result: %d matched, %d changed, %d errors",
        len(report.matched),
        len(report.changed),
        len(report.errors),
    )

    # --- Pass 2: AI review (if needed) ---
    review_results: list[ReviewResult] | None = None

    if report.changed and not args.no_ai:
        log.info("Pass 2: AI review of %d changed images...", len(report.changed))
        git_diff = get_git_diff(args.git_diff_file)
        if not git_diff:
            log.warning("No git diff available -- AI review will have limited context")

        model = (
            args.openai_model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        )
        log.info("Using OpenAI model: %s", model)
        review_results = review_with_openai(report.changed, git_diff, model)

    # --- Report ---
    report_text = format_report(report, review_results, args.no_ai)
    print(report_text)

    # --- Determine exit code ---
    if not report.changed and not report.errors:
        log.info("All images match. PASSED.")
        return 0

    if args.no_ai:
        if report.changed:
            log.error("%d images differ. FAILED (--no-ai mode).", len(report.changed))
            return 1
        return 0

    if review_results:
        unexplained = [r for r in review_results if r.verdict == "UNEXPLAINED"]
        if unexplained:
            log.error(
                "%d/%d diffs are UNEXPLAINED. FAILED.",
                len(unexplained),
                len(review_results),
            )
            return 1
        log.info("All %d diffs EXPLAINED by code changes. PASSED.", len(review_results))
        return 0

    # Changed images but no review results (shouldn't happen)
    if report.changed:
        log.error("%d images differ with no review. FAILED.", len(report.changed))
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
