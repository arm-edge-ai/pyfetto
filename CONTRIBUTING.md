# Contributing

## Scope

Pyfetto supports Perfetto traces from any device that produces them. Available
analyses depend on the data recorded in each trace; this does not imply that every
metric works on every device, or that every device has been tested.

Non-Perfetto parser implementations and workload-specific implementations are
outside this repository's scope. Contributions introducing either will be
rejected, regardless of where they are placed: library, CLI, scripts, notebooks,
examples, tests or other tracked directories.

Non-Perfetto parsers belong in external plugins following the
[plugin contract](README.md#plugins). Workload-specific analysis and orchestration
belong in external projects that compose Pyfetto's reusable APIs.

| Acceptable reusable capability | Out-of-scope implementation |
|---|---|
| Caller-supplied process, thread, slice or time filters | Hard-coded application identities or workload phase names |
| Metrics derived from trace events and documented inputs | Benchmark-specific scoring, phase interpretation or reporting |
| Device configuration read from traces or supplied by callers | Workload/device combinations embedded as special cases |
| Synthetic fixtures exercising generic behaviour | Workload recipes disguised as tests, notebooks or examples |

A named fixture or illustrative filter is not automatically workload-specific.
Review the behaviour: parameterising one name does not generalise an algorithm
that still embeds one workload's assumptions. Platform-specific Perfetto events
are in scope when their data requirements are documented.

## Preparing a change

Read the [scope and contribution policy](#scope).
Authors and reviewers must check the entire change, including notebook code
cells, tests and examples, against both scope boundaries. A structural plugin
check cannot recognise arbitrary parsers or workload-specific algorithms elsewhere
in the repository; semantic review is still required.

Follow the [development setup](README.md#installation) and work on a focused
branch based on `main`. For a GitHub contribution, create that branch in your
fork and open a pull request against
`arm-edge-ai/pyfetto`'s `main` branch.
Push requested updates to the same branch so review stays on the same pull
request.

Add regression tests for changed behaviour and preserve existing public APIs
unless the change explicitly covers their migration. Use British English in
documentation, comments and user-facing text, and follow the surrounding code's
style. Keep trace processing separate from graph rendering.

Do not commit credentials, local environment files or private test data. Prefer
small synthetic fixtures, and only include code and assets you are authorised
to share.

## Validation

Install the local commit checks once after cloning:

```bash
uv run pre-commit install
```

The hooks run Ruff and the core-only unit suite on each commit. Run the same
checks manually with `uv run --locked pre-commit run --all-files`.

Run the narrowest relevant tests first, then the
[core-only checks](tests/README.md#core-only-checks). Hooks may fix formatting;
review and commit those changes before rerunning. Check built packages using
the separate [distribution checks](tests/README.md#distribution-checks).

Changes to trace processing should also pass the documented
[CLI and API integration tests](tests/README.md#integration-tests) with the
required trace fixtures and processor version. For plotting changes, follow
the [visual testing guide](tests/README.md). Optional test modes do not replace
the core checks.

Describe the change, how it was tested and any untested cases in the pull
request. Keep implementation review and follow-up updates there.

## Dependencies

Use the [dependency-management guidance](README.md#dependency-management).
Validate the lockfile, relevant tests and built archives after changing
dependencies; include both manifest and lockfile changes in the same review.

## Contact

For maintainer or contribution enquiries, contact
[Ishan Godawatta](mailto:ishan.godawatta@arm.com).
Keep review of an existing change on its pull request.
For security vulnerabilities, follow the private reporting instructions in
[SECURITY.md](SECURITY.md) instead.
