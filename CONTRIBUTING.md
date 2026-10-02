# Contributing

## Preparing a change

Read the [scope and contribution policy](README.md#scope-and-contributions).
Authors and reviewers must check the entire change, including notebook code
cells, tests and examples, against both scope boundaries. A structural plugin
check cannot recognise arbitrary parsers or workload-specific algorithms elsewhere
in the repository; semantic review is still required.

Follow the [development setup](README.md#installation) and work on a focused
branch based on `main`. When external contributions are available on GitHub,
create that branch in your fork and open a pull request against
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
