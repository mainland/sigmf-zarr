# Contributing

Contributions are welcome through the repository issue tracker and pull request
workflow.

Use Python 3.12 or newer and the repository `uv.lock` file. The
[development guide](docs/development.md) lists the commands that set up the
environment, run the tests, build the documentation, and run every check. CI
runs the same pre-commit hooks on every file, so run them before opening a pull
request.

New Python functions must have type annotations and Google-style docstrings.
Add tests for behavior changes, including failure paths where data may be
created or replaced. Keep user-facing text and source files ASCII unless a
domain term requires otherwise.

Format changes must update the canonical extension document, the format model,
the validator, and conformance tests in the same change.
