# Contributing

Thanks for considering a contribution. This repository is a standalone Hermes Agent plugin extracted from Janusz's local `hermes-stuff` workspace.

## Local development

Use a temporary Hermes profile or test fixture for experiments. Do not run tests against a live production Hermes profile unless the test explicitly says it is read-only and fixture-safe.

Run the repository's test suite with the commands documented in the README or `pyproject.toml`. If a dependency is missing, prefer an isolated `uv run --with ...` invocation rather than installing into the system Python.

## Pull requests

Please include:

- a short description of the behavior change;
- test evidence or a reason tests are not applicable;
- notes about any Hermes runtime/profile compatibility impact;
- confirmation that no secrets, local paths, or private profile data are included.
