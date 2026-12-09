# 0001. Project structure and tooling

- **Status:** Accepted
- **Date:** 2026-12-09
- **Phase:** 1

## Context

k2m is a Python command-line tool that has to talk to the Kaggle API, the Modal SDK and
PyTorch, all of which are Python libraries. It is meant to be a serious, long-lived project
with heavy documentation, so the tooling must enforce quality from the first commit rather
than adding it later.

Decisions needed: language, package layout, CLI framework, configuration format and
validation, and the quality gates (lint, types, docstrings, tests).

## Options considered

### Language

- **Python only** (chosen): every dependency is Python, so there is no glue layer.
- **Python core with a TypeScript/React interface:** a web interface is planned only after
  v1.0, so adding a second language now would cost effort without benefit.

### Package layout

- **`src/` layout** (chosen): tests run against the installed package, which catches
  packaging mistakes (missing files, wrong imports) that a flat layout hides.
- **Flat layout:** simpler, but tests can pass locally while the published package is broken.

### CLI framework

- **Typer** (chosen): commands are plain typed functions, help text comes from docstrings,
  and it builds on Click, which is mature.
- **argparse:** no dependency, but much more boilerplate and no type-driven parsing.
- **Click directly:** fine, but more decorators and less type information than Typer.

### Configuration

- **YAML file validated with pydantic** (chosen): YAML allows comments, which matter for a
  config people edit by hand; pydantic gives precise, per-field error messages and typed
  access in code.
- **TOML:** good for tool settings, but nested sections for per-platform settings read worse.
- **Command-line flags only:** too many settings to pass on every run.

### Quality gates

- **ruff** for linting and formatting (one fast tool instead of flake8, isort and black).
- **mypy in strict mode:** full type hints are part of the documentation.
- **interrogate at 100%** plus ruff's pydocstyle rules: every module, class and function has a
  Google-style docstring.
- **pytest with branch coverage, failing under 85%.**
- **pre-commit** runs the same checks locally before each commit; **GitHub Actions** runs
  them on every push and pull request, testing Python 3.10, 3.12 and 3.14.

## Decision

Python only, `src/` layout built with hatchling, Typer for the CLI, a pydantic-validated
`k2m.yaml`, and the quality gates above, all enforced in CI. Tool settings live in their own
files (`ruff.toml`, `mypy.ini`, `pytest.ini`, `.coveragerc`) so each can be read on its own.

Config models are frozen and reject unknown keys, so typos fail loudly. Relative paths in
`k2m.yaml` resolve against the config file's folder, so a run behaves the same wherever
`k2m` is called from.

## Consequences

- Contributors must write docstrings and full type hints for all code, including private
  helpers; CI fails otherwise. This slows small changes a little and keeps the API reference
  complete.
- Platform SDKs (`kaggle`, `modal`, `huggingface_hub`, `torch`) are optional extras, so the
  core install stays small; code that needs them must import them lazily and give a clear
  error when they are missing.
- Supporting Python 3.10 means avoiding 3.11+ only syntax and standard-library features
  (`tomllib`, `ExceptionGroup`, `Self`) unless backported.
- A web interface, if built later, will sit on top of the same Python package.
