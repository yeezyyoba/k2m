# Phase 1: Repo foundation and tooling

- **Dates:** 2026-12-09
- **Branches:** `phase-1-foundation`, `phase-1-docs`
- **Goal:** an empty project that installs, lints, type-checks, tests and runs CI, with the
  configuration format and a first command in place.

## What was built

- Package skeleton in `src/k2m/` with `py.typed`, built with hatchling.
- Quality gates: ruff (lint and format), mypy strict, pytest with branch coverage (≥ 85%),
  interrogate (100% docstrings), pre-commit hooks, and GitHub Actions CI on Python 3.10,
  3.12 and 3.14. See [ADR-0001](../decisions/0001-project-structure-and-tooling.md).
- `k2m.errors`: `K2mError` with an optional fix-it `hint`, and `ConfigError`.
- `k2m.exitcodes`: the exit-code contract (0, 1, 2, 75, 76) that later phases depend on.
- `k2m.config`: frozen pydantic models for `k2m.yaml` and a loader that reports every
  problem at once and resolves relative paths against the config file.
- CLI: `k2m --version`, `k2m validate`, and `python -m k2m`.
- Documentation: README, CONTRIBUTING, Code of Conduct, CHANGELOG, configuration and CLI
  references, MkDocs site with an API reference generated from docstrings, ADR template and
  ADR-0001.

## Changes from the plan

- **Config split into two modules** (`config/models.py` and `config/loader.py`) instead of a
  single `config.py`, so the schema and the file handling can be read and tested separately.
- **`k2m validate` added in Phase 1.** The plan had no command until Phase 9 apart from
  `--version`. A validator was cheap once the config existed and makes the config usable now.
- **Exit code 2 is shared** by k2m setup errors and Click's usage errors, so every "fix your
  setup" problem has one code.

## Problems and fixes

- **Rich swallowed text in square brackets.** Error messages containing a regex such as
  `^[a-z0-9]...` were printed with the bracketed parts missing, because Rich treated them as
  formatting tags. Fixed by escaping messages before printing; a regression test covers it.
- **Regex error messages were unreadable.** The `run_name` rule was reported as a raw
  pattern. Replaced with a plain-language message, and pydantic's `Value error,` prefix is
  now stripped from all config messages.
- **Slow package downloads** on the development network made a first `pip install` take
  several minutes. No project change; noted for contributors in the same situation.
- **Merged too early.** The first Phase 1 pull request was merged before the second half of
  the work was pushed, so a second pull request carried the rest. From now on a phase's pull
  request is merged only when the phase's "done when" check passes.

## To watch

- **Material for MkDocs reaches end of life on 2027-05-05.** The maintainers point to
  Zensical as its successor, which reads existing `mkdocs.yml` files. Revisit before v1.0.

## Done-when check

- [x] Fresh clone passes `pip install -e ".[dev]" && pytest`
- [x] `k2m --help` and `k2m --version` work
- [ ] CI green on `main` (confirm after the second pull request is merged)
