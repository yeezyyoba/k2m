# Changelog

All notable changes to k2m are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and k2m uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project setup: `src/` package layout, MIT license, ruff, strict mypy, pytest with coverage,
  pre-commit hooks and GitHub Actions CI on Python 3.10, 3.12 and 3.14.
- `K2mError` base exception with a fix-it `hint`, and `ConfigError`.
- `ExitCode` contract: `0` success, `1` user code error, `2` k2m error, `75` time budget
  reached, `76` interrupted.
- `k2m.yaml` configuration: pydantic models that reject unknown keys and impossible values,
  and a loader that lists every problem and resolves paths relative to the config file.
- `k2m --version` and `k2m validate` commands; `python -m k2m` also works.
- Commented example config in `examples/k2m.example.yaml`.
- Documentation: README, contributing guide, code of conduct, configuration and CLI
  references, MkDocs site with generated API reference, ADR-0001, Phase 1 dev log.
