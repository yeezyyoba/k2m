# Contributing to k2m

Thanks for your interest in k2m. This guide covers how to set up the project, the
standards every change must meet, and how to submit it.

## Development setup

Requirements: Python 3.10 or newer, and git.

```bash
git clone https://github.com/yeezyyoba/k2m.git
cd k2m
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,docs]"
pre-commit install                 # runs the checks on every commit
```

Check that everything works:

```bash
ruff check . && ruff format --check . && mypy && pytest
interrogate --fail-under 100 src/k2m
```

## Branches and pull requests

- `main` must always pass CI. Never commit to it directly.
- Work on a branch named after the phase or change, for example `phase-3-checkpoint-core`
  or `fix/config-relative-paths`.
- Open a pull request into `main`. CI must be green before merging.
- Add an entry to [CHANGELOG.md](CHANGELOG.md) under **Unreleased** in the same pull request.

Maintainers: `scripts/ship.sh` does the steps from the tests to the merge, and
[How releases work](docs/releasing.md) covers the rest.

## Commit messages

k2m uses [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <what changed, in the imperative>
```

| Type | Use for |
|---|---|
| `feat` | A new feature for users |
| `fix` | A bug fix |
| `docs` | Documentation only |
| `test` | Adding or fixing tests only |
| `refactor` | Code change that neither fixes a bug nor adds a feature |
| `perf` | A performance improvement |
| `build` | Packaging and dependencies (`pyproject.toml`) |
| `ci` | GitHub Actions workflows |
| `chore` | Tooling and housekeeping |

Examples:

```
feat(ckpt): save RNG state for Python, NumPy and torch
fix(config): resolve relative paths against the config file's folder
docs(adr): record the choice of Modal Volume as default storage
```

One commit is one logical change, and every commit should leave the project in a working
state (tests pass).

## Code standards

These are enforced by CI and the pre-commit hooks.

- **Formatting and linting:** [ruff](https://docs.astral.sh/ruff/), line length 100.
- **Types:** full type hints everywhere; `mypy --strict` must pass.
- **Docstrings:** every module, class and function, including private helpers, has a
  Google-style docstring. `interrogate` enforces 100% docstring coverage on `src/k2m/`.
  Public functions document `Args`, `Returns` and `Raises`, with an `Example` where useful.
- **Comments explain why, not what.** Any non-obvious value or workaround (a timeout, a retry
  count, a platform quirk) gets a comment with the reason and, if there is one, a link.
- **Tests:** every change comes with tests. Coverage must stay at or above 85%.
  Tests that need real Kaggle or Modal credentials are marked `@pytest.mark.integration`
  and do not run in normal CI.
- **Errors:** raise a subclass of `k2m.errors.K2mError` for problems the user can fix, and
  include a `hint` that tells them how.

## Documentation

Documentation is part of the change, not a follow-up.

- New or changed behaviour updates the relevant page in `docs/`.
- A design decision with real alternatives gets an Architecture Decision Record in
  `docs/decisions/` (copy `0000-template.md`).
- The API reference is generated from docstrings, so keep them accurate.
- Preview the docs site with `mkdocs serve`; `mkdocs build --strict` must pass.

## Security

Never commit credentials. Kaggle and Modal tokens belong in your home folder or in
environment variables. The pre-commit hooks block private keys and large files, and
`.gitignore` excludes `kaggle.json` and `.env` files.

## Code of conduct

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
