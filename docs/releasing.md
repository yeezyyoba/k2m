# How releases work

For maintainers. A release is a git tag: pushing `v1.2.3` makes GitHub build k2m, test it like a new user,
publish it to [PyPI](https://pypi.org/project/k2m/) and create the GitHub release with the notes from the
changelog ([`release.yml`](https://github.com/yeezyyoba/k2m/blob/main/.github/workflows/release.yml)).

## Once: let GitHub publish to PyPI

PyPI can trust one workflow of one repository. No password or token is stored anywhere.

1. Create an account on [pypi.org](https://pypi.org/account/register/) and switch on two-factor
   authentication.
2. Open [your account's *Publishing* page](https://pypi.org/manage/account/publishing/) and add a pending publisher
   for GitHub:

    | Field | Value |
    |---|---|
    | PyPI project name | `k2m` |
    | Owner | `yeezyyoba` |
    | Repository name | `k2m` |
    | Workflow name | `release.yml` |
    | Environment name | `pypi` |

The name is not reserved until the first release.

## Every release

1. Move the notes in `CHANGELOG.md` from *Unreleased* to a section `## [1.2.3] - date`, and merge that.
2. Run the live test by hand (below), if it is set up.
3. Try it: `bash scripts/release.sh v1.2.3rc1`. Then, in a new environment, name that exact version:

    ```bash
    pip install "k2m[kaggle,modal]==1.2.3rc1"
    k2m --version
    ```

    `pip install k2m` does not pick a trial once a normal release exists. Do not use `--pre`: it would also
    install trial versions of Modal and everything else.

4. `bash scripts/release.sh v1.2.3`

The version comes from the tag, so there is no number to change in the code. PyPI accepts each version only
once: if something is wrong, fix it and release the next one.

## Version numbers

k2m follows [Semantic Versioning](https://semver.org). These are promises, and breaking one needs a new major
version:

- the commands, their options and their exit codes;
- the settings in `k2m.yaml`;
- `Session` and `ResumableSampler`, as the [quick start](quickstart.md#use-your-own-training-script) uses them;
- old checkpoints can be read.

Everything else, such as the other Python modules and the wording of messages, may change at any time.

## The live test

The normal tests use stand-ins for Kaggle and Modal.
[`live.yml`](https://github.com/yeezyyoba/k2m/blob/main/.github/workflows/live.yml) uses the real ones: every Monday,
and by hand from the *Actions* page, a run starts on Kaggle, runs out of time and finishes on Modal, and the test
checks that every step was trained exactly once. It costs less than a cent.

It is off until these are set in the repository's *Settings → Secrets and variables → Actions*:

| Kind | Name | Value |
|---|---|---|
| Secret | `KAGGLE_API_TOKEN` | a Kaggle token made for this |
| Secret | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | a Modal token made for this |
| Variable | `KAGGLE_USERNAME` | the Kaggle account |

It can also be run on a computer where k2m is set up: `python scripts/live_test.py --username <name>`.

## Shipping a change

`bash scripts/ship.sh <plan>` runs the tests, makes the commits, pushes, opens the pull request, waits for CI and
merges. The top of the script explains the plan. The last three need
[GitHub's `gh`](https://cli.github.com): `brew install gh`, then `gh auth login`.
