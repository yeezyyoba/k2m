# Phase 10: Hardening and release

- **Dates:** 2026-12-28 to 2026-12-29
- **Branch:** `phase-10-release`
- **Goal:** `pip install k2m` works, and v1.0.0 is tagged.

## Problems found by asking "what if?"

The plan asked for tests of empty storage, damaged checkpoints and network drops. Writing them found three
ways to lose work, now covered by `tests/test_edge_cases.py` (a file):

- **A changed model silently restarted the run from step 0.** Every checkpoint failed to load, k2m skipped them all
  and started again. Worse, it then deleted each new checkpoint, because the old ones had higher step numbers.
  `Checkpointer.resume_or_start` (a method) now stops with an error that says what to do.
- **Storage that was down at the start looked like storage without checkpoints.** `complete_checkpoints` (a
  function) skipped manifests it could not read. It now tells "deleted a moment ago" from "cannot be read".
- **One failed save ended the training.** `Session.step` (a method) now goes on and tries again every minute, for up
  to half an hour.

## What was built

- **Releases from a tag** (`.github/workflows/release.yml`). PyPI trusts the workflow directly, so no token exists that
  could leak. The version comes from the tag, and a tag without notes in the changelog does not build.
- **`scripts/ship.sh`:** tests, commits, push, pull request, CI and merge in one command.
- **`scripts/new_user_test.sh`,** run by CI on Linux and macOS for every change: installs the package without PyTorch
  and follows the README until an account is needed.
- **A live test** (`.github/workflows/live.yml`, `scripts/live_test.py`): a real failover that checks that every step was
  trained exactly once.
- CI on every Python from 3.10 to 3.14, and a job that builds the docs.

## Changes from the plan

- **Weekly, not nightly.** Each live test takes a place in Kaggle's queue, and k2m rarely changes daily. It can be
  started by hand before a release.
- **A trial release instead of TestPyPI.** `v1.0.0rc1` goes through the same steps to the same place, and
  `pip install k2m` ignores it. TestPyPI would need a second account and a second setup, and test neither.
- **The changelog was rewritten** for people who use k2m. The step-by-step history is in this log.

## Done-when check

- [x] The edge-case tests pass
- [x] The package builds, and installs in a clean environment without PyTorch
- [ ] The trial release `v1.0.0rc1` installs from PyPI
- [ ] `pip install k2m` works, and `v1.0.0` is tagged
