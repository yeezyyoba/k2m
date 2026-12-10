# Phase 2: Feasibility spikes

- **Dates:** 2026-12-09 to 2026-12-10
- **Branch:** `phase-2-spikes`
- **Goal:** test every risky assumption against the real Kaggle and Modal before building on it.

## What was done

Seven experiments, recorded in full in [Spike results](../spikes.md). Each was a small script in
`spikes/` run against the real services from the developer's Mac:

- A Kaggle kernel driver (`spikes/kaggle_hello/run_spike.py`) that pushes a kernel, follows its
  status with a live one-line display, optionally streams its log, and downloads its output.
- Kernels that report the environment, crash on purpose, exit with code 75, write to a Modal
  Volume, and print a tick every second.
- A helper that stores a Modal token in a private Kaggle dataset without echoing it.
- A Modal probe that measures start-up, reads the file Kaggle wrote and writes a new one.

## Key results

- Running code on Kaggle entirely from the terminal works.
- Kaggle reports every non-zero exit as `ERROR`, so a run's outcome comes from a marker file
  written by k2m ([ADR-0002](../decisions/0002-run-outcome-from-marker-file.md)).
- Kaggle Secrets are not available to kernels pushed from the CLI. The Modal token travels in a
  private Kaggle dataset instead ([ADR-0003](../decisions/0003-modal-token-via-private-kaggle-dataset.md)).
- A Kaggle kernel can write a checkpoint to a Modal Volume (about 14 MB/s), and a Modal function
  can read it about 4 seconds after being called. The full handoff path works, and the Modal
  Volume stays the default storage backend.
- Kaggle has no cancel command, but streams live logs and can enforce a run-time limit.

## Changes from the plan

- **New requirements found:** a Kaggle queue timeout (GPU runs waited over 40 minutes while CPU
  runs started at once), a live status line and live log in the CLI (asked for during the phase,
  then confirmed possible by `kaggle kernels logs -f`), and a run lock that makes a late-starting
  Kaggle kernel exit at once, since Kaggle runs cannot be cancelled.
- **Hugging Face Hub test deferred** to Phase 4, where that backend is built. The token reaches
  Kaggle the same way as the Modal token.
- **The Modal GPU run was not done,** because GPU functions need a payment method on the Modal
  account. The requirement is recorded and k2m will check for it.
- **Two decision records instead of the planned "storage default" and "token method" pair:** the
  storage default (Modal Volume) needed no separate record once spike 4 succeeded, and the
  exit-code finding needed one (ADR-0002).

## Problems and fixes

- **`kaggle` 2.2.5 failed to import** because it uses `six` without declaring it. Fixed by adding
  `six` to k2m's `kaggle` extra.
- **Kaggle Secrets looked attached but were not:** the first secret was unticked and the second
  was missing. Once fixed, they still did not reach CLI pushes, which is the actual finding.
- **The driver looked frozen** between 15-second status checks. A live line with a spinner,
  elapsed time and countdown was added, and the same is now required for `k2m run`.
- **A GPU run sat in Kaggle's queue for over 40 minutes** with almost all weekly quota unused. The
  same kernel on CPU started within 5 seconds.
- **Modal refused to run the probe at all** because the app defined a GPU function on an account
  without a payment method. Fixed by choosing the GPU at call time.
- **Pre-commit hooks failed with "mypy not found"** in a terminal where the virtual environment was
  not active. No change needed; the venv must be active when committing (already noted in
  `.pre-commit-config.yaml`).

## Done-when check

- [x] Every risk in the roadmap is confirmed or has a documented workaround
- [x] Decisions recorded (ADR-0002, ADR-0003)
- [ ] Phase 2 pull request merged with CI green
