# Phase 5: Runtime awareness and time guard

- **Dates:** 2026-12-11
- **Branch:** `phase-5-runtime`
- **Goal:** a training script knows where it runs, stops itself before the platform's time limit
  after saving, and tells the controller how it ended.

## What was built

- `k2m.runtime.detect` (module): `detect_platform()` (function) recognises Kaggle, Modal or a
  local machine from environment variables, with a `K2M_PLATFORM` override.
- `k2m.runtime.guard` (module): `TimeGuard` (class) stops training when the time left is less
  than the slowest recent step plus the longest save plus a safety margin. Default budgets are
  11.5 h on Kaggle and 23.5 h on Modal.
- `k2m.runtime.signals` (module): `StopRequest` (class) records SIGTERM and Ctrl+C so the next
  step saves and exits with code 76; a second signal stops at once.
- `k2m.runtime.heartbeat` (module): `Heartbeat` (class) writes `heartbeat.json` with step,
  metrics and time, at most once a minute; failures never stop training.
- `k2m.runtime.marker` (module): `RunMarker` (pydantic model) and functions to write, read and
  clear `k2m_exit.json`, the file ADR-0002 relies on.
- `k2m.session` (module): `Session` (class), the one object a training script uses. It ties the
  `Checkpointer`, the guard, the heartbeat, signals and the marker together: resume, save on
  schedule, stop in time, record crashes, finish cleanly, and skip a run that already finished.
- Config: `checkpoint.safety_margin_seconds` and `checkpoint.heartbeat_seconds`.
- The quickstart example now uses the `Session` and takes `--budget-seconds`.
- Tests: 293 in total. They include an end-to-end run with a sub-second budget that exits 75 and
  then resumes, with every step's loss equal to an uninterrupted run; a real SIGTERM that exits
  76 and resumes the same way; and the Phase 3 SIGKILL tests, now running through the `Session`.
- Docs: [runtime guide](../modules/runtime.md), [ADR-0006](../decisions/0006-stop-before-the-budget.md),
  API reference, config reference.

## Changes from the plan

- **Slowest recent step instead of the average.** The plan said "safety margin based on average
  step time". The step that runs next can be as slow as any recent one and has to finish before
  the save, so the maximum of the last 50 steps is used. The **longest save** is added too, which
  the plan did not mention, because uploading a large checkpoint can take minutes.
- **A `Session` object was added.** With a guard, signals, a heartbeat and a marker, a training
  script would have needed a dozen calls in the right order. One object with four calls
  (`with`, `resume_or_start`, `step`, `finish`) is easier to get right.
- **Crashes are recorded too.** The plan covered exit codes 75 and 76. Writing exit code 1 and the
  error message when user code raises lets the Phase 8 controller report a bug instead of
  retrying it on Modal at the user's expense.
- **A finished run is not trained again.** Running the same script after a successful finish
  returns at once, which makes the controller's retries harmless.
- **The budget test uses the quickstart script, not MNIST.** It needs no download and runs in
  under a second per attempt, so it can run in CI on every push.

## Problems and fixes

- **The formatter broke a doctest.** In `TimeGuard`'s docstring example, two statements on one
  `>>>` line separated by `;` were reflowed into a `...` continuation line, which doctest reads
  differently. Each statement now has its own `>>>` line.
- **A test turned a tensor that requires gradients into a float** (`float(loss)`), which PyTorch
  warns about; the test settings turn warnings into errors. The test now uses `loss.item()`, as
  the example script does.
- **Timing tests can be flaky.** The end-to-end tests use a budget measured in seconds on a
  shared CI runner. They only check outcomes that hold for any step speed (exit code, marker
  step equals the last printed step, identical losses), never how many steps ran. They passed on
  three repeated runs.

## Done-when check

- [x] The example stops by itself at the budget (exit code 75) and continues correctly, with
  identical results
- [x] SIGTERM saves and exits with code 76, and the run continues correctly
- [x] The exit marker records finished, handed off and crashed runs
- [ ] The same, on a real Kaggle run with a short budget (Phase 6, once k2m can push runs)
