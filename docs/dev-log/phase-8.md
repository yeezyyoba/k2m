# Phase 8: Controller and failover

- **Dates:** 2026-12-25
- **Branch:** `phase-8-controller`
- **Goal:** `k2m run` completes a run across both platforms with no manual steps.

## What was built

- `k2m.controller.decide` (module): `decide` (function), the failover rules, as a pure function.
- `k2m.controller.state` (module): `RunState` and `Attempt` (pydantic models), the table of allowed
  phase changes, and `StateStore` (class), which saves the state in one step and allows one
  controller per run.
- `k2m.controller.machine` (module): `Controller` (class), the loop.
- `k2m.runtime.owner` (module): `owner.json`, which lets only the newest attempt write
  ([ADR-0009](../decisions/0009-newest-attempt-owns-the-run.md)). New exit code 77, `SUPERSEDED`.
- `ModalRunner.check` (method): deploys without starting, to find Modal problems before Kaggle
  starts.
- Commands `k2m run`, `k2m resume`, `k2m status` and `k2m stop`.
- Config: `kaggle.queue_timeout_minutes`.
- `examples/kaggle/k2m-failover.yaml`, `k2m-queue.yaml` and `k2m-takeover.yaml`.
- Tests: every rule, a controller that dies and resumes, and two end-to-end runs with the real code
  of both platforms in real subprocesses. In one, Kaggle runs out of time and Modal trains the rest,
  each step exactly once. In the other, the Kaggle kernel starts after Modal has finished, exits
  with code 77 and leaves every stored file as it was.
- Docs: [How failover works](../how-failover-works.md), ADR-0009, API, CLI and config references.

## Changes from the plan

- **No lock to release.** The plan had a run lock that is freed after a crash. Ownership by the
  newest attempt needs no release (ADR-0009).
- **One state file per `run_name`,** not per random run ID. Checkpoints are kept by `run_name`, so two
  runs with the same name would be the same run anyway.
- **Modal is checked before Kaggle starts.** The plan would have found a missing payment method at
  the first handoff, possibly at night.
- **A stop rule for lack of progress** was added, to protect the spending cap from a run that dies at
  the same step every time.
- **No handoff on a stale heartbeat.** The plan had it as a trigger. A long evaluation looks exactly
  the same, and moving would cost money for nothing. Kaggle's own time limit ends a stuck run.

## Found in the real runs

- **`k2m-queue.yaml` cannot force the queue.** Kaggle started that kernel before k2m's first look, so
  k2m rightly let it finish there. `k2m-takeover.yaml` tests the replaced kernel without depending on
  Kaggle's queue.
- **`Kaggle: error` after a planned stop** looked like a failure. Kaggle says `error` for any exit code
  but 0, so k2m now shows `stopped`, and then the real reason.

## Done-when check

- [x] End to end on one machine, with the real code of both platforms
- [x] On the real platforms: `k2m run -c examples/kaggle/k2m-failover.yaml` trains on Kaggle, moves to
  Modal by itself and reports `COMPLETE` (steps 1-50 on Kaggle, 51-160 on Modal, under $0.01)
- [x] On the real platforms: with `k2m-takeover.yaml`, Modal trains, and the replaced Kaggle kernel
  exits with code 77
