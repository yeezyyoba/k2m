# Phase 7: Modal runner

- **Dates:** 2026-12-25
- **Branch:** `phase-7-modal`
- **Goal:** a checkpoint made on Kaggle resumes on Modal and finishes.

## What was built

- `k2m.modal_runner.runner` (module): `ModalRunner` (class) checks, starts, follows and decides,
  the counterpart of `KaggleRunner`.
- `k2m.modal_runner.launcher` (module): `Launcher` (class) deploys the app, spawns, polls and
  cancels calls.
- `k2m.modal_runner.remote` (module): `train` (function) runs on Modal around the user's script.
- `k2m.modal_runner.cost` (module): price table, and `plan_call` (function), which turns the
  spending cap into a time limit.
- `k2m.modal_runner.ledger` (module): `Ledger` (class) records a run's calls and their cost.
- `k2m.modal_runner.data_sync`, `image`, `sdk` (modules): data on a Volume once per version, the
  container image, and Modal's errors turned into `ModalError` with hints.
- `k2m.runs` (module): outcomes and events, moved out of the Kaggle package and shared.
- `k2m.cli.live` (module): status line, log and outcome display, shared by both platforms.
- Hidden commands `k2m modal run`, `attach`, `status` and `stop`.
- Config: `modal.cpu`, `modal.memory_gb`, `modal.gpu_usd_per_hour`, `modal.gpu: none`.
- Tests: 482. They include a scripted stand-in for the Modal SDK, a check that the installed SDK accepts k2m's
  function definition, and a rehearsal in which a run starts through the real Kaggle kernel code,
  hands off, and finishes through the real Modal function.
- Docs: [Modal guide](../modules/modal.md), [ADR-0008](../decisions/0008-detached-modal-calls-with-a-deadline.md),
  API, CLI and config references.

## Changes from the plan

- **The spending cap is enforced in the container**, not by the controller, so it holds while the
  laptop is asleep (ADR-0008).
- **`attach`, `status` and `stop` were added**, because detached calls need them.
- **The GPU is part of the function definition**, not set at call time as in spike 6. k2m defines
  the function when it knows the config, so a CPU run never mentions a GPU.
- **No automatic Modal retries.** A retry would spend money the cap did not plan for. Modal still
  restarts preempted calls by itself, within the same deadline.

## Problems and fixes

- **A killed script was not waited for.** If a script ignored the stop request, it was killed but
  never collected. A test's resource warning showed it.

- **Small costs were shown as `about $0.00`**, and a CPU run as `on none`. The first real run
  showed both; they now read `less than $0.01` and `CPU only`.

## The first real handoff

The losses printed by Kaggle (steps 1 to 52) and Modal (steps 53 to 160) were compared with the
same script trained without interruption on a third machine. Every step is there exactly once. 91
of the 160 losses are identical to the last bit, and the largest difference is 4.5e-08, which is
float32 rounding between different processors. The handoff itself changed nothing.

Building the image took about a minute the first time, most of it PyTorch.

## Done-when check

- [x] Rehearsed locally: a run stopped by the Kaggle kernel code finishes through the Modal
  function
- [x] On the real platforms: Kaggle trained steps 1 to 52 and handed off; `k2m modal run` on the
  same config printed `"resumed_from_step": 52`, trained steps 53 to 160 and reported `COMPLETE`
- [x] On the real Modal: a run started with `--no-wait` reported `running · step 31` from a later
  command, and `k2m modal stop` ended it as `HANDOFF stopped by a signal; continue from step 42`.
  That checkpoint came from the stop itself: the config saves only every 50 steps
- [x] On the real Modal: started again with `--no-wait`, the run resumed from step 42, and
  `k2m modal attach` streamed it from its first log line to `COMPLETE` at step 160
