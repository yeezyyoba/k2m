# 0006. The training script stops itself before the time budget

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** 5

## Context

Kaggle stops a run at 12 hours; Modal ends a function call at 24 hours. Spike 5
([results](../spikes.md)) showed Kaggle's stop is abrupt: the status becomes
`CANCEL_ACKNOWLEDGED` and the process gets no chance to save. Anything trained since the last
checkpoint is lost, and with `every_steps: 500` that can be close to an hour of GPU time.

To hand a run over without losing work, the last checkpoint must be written **just before** the
limit. Something has to decide when "just before" is, and a save can take minutes for a large
model.

## Options considered

### Option A: rely on periodic checkpoints only

Do nothing special; resume from the last periodic checkpoint.

- Pro: nothing to build.
- Con: loses up to one checkpoint interval of training at every handoff. Users would set very
  short intervals to limit the loss, paying for many more uploads.

### Option B: the controller stops the run from outside

The controller (on the user's machine) watches the clock and stops the Kaggle run before 12 hours.

- Con: Kaggle has no command to stop a run (spike 1), and the user's laptop may be asleep. Even
  where stopping is possible, the outside stop gives the script no chance to save.

### Option C: a fixed early stop

Stop the script at, say, 11 hours.

- Pro: simple.
- Con: one value cannot suit everyone. A small model wastes an hour of free GPU; a 10 GB
  checkpoint over a slow link may still not finish saving.

### Option D: the script stops itself, using measured step and save times

Inside the script, after every step, compare the time left with
`slowest recent step + longest save + margin`, and stop (after saving) when it no longer fits.

- Pro: adapts to the model, the GPU and the storage link; no outside process needed; the same
  code works on Kaggle, Modal and locally.
- Con: depends on the user calling `session.step()` after every step, and on past steps and saves
  predicting the next ones.

## Decision

Option D, with a configurable margin (`checkpoint.safety_margin_seconds`, default 120 s) and
budgets below each platform's hard limit (11.5 h on Kaggle, 23.5 h on Modal). The script exits
with code 75 and writes `k2m_exit.json` (ADR-0002) so the controller knows to resume elsewhere.

Signals (SIGTERM from Modal, Ctrl+C) follow the same path: the handler only sets a flag, and the
next `step()` saves and exits with code 76. Saving inside the handler could capture a model and
optimizer that disagree, half-way through an update.

Details:

- The **slowest** of the last 50 steps counts, not the average, because the step that runs next
  can be as slow as any recent one, and it must finish before the save starts.
- Only the last 50 steps count, so a slow first step (compilation, caching) does not shorten the
  whole run.
- The **longest** save counts, for the same reason.

## Consequences

- Handoffs lose no training, whatever the checkpoint interval.
- A step longer than the whole margin and budget slack can still be cut off by the platform.
  The margin is the user's lever for that; the runtime guide says so.
- A script that catches `SystemExit` defeats the stop. The guide warns about it.
- Time before the session is created (imports, data loading) is not measured. The guide tells
  users to create the session early, and the budgets sit below the hard limits.
- Phase 8's controller can treat exit codes 75 and 76 (read from the marker) as "resume", and
  anything else as final.
- Revisit if platforms start sending a warning signal before their limit: that would make the
  guard a fallback rather than the main mechanism.
