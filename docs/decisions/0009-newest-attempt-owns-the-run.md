# 0009. The newest attempt owns the run

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** 8

## Context

Two copies of a run must never write the same checkpoints. It can happen easily: Kaggle keeps a
kernel in its queue for an hour and cannot cancel it (spikes 4 and 5, and the first real Phase 6
run). k2m moves the run to Modal, and then Kaggle starts the kernel after all. A controller that
crashes right after starting something has the same effect: an attempt nobody knows about.

`k2m stop` has a related problem. Kaggle offers no way to reach a running script.

## Options considered

- **A lock that is taken and released.** The usual answer. If the holder dies, someone has to
  decide that the lock is stale, by time or by hand. Kaggle kills runs without warning, so this
  would happen often, and a wrong guess brings back the problem.
- **Ownership by the newest attempt.** Each start gets a random ID, written to storage before the
  attempt starts. Attempts compare it with their own and give way if it differs. Nothing is
  released, so nothing can be left locked.
- **Trusting the platforms.** Modal can cancel. Kaggle cannot.

## Decision

The newest attempt owns the run. `<run_name>/owner.json` holds its ID, its platform, and whether it
was asked to stop. Both runners write it before starting anything, so `k2m kaggle run` and
`k2m modal run` are protected like `k2m run`.

The `Session` checks it before loading a checkpoint, before every save, with every heartbeat, and
before writing the exit marker. A replaced attempt exits with the new code 77 and writes nothing. A
stop request makes it save and exit with code 76.

If the file cannot be read, training goes on: a short outage must not end hours of work, and the
next check catches up.

## Consequences

- A kernel that starts late costs Kaggle a few seconds and changes nothing.
- `k2m stop` works on Kaggle, within one heartbeat.
- One extra small read per heartbeat and per save.
- There is a small window: an attempt can pass the check and be replaced while it is saving. The
  save then finishes. Both attempts compute the same steps from the same state, so the checkpoint is
  one the new attempt would have written too.
- On Modal, the mounted Volume shows the file as it was when the container started, so Modal
  attempts are stopped through Modal's own cancel instead.
- Scripts started by hand have no ID and are not protected.
