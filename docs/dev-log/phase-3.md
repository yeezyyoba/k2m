# Phase 3: Checkpoint core

- **Dates:** 2026-12-10 to 2026-12-11
- **Branch:** `phase-3-checkpoint-core`
- **Goal:** a training script that uses `k2m.ckpt` can be killed at any moment and resume at the
  same step with exactly the same results.

## What was built

- `k2m.ckpt.state`: captures and restores model, optimizer, LR scheduler, `GradScaler` and the
  Python, NumPy, PyTorch and per-GPU CUDA random states, as plain data only.
- `k2m.ckpt.io`: crash-safe saving (temporary file, `fsync`, atomic rename) and safe loading
  with `weights_only=True`, with checksum verification.
- `k2m.ckpt.manifest`: the JSON file written last that marks a checkpoint complete.
- `k2m.ckpt.sampler.ResumableSampler`: a per-epoch order rebuilt from `(seed, epoch)` that can
  start mid-epoch.
- `k2m.ckpt.retention`: which checkpoints to delete.
- `k2m.ckpt.manager.Checkpointer`: the single object a training script uses.
- `examples/quickstart/train.py`: a complete training script using all of it.
- Tests: 119 in total, including a run that is crashed in-process between checkpoints and a
  real `SIGKILL` of the example script at three points (before the first checkpoint, between
  checkpoints, and during a save).
- Docs: [checkpoint guide](../modules/ckpt.md), [format specification](../checkpoint-format.md),
  API reference, [ADR-0004](../decisions/0004-checkpoint-contents-and-safe-loading.md).

## Changes from the plan

- **Retention is its own module** (`k2m.ckpt.retention`), a pure function, so its rules are
  tested without touching disk.
- **The training loop reports `samples_in_epoch`**, not the sampler: a `DataLoader` with workers
  fetches indices ahead of time, so the sampler cannot know how many samples were really used.
- **`resume_or_start` accepts an optional `loader`** to check for the problem below.
- **The example is synthetic data** instead of MNIST, so tests and first-time users need no
  download.
- **`Checkpointer` writes to a local folder for now**; Phase 4 puts it behind the storage
  interface.

## Problems and fixes

- **Resumed runs drifted from uninterrupted ones.** The crash-and-resume test failed even though
  every component restored correctly. Cause: starting to iterate a `DataLoader` draws a number
  from PyTorch's **global** random generator to seed workers. An uninterrupted run starts once per
  epoch; a resumed run also starts once mid-epoch, drawing one extra number and shifting every
  later dropout mask. Fix: give the loader its own generator
  (`DataLoader(..., generator=torch.Generator())`). Because this is easy to miss,
  `resume_or_start(loader=...)` logs a warning explaining the fix, and the docs list it as a
  rule for exact resumes.
- **Saving a lambda in `extra` crashed with a raw `AttributeError`** instead of the helpful
  `CheckpointError`; on Python 3.13 that is how pickling a lambda fails. Added to the caught
  errors.
- **The kill test left the killed process's output pipe open**, which the test settings turn
  into an error. Fixed by managing the process with `with subprocess.Popen(...)`.
- **The kill test's expectation was wrong for a kill on a checkpoint step:** the step is printed
  before its checkpoint is saved, so the kill can land mid-save and the run correctly resumes
  from the previous checkpoint. The results still matched exactly, which is the point.
- **PyTorch's download site was blocked in the development workspace**, so development used the
  PyPI build; CI installs the CPU-only build from PyTorch's own index to avoid gigabytes of CUDA
  libraries.

## Done-when check

- [x] A script using `k2m.ckpt` can be killed at any time and resumes at the same step with the
  same losses (in-process crash test and `SIGKILL` test, repeated 3 × 3 times locally)
- [ ] Kill test green in CI on Python 3.10, 3.12 and 3.14
