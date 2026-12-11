# 0004. What a checkpoint contains, and loading it safely

- **Status:** Accepted
- **Date:** 2026-12-10
- **Phase:** 3

## Context

A k2m checkpoint is written on one machine (usually Kaggle) and read on another (usually Modal),
through shared storage. Training must continue as if it had never stopped, and loading a
checkpoint must not be a security risk.

Two questions follow: **what state must be saved**, and **how should it be loaded**.

## What must be saved

Resuming from model weights alone changes the training run:

| Missing piece | Effect on the resumed run |
|---|---|
| Optimizer state | Adam's moment estimates restart from zero: a jump in the loss and different updates |
| LR scheduler state | The learning-rate schedule restarts, e.g. warm-up runs again |
| Mixed-precision scaler | The loss scale resets, causing skipped steps or overflow while it re-adjusts |
| Random-number states | Different dropout masks, augmentations and data order |
| Step, epoch, position in the epoch | Samples are repeated or skipped |

## Options considered for loading

### Option A: `torch.load` with full unpickling

Loads any Python object, so users can save anything in `extra`. But unpickling runs code chosen by
whoever wrote the file: a tampered checkpoint in shared storage could execute arbitrary code on the
user's machine or GPU worker.

### Option B: `torch.load(weights_only=True)`

Loads only tensors and plain data (numbers, strings, lists, tuples, dicts). Cannot run code from
the file. Requires the saved state to be built only from those types.

## Decision

**Save everything in the table, and load with `weights_only=True` only.**

- `k2m.ckpt.state.capture_state` collects model, optimizer, scheduler and scaler state, the Python,
  NumPy, PyTorch and per-GPU CUDA random states, and an `extra` dict for the user's own values.
  Step, epoch and position in the epoch go in the manifest.
- Everything saved is plain data. NumPy's random state, normally a NumPy array, is stored as a
  tensor so the whole state stays loadable with `weights_only=True`.
- Models are saved **unwrapped** (without `DataParallel`, `DistributedDataParallel` or
  `torch.compile` wrappers), so a checkpoint written on Kaggle's two GPUs loads into a one-GPU run
  on Modal.
- Tensors load onto the CPU first, then move to the model's device as the state is restored, so a
  checkpoint written on a GPU also opens on a machine without one.
- Each checkpoint lives in its own folder with `state.pt` and `manifest.json`. The manifest is
  written **last**, with the state file's size and SHA-256; a folder without a valid manifest is
  an unfinished checkpoint and is ignored.
- Files are written to a temporary name, flushed with `fsync`, then renamed into place, so a
  process killed mid-save never leaves a half-written checkpoint.

## Consequences

- Users cannot put arbitrary Python objects in `extra`; saving one fails with a `CheckpointError`
  explaining which types are allowed.
- If the number of GPUs differs between save and restore, the CUDA random states that fit are
  restored and a warning is shown: training continues correctly, but GPU-side randomness is no
  longer bit-for-bit identical.
- The state and manifest formats carry version numbers (`schema` and `schema_version`); loading a
  newer format fails with "upgrade k2m" rather than misreading it.
- Checksums let the checkpoint manager (step 3.7) detect a damaged file and fall back to the
  previous checkpoint.
