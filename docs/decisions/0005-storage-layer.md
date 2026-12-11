# 0005. Checkpoints are written through a small storage interface

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** 4

## Context

Phase 3's `Checkpointer` wrote to a local folder. A handoff needs checkpoints in storage reachable
from Kaggle **and** Modal, with the same guarantees: a checkpoint is either complete or ignored,
never half-written, even if the process dies or the network drops mid-upload. Spikes 4 and 6
showed the Modal Volume is reached through the SDK from Kaggle but mounted as a folder inside
Modal, and the Hugging Face Hub is wanted as a fallback.

## Options considered

### Option A: a backend-specific `Checkpointer` per service

Simple at first, but the save/resume rules (write order, fallback, pruning) would be repeated and
could drift apart per service.

### Option B: mount everything as a file system (FUSE, `fsspec`)

One code path, but adds heavy dependencies, behaves differently on Kaggle, and hides the
network: atomicity and error handling would depend on the mount's behaviour.

### Option C: a minimal storage interface, with the `Checkpointer` owning the rules

Backends do only six things (`put_file`, `get_file`, `exists`, `list`, `delete`, `commit`). The
`Checkpointer` keeps all checkpoint logic and works through the interface.

## Decision

**Option C.**

- **The storage is the source of truth.** Each file is written locally first (atomic, `fsync`,
  see ADR-0004), then uploaded: `state.pt` first, `manifest.json` **last**. A re-save deletes the
  stored manifest before uploading. Pruning deletes the manifest **first**. At every moment, a
  folder is either complete (has a valid manifest) or ignored.
- **Each upload is atomic in the backend:** an atomic rename locally, a `batch_upload` on Modal, a
  commit on the Hub. `commit()` is called after each checkpoint; only a mounted Modal Volume needs
  it.
- **Each run lives under its own prefix** (the run name), so one storage holds many runs.
- **Remote failures are sorted into temporary (retried with backoff and jitter), missing (never
  retried) and other (raised as `StorageError`)** by one shared helper, with per-service rules
  for recognising each kind.
- **The backend is chosen from `k2m.yaml` by `make_storage`**, which uses the mounted Volume inside
  Modal and the SDK everywhere else.
- **Every backend passes one contract test suite**, against a test double in CI and against the
  real service on demand (`pytest -m integration`).

## Consequences

- Adding a backend means six methods, two error-classification rules, a test double and passing
  the contract suite.
- Each checkpoint is written twice on the same machine when the storage is local: once to the
  scratch folder, once into the store. Acceptable for checkpoint sizes so far; a direct-write
  path for local storage can be added if it matters.
- On the Hub, each upload and delete is a commit, so the commit-rate limit caps how often a run
  can save. Documented in the storage guide.
- `Checkpointer.save()` now returns a storage key instead of a path, and `ResumeInfo.checkpoint`
  is a key. Nothing was released yet, so no compatibility shim is kept.
- Test doubles must be kept faithful: the real Modal contract run found two error types the first
  fake did not copy.
