# Phase 4: Storage backends

- **Dates:** 2026-12-11
- **Branch:** `phase-4-storage`
- **Goal:** checkpoints live outside any one machine, so a run saved on Kaggle can resume on
  Modal.

## What was built

- `k2m.storage.base`: the `Storage` protocol (six methods) and safe key validation.
- Backends: `LocalStorage` (also used for a mounted Modal Volume), `ModalVolumeStorage` (Modal
  SDK, used from Kaggle and local machines), `HfHubStorage` (private Hugging Face repository) and
  `MemoryStorage` (tests, with simulated failures).
- `k2m.storage._remote`: one helper that sorts remote failures into temporary (retried),
  missing (never retried) and other (`StorageError`).
- `k2m.utils.retry`: retries with exponential backoff and jitter.
- `k2m.storage.factory.make_storage`: picks the backend from `k2m.yaml`, using the mounted
  Volume inside Modal.
- The `Checkpointer` now saves and resumes through any storage, with a per-run prefix.
- Tests: 241, including a contract suite every backend runs, a Kaggle-to-Modal handoff between
  two "machines" with separate scratch folders, and an upload cut off before the manifest.
  The contract suite also passed **against a real Modal Volume** (13 of 13).
- Docs: [storage guide](../modules/storage.md) (including how to add a backend),
  [ADR-0005](../decisions/0005-storage-layer.md), API reference, updated checkpoint guide and
  format specification.

## Changes from the plan

- **Checksum verification stays in the checkpoint layer**, not the storage layer: the manifest
  already holds each state file's SHA-256, which is checked after download.
- **A shared remote-call helper** replaced per-backend error handling once a second remote
  backend showed the same pattern.
- **The Hugging Face backend is tested against a faithful test double**; its real-Hub contract
  run is available (`K2M_TEST_HF_REPO=... pytest -m integration`) but not yet done, since it
  needs a Hugging Face account with a write token.
- **`Checkpointer.save()` returns a storage key** instead of a path (ADR-0005).

## Problems and fixes

- **Real Modal reports a missing file in three different ways.** The first contract run against a
  real Volume failed twice: `read_file` raises `FileNotFoundError` and `remove_file` raises
  `InvalidError("No such file or directory.")`, while the test double raised `NotFoundError`.
  Because `FileNotFoundError` is an `OSError`, a missing file was retried four times as if it were
  a network error, and deleting an already-deleted file failed. Fixed by recognising all three
  forms and never retrying "missing"; the test double now copies real Modal.
- **`huggingface_hub` 2.x uses `httpx`**, whose network errors are not `OSError`s, so a retry rule
  based on `OSError` would never retry them. Each backend now defines its own "temporary" rule.
- **The Hub's own `.gitattributes` appeared in listings.** A loose test accepted it; making the test
  strict exposed the bug, and a first fix silently failed to apply because the formatter had
  reflowed the line. The strict test caught that too.
- **An empty key was accepted** by the Modal backend; the contract suite caught it.
- **A test reused a failure counter across three calls**, so the third call succeeded and the
  test failed for the wrong reason. Each call now sets its own counter.

## Done-when check

- [x] The contract suite passes for every backend in CI (with test doubles)
- [x] The contract suite passes against a real Modal Volume
- [x] A checkpoint saved through one machine resumes on another (test with separate scratch folders)
- [ ] The contract suite passes against the real Hugging Face Hub (needs an account)
