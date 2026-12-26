# Changelog

All notable changes to k2m are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and k2m uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project setup: `src/` package layout, MIT license, ruff, strict mypy, pytest with coverage,
  pre-commit hooks and GitHub Actions CI on Python 3.10, 3.12 and 3.14.
- `K2mError` base exception with a fix-it `hint`, and `ConfigError`.
- `ExitCode` contract: `0` success, `1` user code error, `2` k2m error, `75` time budget
  reached, `76` interrupted.
- `k2m.yaml` configuration: pydantic models that reject unknown keys and impossible values,
  and a loader that lists every problem and resolves paths relative to the config file.
- `k2m --version` and `k2m validate` commands; `python -m k2m` also works.
- Commented example config in `examples/k2m.example.yaml`.
- Documentation: README, contributing guide, code of conduct, configuration and CLI
  references, MkDocs site with generated API reference, ADR-0001, Phase 1 dev log.
- Phase 2 feasibility spikes in `spikes/`, with results in `docs/spikes.md`: running Kaggle from
  the terminal, failure and exit-code reporting, Kaggle-to-Modal Volume round trip, live logs,
  Kaggle's run-time limit and the Modal side of a handoff.
- ADR-0002 (a run's outcome comes from a marker file) and ADR-0003 (Modal token reaches Kaggle
  through a private dataset).

- Checkpointing (`k2m.ckpt`): full training state (model, optimizer, scheduler, `GradScaler`,
  all random states), crash-safe saving, safe loading with `weights_only=True`, checksummed
  manifests, fallback to the previous checkpoint when the newest is damaged, retention of the
  newest N checkpoints, a `ResumableSampler` that restarts mid-epoch, and the `Checkpointer`
  that ties them together. Warns when a `DataLoader` would make resumes inexact.
- `examples/quickstart/train.py`, a complete training script that resumes after being killed.
- Docs: checkpoint guide, checkpoint format specification, ADR-0004, Phase 3 dev log.
- `CheckpointError`.
- Storage (`k2m.storage`): a six-method `Storage` interface with local-folder, Modal Volume,
  Hugging Face Hub and in-memory backends; safe key validation; retries with backoff and jitter
  for temporary failures; `make_storage` to pick the backend from `k2m.yaml`, using the mounted
  Volume inside Modal. `StorageError`.
- The `Checkpointer` saves and resumes through any storage, one folder per run (`prefix`),
  uploading the manifest last so interrupted uploads are ignored.
- Docs: storage guide with how to add a backend, ADR-0005, Phase 4 dev log.
- Tests that need real cloud accounts are marked `integration` and skipped unless run with
  `pytest -m integration`.
- Runtime (`k2m.runtime`) and `k2m.session.Session`: detects Kaggle, Modal or a local machine;
  stops a training script before its time budget runs out (11.5 h on Kaggle, 23.5 h on Modal) by
  reserving time for the slowest recent step, the longest save and a safety margin; turns SIGTERM
  and Ctrl+C into a save and exit code 76; writes `heartbeat.json` with live progress and
  `k2m_exit.json` with how the run ended (finished, handed off, crashed). A finished run is not
  trained again.
- `checkpoint.safety_margin_seconds` and `checkpoint.heartbeat_seconds` in `k2m.yaml`.
- The quickstart example uses the `Session` and takes `--budget-seconds`.
- Docs: runtime guide, ADR-0006, Phase 5 dev log.
- Kaggle runner (`k2m.kaggle`) and hidden commands `k2m kaggle run`, `status` and `secrets`:
  checks credentials and the token before uploading anything, uploads `data.local_path` as a
  private dataset only when it changed, packs the project and k2m into one reproducible kernel
  script, pushes it, follows it with a live status line and streamed log, and reports
  `COMPLETE`, `HANDOFF`, `USER_ERROR` or `K2M_ERROR` from the exit marker (exit codes 0, 75, 1,
  2). Reads retry on network errors.
- `kaggle.username` in `k2m.yaml`; `Session.from_config()` reads `K2M_CONFIG`.
- `examples/kaggle/`: a run that finishes and one that hands off, both tested on the real Kaggle.
- Docs: Kaggle guide, ADR-0007, Phase 6 dev log, API reference.
- Modal runner (`k2m.modal_runner`) and hidden commands `k2m modal run`, `attach`, `status` and
  `stop`: runs a project on Modal, detached from the terminal, and resumes from whatever
  checkpoint is in storage, including one written on Kaggle. `modal.spend_cap_usd` covers all of
  a run's calls and is enforced inside the container. Training data is copied to a Modal Volume
  once per version.
- `modal.cpu`, `modal.memory_gb`, `modal.gpu_usd_per_hour` and `modal.gpu: none`.
- Outcome `CAP_REACHED`: stopped by the spending cap, with a checkpoint.
- Docs: Modal guide, ADR-0008, Phase 7 dev log, API reference.
- **`k2m run`**: trains on Kaggle and moves to Modal by itself when Kaggle runs out of time or
  quota, loses the run, or keeps it queued longer than `kaggle.queue_timeout_minutes`. Checks that
  Modal could take over before starting. `k2m resume`, `k2m status` and `k2m stop` go with it.
- Only the newest attempt of a run may write its checkpoints (`owner.json`). An older one, such as
  a Kaggle kernel that starts late, exits with the new code 77.
- Docs: How failover works, ADR-0009, Phase 8 dev log, API reference.
- `k2m init` writes `k2m.yaml`, and a small working `train.py` if there is no script. `k2m check` finds
  every setup problem at once, each with its fix.
- `k2m logs` (live while a run is going), `k2m download` (a checkpoint, or only the model's weights) and
  `k2m list`.
- Examples: MNIST with mixed precision, a Hugging Face text classifier, and a `LightningModule` with Fabric.
  Tests check that each one resumes to an identical model.
- Docs: quick start, questions and problems, limitations, a new README, Phase 9 dev log.

### Changed

- `k2m kaggle` and `k2m modal` are no longer hidden from `k2m --help`.
- The `kaggle` extra now also installs `six`, which Kaggle CLI 2.2.5 imports without declaring.
- `Checkpointer(storage, prefix=...)` takes a storage backend or a folder path; `save()` returns
  a storage key and `ResumeInfo.checkpoint` is a key.

### Fixed

- `k2m` crashed on a computer without PyTorch, even for `k2m --version`. PyTorch is now only needed
  where training runs, and for `k2m download --model-only`.
- A checkpoint saved without a GPU could not be loaded by a script that uses a `GradScaler` on a GPU, so
  the run started again from an older checkpoint or from the beginning.
- The `kaggle` program is found next to k2m even if the virtual environment is not on `PATH`.
- The live Kaggle log shows text outside ASCII correctly, such as progress bars and Amharic.
