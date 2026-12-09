# k2m — Roadmap

Train on Kaggle's free GPU. When Kaggle times out or fails, continue on Modal from the last checkpoint, without you doing anything.


**Stack:** Python 3.11 · Typer (CLI) · kaggle (official API) · modal (SDK) · pydantic + PyYAML (config) · rich (terminal output) · huggingface_hub (optional storage) · pytest · ruff · mypy · GitHub Actions

**Target:** about 300 commits across 10 phases, as shown in the table below.

---

## Commit rules

- One logical change per commit (a function and its test, a CLI flag, a doc section). Never split one change just to raise the count.
- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `ci:`, `chore:`.
- Tests and lint must pass on every commit to `main`. Do each phase on its own branch and open a PR when the phase is done.

| # | Phase | Commits (approx.) |
|---|-------|-------------------|
| 1 | Repo foundation and tooling | 20 |
| 2 | Feasibility spikes | 15 |
| 3 | Checkpoint core | 40 |
| 4 | Storage backends | 30 |
| 5 | Runtime awareness and time guard | 25 |
| 6 | Kaggle runner | 35 |
| 7 | Modal runner | 35 |
| 8 | Controller and failover | 40 |
| 9 | CLI experience, examples and docs | 30 |
| 10 | Hardening and v1.0 release | 30 |
| | **Total** | **≈300** |

---

## Phase 1 — Repo foundation and tooling (~20 commits)
**Goal:** An empty project that installs, lints, tests and runs CI.
- `pyproject.toml`, `src/k2m/` package layout, MIT license, `.gitignore`
- ruff, mypy, pytest, pre-commit hooks
- GitHub Actions CI: lint, type-check and tests on every push
- Typer entry point: `k2m --version`, `k2m --help`
- `k2m.yaml` config schema (pydantic) with validation and tests
- README skeleton and CONTRIBUTING.md

**Done when:** `pip install -e .` works, `k2m --help` prints, and CI is green.

## Phase 2 — Feasibility spikes (~15 commits)
**Goal:** Test the risky assumptions before building on them. Throwaway scripts live in `spikes/`, and the results go in `docs/spikes.md`.
- Push and run a notebook entirely through the Kaggle API
- Record what `kaggle kernels status` reports on a timeout, an error and a cancel
- Write a file from inside a Kaggle notebook to a Modal Volume (and to the Hugging Face Hub)
- Find a way to get tokens into Kaggle runs started from the CLI (UI secrets are dropped on CLI push; try a private dataset or similar)
- Measure Modal cold start and Volume read/write speed

**Done when:** Every assumption is confirmed or has a documented workaround.

## Phase 3 — Checkpoint core (~40 commits)
**Goal:** A script that imports `k2m.ckpt` can be killed at any time and resume at the same step.
- Capture and restore model, optimizer, scheduler, AMP scaler, RNG states (Python, NumPy, torch, CUDA), epoch, step and sampler position
- Atomic saves (write to a temp file, then rename) and keep the last N checkpoints
- `manifest.json` with step, time, platform, metrics and checksum
- `ckpt.resume_or_start()` helper
- Unit tests, plus a local "kill and resume" test on MNIST that checks the loss continues where it stopped

**Done when:** The kill test passes repeatedly in CI.

## Phase 4 — Storage backends (~30 commits)
**Goal:** Checkpoints live outside any one machine.
- `Storage` interface: `put`, `get`, `list`, `latest`, `delete`
- Local disk backend (for tests), Modal Volume backend and Hugging Face Hub backend
- Retries with backoff, checksum verification and partial-upload cleanup
- Fake backends for fast tests

**Done when:** The same checkpoint saved through one backend loads through the matching backend from another machine.

## Phase 5 — Runtime awareness and time guard (~25 commits)
**Goal:** The script knows where it's running and stops cleanly before it's killed.
- Detect the platform (Kaggle, Modal or local) from environment variables and paths
- Time budget per platform (default 11.5 h on Kaggle, 23.5 h on Modal, configurable)
- Handle SIGTERM: save a final checkpoint and exit with a distinct code
- Heartbeat file so the controller can see progress
- Exit codes: `0` done, `75` "budget reached, please resume", others for errors

**Done when:** A run with a 2-minute budget saves and exits by itself, and the next run continues from that checkpoint.

## Phase 6 — Kaggle runner (~35 commits)
**Goal:** `k2m` can run your script on Kaggle with no browser.
- Check credentials and give clear errors
- Upload and version your dataset as a Kaggle Dataset
- Package `train.py` + `requirements.txt` + `k2m` into a kernel folder; generate `kernel-metadata.json` (GPU on, internet on, dataset sources)
- Push the kernel, poll its status, parse the result and download outputs and logs
- Map Kaggle states to k2m states: running, complete, timeout, error, quota exhausted

**Done when:** `k2m kaggle run train.py` trains on Kaggle and reports the final state correctly.

## Phase 7 — Modal runner (~35 commits)
**Goal:** The same script runs on Modal and resumes.
- Build the Modal image from `requirements.txt`
- GPU choice, Volume mount, 24 h timeout and retries
- Sync the dataset to the Volume once and skip it if it's unchanged
- Spawn the run, stream logs, poll status and support cancel
- Spending cap: estimate cost from GPU price × time and stop before the cap

**Done when:** `k2m modal run train.py` resumes from a checkpoint made on Kaggle.

## Phase 8 — Controller and failover (~40 commits)
**Goal:** One command runs the whole pipeline.
- Run states: `submitted → kaggle_running → (complete | handoff) → modal_running → complete | failed`
- Persist run state in `.k2m/runs/<id>.json` so you can close the terminal and come back
- Failover triggers: timeout, error, quota used up and exit code 75
- Guards against two platforms running the same job at once
- `k2m resume <id>` after a crash of the controller itself
- End-to-end test: a 10-minute Kaggle budget forces a handoff, and Modal finishes the run

**Done when:** `k2m run train.py` finishes a run that spans both platforms with no manual steps.

## Phase 9 — CLI experience, examples and docs (~30 commits)
**Goal:** A stranger can use it in 10 minutes.
- `k2m init` (writes `k2m.yaml`, checks tokens), `status`, `logs`, `download`, `list`
- rich progress output and readable error messages with suggested fixes
- Examples: MNIST CNN, Hugging Face text classifier fine-tune, PyTorch Lightning
- Docs: quick start, config reference, how failover works, FAQ, limitations

**Done when:** A friend follows the README on a fresh machine and finishes a run.

## Phase 10 — Hardening and v1.0 release (~30 commits)
**Goal:** Stable, installable and published.
- Integration tests (nightly CI job with real tokens stored as GitHub secrets)
- Test matrix over Python versions, plus edge cases: empty storage, corrupt checkpoint, network drops
- CHANGELOG, semantic versioning and release workflow
- Publish to PyPI: `pip install k2m`
- Tag `v1.0.0` and write release notes

**Done when:** `pip install k2m` works and v1.0.0 is tagged.

---

## Later (after v1.0)
- Web dashboard (Streamlit first, React if needed) to watch runs
- Notifications when a run hands off or finishes (email or Telegram)
- More storage backends (S3, Google Drive)

## Known risks
- **Tokens inside Kaggle:** UI secrets are not available to kernels pushed from the CLI. Phase 2 decides the workaround.
- **Different GPUs:** Training resumes correctly, but results are not bit-identical across Kaggle and Modal GPUs.
- **Platform limits change:** Keep Kaggle and Modal limits in config, not hard-coded.
- **Bring your own keys:** Every user uses their own Kaggle and Modal accounts. The tool never shares keys.
