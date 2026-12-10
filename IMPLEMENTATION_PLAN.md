# k2m — Implementation Plan

This plan expands `ROADMAP.md` into concrete files, functions, tests and a day-by-day schedule.

**Build order:** Foundation → spikes → checkpoint library → storage → time guard → Kaggle runner → Modal runner → controller → CLI/docs → release.
The checkpoint library comes before the controller because every other part depends on training being resumable. If a run can't resume, failover is pointless.

**Schedule:** 5 working days, about 60 commits per day, ≈300 commits in total. The 7-day version at the end is an easier pace.

---

## 0. Ground rules

### Commits
- One logical change per commit: a function plus its test, one CLI flag, one doc section, one CI step.
- Message prefixes: `feat`, `fix`, `test`, `refactor`, `docs`, `ci`, `chore`, `build`, `perf`, followed by a scope, e.g. `feat(ckpt): atomic save via temp file + rename`.
- `main` stays green. Work on `phase-N-<name>` branches and merge each phase through a PR.
- Commit as you actually work. Don't rewrite timestamps. The history should match when the work really happened.

### Documentation standard (applies to every phase)
Documentation is part of the work. A step is not done until its docs are written.
- **Docstrings on everything public:** every module, class and function gets a Google-style docstring with what it does, its arguments, what it returns, what it raises, and a short example where useful. Private helpers get at least one line saying why they exist.
- **Comments explain why, not what:** any non-obvious choice (a timeout value, a retry count, a workaround for a Kaggle or Modal quirk) gets a comment with the reason and, where there is one, a link to the source.
- **Full type hints:** every function is fully typed. mypy strict passes. Types are part of the documentation.
- **Docstring checks in CI:** ruff's `D` (pydocstyle) rules and `interrogate` with a 100% docstring-coverage gate on `src/k2m/`.
- **Architecture Decision Records (ADRs):** every real design decision gets a short file in `docs/decisions/NNNN-title.md` with context, options considered, the decision and its consequences. Examples: storage backend default, token delivery method, exit-code contract, state-machine design.
- **Architecture overview:** `docs/architecture.md` describes the components, how data flows between them, and a diagram. It's updated whenever a phase changes the design.
- **One doc per module:** each package (`ckpt`, `storage`, `runtime`, `kaggle`, `modal_runner`, `controller`, `cli`) gets a page in `docs/modules/` explaining its job, its public API and how it connects to the rest.
- **Generated API reference:** MkDocs + mkdocstrings builds the API pages from docstrings and publishes them to GitHub Pages from CI.
- **CHANGELOG kept as you go:** every PR adds an entry under "Unreleased" (Keep a Changelog format).
- **Phase notes:** at the end of each phase, write `docs/dev-log/phase-N.md` covering what was built, what changed from the plan, problems hit and how they were solved.
- **Docs in the same commit as the code:** a commit that adds a function also adds its docstring and test. Separate `docs:` commits are for guides, ADRs and pages.

Doc commits are already counted inside each phase's total. Every phase table includes doc work.

| Phase | Documentation produced |
|---|---|
| 1 | README skeleton, CONTRIBUTING.md, CODE_OF_CONDUCT.md, MkDocs site setup, docstring CI gate, ADR template + ADR-0001 (project structure and tooling) |
| 2 | `docs/spikes.md` with every experiment's method and result, ADR-0002 (storage default), ADR-0003 (token delivery) |
| 3 | `docs/modules/ckpt.md`, checkpoint file format spec, ADR-0004 (what goes into a checkpoint) |
| 4 | `docs/modules/storage.md`, "writing a new backend" guide |
| 5 | `docs/modules/runtime.md`, ADR-0005 (exit-code contract), time-budget explanation |
| 6 | `docs/modules/kaggle.md`, Kaggle setup guide with screenshots, list of Kaggle status values and their meaning |
| 7 | `docs/modules/modal_runner.md`, Modal setup guide, cost-cap explanation |
| 8 | `docs/modules/controller.md`, `docs/how-failover-works.md` with state diagram, ADR-0006 (state machine) |
| 9 | Quickstart, config reference (every field), CLI reference (every command and flag), FAQ, troubleshooting, examples with READMEs |
| 10 | Release process doc, SECURITY.md (how tokens are handled), final architecture review, v1.0 release notes |

### Exit codes (shared contract between script, runners and controller)
| Code | Meaning |
|------|---------|
| `0`  | Training finished |
| `75` | Time budget reached; checkpoint saved, please resume elsewhere |
| `76` | Interrupted by SIGTERM; checkpoint saved |
| `1`  | Error in user code |
| `2`  | k2m configuration or storage error |

### Repository layout (final)
```
k2m/
├── pyproject.toml
├── README.md  ROADMAP.md  IMPLEMENTATION_PLAN.md  CHANGELOG.md  LICENSE
├── .github/workflows/        ci.yml  nightly.yml  release.yml
├── src/k2m/
│   ├── __init__.py           public API: Checkpointer, __version__
│   ├── __main__.py           `python -m k2m`
│   ├── config.py             pydantic models for k2m.yaml
│   ├── errors.py             K2mError hierarchy
│   ├── exitcodes.py          the table above as constants
│   ├── ckpt/                 state.py  io.py  manifest.py  manager.py
│   ├── storage/              base.py  local.py  modal_volume.py  hf_hub.py  factory.py
│   ├── runtime/              detect.py  guard.py  signals.py  heartbeat.py
│   ├── kaggle/               auth.py  dataset.py  package.py  metadata.py  kernel.py  status.py  secrets.py
│   ├── modal_runner/         image.py  app_builder.py  data_sync.py  launcher.py  cost.py
│   ├── controller/           states.py  store.py  machine.py  triggers.py  lock.py
│   ├── cli/                  app.py  init.py  run.py  status.py  logs.py  download.py  list.py
│   └── utils/                logging.py  retry.py  hashing.py  timefmt.py
├── tests/                    unit/  integration/  e2e/  conftest.py
├── examples/                 mnist/  hf_text_classifier/  lightning/
├── spikes/                   throwaway experiment scripts
├── mkdocs.yml                docs site config (MkDocs + mkdocstrings)
└── docs/
    ├── index.md  quickstart.md  config.md  cli.md  how-failover-works.md
    ├── architecture.md  faq.md  troubleshooting.md  spikes.md  release.md
    ├── modules/              one page per package
    ├── decisions/            ADRs: 0001-project-structure.md, ...
    └── dev-log/              phase-1.md ... phase-10.md
```

---

## Key interfaces (fix these early; everything else builds on them)

**What a user's training script looks like**
```python
from k2m import Checkpointer

ckpt = Checkpointer.from_env()                       # reads k2m.yaml + platform
state = ckpt.resume_or_start(model=model, optimizer=opt,
                             scheduler=sched, scaler=scaler, sampler=sampler)

for step in range(state.step, total_steps):
    loss = train_step(batch)
    if ckpt.should_save(step):
        ckpt.save(step=step, epoch=epoch, metrics={"loss": loss})
    ckpt.guard.check(step)                           # near budget: saves, exits 75
ckpt.finish()                                        # writes final model, exits 0
```

**Storage protocol** (`storage/base.py`)
```python
class Storage(Protocol):
    def put(self, local: Path, remote: str) -> None: ...
    def get(self, remote: str, local: Path) -> None: ...
    def list(self, prefix: str) -> list[str]: ...
    def exists(self, remote: str) -> bool: ...
    def delete(self, remote: str) -> None: ...
```

**Run states** (`controller/states.py`)
```
PENDING → KAGGLE_SUBMITTED → KAGGLE_RUNNING ─┬─► COMPLETE
                                              └─► HANDOFF → MODAL_SUBMITTED → MODAL_RUNNING ─┬─► COMPLETE
                                                                                              └─► FAILED
```

**`k2m.yaml`**
```yaml
run_name: mnist-demo
script: train.py
requirements: requirements.txt
data: { local_path: ./data, kaggle_dataset: eyob/mnist-demo }
storage: { backend: modal_volume, volume: k2m-ckpts }   # or hf_hub
checkpoint: { every_steps: 500, keep_last: 3 }
kaggle: { accelerator: gpu, time_budget_hours: 11.5 }
modal: { gpu: L4, time_budget_hours: 23.5, spend_cap_usd: 25 }
```

---

## Phase 1 — Repo foundation and tooling (20 commits)
| # | Commits | Work |
|---|---|---|
| 1.1 | 3 | `git init`, LICENSE (MIT), `.gitignore`, `pyproject.toml` with src layout |
| 1.2 | 3 | ruff config, mypy strict config, pytest + coverage config |
| 1.3 | 2 | pre-commit hooks (ruff, mypy, end-of-file, trailing whitespace) |
| 1.4 | 3 | `ci.yml`: lint, type-check, test; cache pip; status badge in README |
| 1.5 | 3 | Typer app: `k2m --version`, `--help`, `python -m k2m` + tests |
| 1.6 | 3 | `config.py` models + YAML loader + validation errors + tests |
| 1.7 | 1 | `errors.py`, `exitcodes.py` |
| 1.8 | 2 | README skeleton, CONTRIBUTING.md |

**Done when:** a fresh clone passes `pip install -e ".[dev]" && pytest`, and CI is green.

## Phase 2 — Feasibility spikes (15 commits)
Scripts live in `spikes/`. Results go in `docs/spikes.md`. Write one doc commit per finding.
| # | Commits | Experiment |
|---|---|---|
| 2.1 | 3 | Push a hello-world notebook with `kaggle kernels push`, poll status, download output |
| 2.2 | 2 | Force a short failure and a cancel; record the exact status strings |
| 2.3 | 3 | From inside a Kaggle notebook, write a file to a Modal Volume; repeat for the HF Hub |
| 2.4 | 3 | Token delivery for CLI-pushed kernels: try a private "secrets" dataset; document the safest option |
| 2.5 | 2 | Run a hello-world Modal function on a GPU; time cold start and Volume read/write |
| 2.6 | 2 | Write up decisions: default storage backend, token method, poll interval |

**Done when:** each risk in ROADMAP.md is marked ✅ confirmed or has a written workaround.
**If 2.3 fails** (Kaggle can't reach Modal), make the HF Hub the default backend and keep going.

## Phase 3 — Checkpoint core (40 commits)
| # | Commits | Work |
|---|---|---|
| 3.1 | 6 | `ckpt/state.py`: capture/restore model, optimizer, scheduler, AMP scaler (each with its own test) |
| 3.2 | 4 | RNG state for Python, NumPy, torch CPU, torch CUDA + determinism test |
| 3.3 | 3 | Sampler/dataloader position: resumable sampler wrapper + test |
| 3.4 | 4 | `ckpt/io.py`: atomic write (temp + fsync + rename), load, corruption detection |
| 3.5 | 4 | `ckpt/manifest.py`: step, epoch, time, platform, metrics, sha256; read/write + tests |
| 3.6 | 4 | Retention: keep the last N, never delete the newest valid checkpoint |
| 3.7 | 6 | `ckpt/manager.py`: `Checkpointer`, `resume_or_start`, `should_save`, `save`, `finish` |
| 3.8 | 4 | `examples/mnist/train.py` using the API |
| 3.9 | 3 | Kill-and-resume test: kill at a random step, resume, compare loss curve against a run that wasn't interrupted |
| 3.10 | 2 | Docstrings + API section in README |

**Done when:** the kill-and-resume test passes 10/10 times in CI.

## Phase 4 — Storage backends (30 commits)
| # | Commits | Work |
|---|---|---|
| 4.1 | 3 | `Storage` protocol + shared contract test suite that every backend must pass |
| 4.2 | 4 | `LocalStorage` (also used for tests) |
| 4.3 | 7 | `ModalVolumeStorage`: put/get/list/exists/delete via the Modal client |
| 4.4 | 6 | `HfHubStorage`: private repo, upload/download, list |
| 4.5 | 4 | `utils/retry.py`: retry with exponential backoff + jitter; apply it to the backends |
| 4.6 | 3 | Checksum verification after upload/download; clean up partial uploads |
| 4.7 | 3 | `storage/factory.py`: build a backend from config; plug it into `Checkpointer` |

**Done when:** the contract suite passes for Local in CI and for Modal/HF in a manual run with real tokens.

## Phase 5 — Runtime awareness and time guard (25 commits)
| # | Commits | Work |
|---|---|---|
| 5.1 | 5 | `runtime/detect.py`: Kaggle / Modal / local detection from environment variables and paths; tests with faked environments |
| 5.2 | 6 | `runtime/guard.py`: budget clock that starts at process start; `check()` saves then exits 75; safety margin based on average step time |
| 5.3 | 5 | `runtime/signals.py`: SIGTERM/SIGINT handler that saves and exits 76; re-entrancy guard |
| 5.4 | 4 | `runtime/heartbeat.py`: writes step, loss and time to storage every N minutes |
| 5.5 | 3 | Per-platform budget defaults, overridable in config |
| 5.6 | 2 | Test: a 2-minute budget run exits 75 and the next run resumes |

**Done when:** the MNIST example stops by itself at the budget and continues correctly.

## Phase 6 — Kaggle runner (35 commits)
| # | Commits | Work |
|---|---|---|
| 6.1 | 3 | `kaggle/auth.py`: find credentials, check them, give clear errors |
| 6.2 | 5 | `kaggle/dataset.py`: create or version the dataset; skip upload when the hash is unchanged |
| 6.3 | 5 | `kaggle/package.py`: build the kernel folder (wrap `train.py` in a notebook, bundle k2m, install requirements) |
| 6.4 | 4 | `kaggle/metadata.py`: generate `kernel-metadata.json` (GPU, internet, dataset sources, private) |
| 6.5 | 4 | `kaggle/secrets.py`: token delivery using the method chosen in Phase 2 |
| 6.6 | 4 | `kaggle/kernel.py`: push and return a kernel ref; handle conflict and quota errors |
| 6.7 | 5 | `kaggle/status.py`: poll, parse status, map it to k2m states, read exit code/heartbeat |
| 6.8 | 3 | Download outputs and logs |
| 6.9 | 2 | Hidden command `k2m kaggle run` for testing |

**Done when:** `k2m kaggle run examples/mnist` trains on Kaggle and reports `COMPLETE`, or `HANDOFF` when the budget is set short.

## Phase 7 — Modal runner (35 commits)
| # | Commits | Work |
|---|---|---|
| 7.1 | 4 | `modal_runner/image.py`: image from requirements + k2m; layers cached |
| 7.2 | 6 | `modal_runner/app_builder.py`: build the Function at runtime (GPU, Volume, timeout, retries) |
| 7.3 | 5 | `modal_runner/data_sync.py`: copy the dataset to the Volume once, keyed by content hash |
| 7.4 | 6 | `modal_runner/launcher.py`: spawn, store call ID, poll, cancel |
| 7.5 | 4 | Stream logs to the terminal |
| 7.6 | 5 | `modal_runner/cost.py`: price table in config, live estimate, stop before `spend_cap_usd` |
| 7.7 | 3 | Hidden command `k2m modal run` + resume-from-Kaggle-checkpoint test |
| 7.8 | 2 | Docs: Modal setup |

**Done when:** a checkpoint made on Kaggle resumes on Modal and finishes.

## Phase 8 — Controller and failover (40 commits)
| # | Commits | Work |
|---|---|---|
| 8.1 | 4 | `controller/states.py`: enum + allowed-transition table + tests |
| 8.2 | 5 | `controller/store.py`: `.k2m/runs/<id>.json`, atomic updates, list runs |
| 8.3 | 4 | `controller/lock.py`: a run can be active on only one platform; lock is released on crash |
| 8.4 | 5 | `controller/triggers.py`: timeout, error, quota exhausted, exit 75/76, stale heartbeat, **stuck in Kaggle's queue longer than `kaggle.queue_timeout_minutes`** → handoff |
| 8.5 | 8 | `controller/machine.py`: main loop: submit → poll → decide → hand off → finish |
| 8.6 | 4 | Resume after the controller itself crashes (`k2m resume <id>`) |
| 8.7 | 3 | Retry policy: one Kaggle retry for flaky errors before handing off |
| 8.8 | 5 | End-to-end test: Kaggle budget 10 min → handoff → Modal completes; checks step continuity |
| 8.9 | 2 | `docs/how-failover-works.md` with the state diagram |

**Done when:** `k2m run` completes a run across both platforms with no manual steps, two times in a row.

## Phase 9 — CLI experience, examples and docs (30 commits)
| # | Commits | Work |
|---|---|---|
| 9.1 | 4 | `k2m init`: interactive config, checks both tokens |
| 9.2 | 6 | `status`, `logs --follow`, `download`, `list`, `cancel` |
| 9.3 | 4 | rich output: a **live status line** that redraws every second (spinner, platform, state, elapsed time, latest step and loss from the heartbeat, estimated cost, countdown to the next check), so a run never looks frozen; plain one-line-per-change output when not in a terminal |
| 9.4 | 3 | Error messages with a suggested fix for the 10 most common failures |
| 9.5 | 6 | Examples: Hugging Face text classifier, PyTorch Lightning (with READMEs) |
| 9.6 | 7 | Docs: quickstart, config reference, FAQ, limitations; README rewrite with a GIF |

**Done when:** someone else follows the README on a fresh machine and finishes a run.

## Phase 10 — Hardening and v1.0 release (30 commits)
| # | Commits | Work |
|---|---|---|
| 10.1 | 5 | Edge-case tests: empty storage, corrupt latest checkpoint (fall back to the previous one), network drop mid-upload |
| 10.2 | 4 | `nightly.yml`: real end-to-end run using GitHub secrets |
| 10.3 | 3 | Python 3.10–3.12 test matrix |
| 10.4 | 4 | Coverage ≥ 85% on core modules |
| 10.5 | 4 | Fixes found by the steps above |
| 10.6 | 4 | CHANGELOG, version bump, `release.yml` (build + publish to PyPI on tag) |
| 10.7 | 3 | TestPyPI dry run, then PyPI publish |
| 10.8 | 3 | Tag `v1.0.0`, release notes, README badges |

**Done when:** `pip install k2m` works and v1.0.0 is tagged.

---

## 5-day schedule (≈60 commits/day)
| Day | Phases | Commits | End-of-day check |
|---|---|---|---|
| 1 | 1, 2, start 3 (3.1–3.4) | 20 + 15 + 25 = 60 | CI green; spikes answered; state capture works |
| 2 | finish 3, 4, start 5 (5.1–5.3) | 15 + 30 + 16 = 61 | Kill-and-resume passes; Modal/HF storage works |
| 3 | finish 5, 6, start 7 (7.1–7.3) | 9 + 35 + 15 = 59 | MNIST trains on Kaggle with no browser |
| 4 | finish 7, 8 | 20 + 40 = 60 | Full failover works end to end |
| 5 | 9, 10 | 30 + 30 = 60 | v1.0.0 on PyPI |

Day 1 includes real Kaggle runs in Phase 2, which can take a while to queue. While you wait, work on Phase 3 code.

## 7-day schedule (easier pace, ≈43 commits/day)
| Day | Work |
|---|---|
| 1 | Phase 1 + Phase 2 |
| 2 | Phase 3 |
| 3 | Phase 4 + start Phase 5 |
| 4 | Finish Phase 5 + Phase 6 |
| 5 | Phase 7 |
| 6 | Phase 8 |
| 7 | Phases 9 + 10 |

---

## Biggest risks and fallbacks
| Risk | Fallback |
|---|---|
| Kaggle notebook can't write to a Modal Volume | Use the HF Hub as the default backend |
| Tokens can't reach CLI-pushed kernels safely | Private secrets dataset owned by the user, deleted after the run |
| Kaggle status doesn't show timeouts clearly | Rely on the heartbeat + exit code 75 written to storage |
| Modal credit runs out mid-run | Spend cap stops cleanly with a checkpoint; the user can resume later |
| GPU differences change results | Document it; offer a `deterministic: true` option that trades speed for repeatability |
