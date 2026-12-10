# Spike results

Phase 2 tests the assumptions k2m depends on against the real Kaggle and Modal before
anything is built on them. Each section records the question, how it was tested, what
happened, and the decision it leads to. The spike scripts live in
[`spikes/`](https://github.com/yeezyyoba/k2m/tree/main/spikes).

## Summary

| # | Question | Answer | Leads to |
|---|---|---|---|
| 0 | What setup does a user need? | Kaggle token in `~/.kaggle/access_token`; `modal setup`; Kaggle CLI 2.2.5 also needs `six` | `kaggle` extra installs `six`; `k2m init` checks setup |
| 1 | Can k2m run Kaggle from the terminal? | Yes: `push`, `status`, `output` all work; 2 × T4, Python 3.13, internet | Kaggle runner design |
| 2 | How does a crash look? | `ERROR`; files written before it are kept; full traceback in the log | Fallback checkpoint copy in `/kaggle/working` |
| 3 | Does Kaggle report exit 75 differently? | No, also `ERROR`, and the log has no exit code | [ADR-0002](decisions/0002-run-outcome-from-marker-file.md): marker file |
| 4 | Can Kaggle write to a Modal Volume? | Yes, 64 MB each way in about 4.4 s; but Kaggle Secrets do not reach CLI pushes | [ADR-0003](decisions/0003-modal-token-via-private-kaggle-dataset.md): token via private dataset |
| 5 | Cancel, live logs, Kaggle's time limit? | No cancel; `logs -f` streams in real time; `--timeout` stops abruptly with `CANCEL_ACKNOWLEDGED` | Run lock instead of cancel; live log in the CLI; `--timeout` as a safety net |
| 6 | What does the Modal side look like? | 4 s cold start; reads Kaggle's checkpoint; `commit()` needed; GPU needs a payment method | Handoff path confirmed; GPU chosen at call time |

**Environment for all spikes:** macOS (Apple Silicon), Python 3.14, Kaggle CLI 2.2.5,
Modal 1.7.0.

---

## 0. Account setup and authentication

**Question:** What does a user need to do before k2m can reach Kaggle and Modal?

**Findings:**

- **Kaggle API tokens** are created under Kaggle → Settings → *API Tokens* → *Generate New
  Token*. The CLI reads the token from `~/.kaggle/access_token` (file mode `600`) or from the
  `KAGGLE_API_TOKEN` environment variable. The older `kaggle.json` file is now listed as
  "Legacy API Credentials".
- **Kaggle CLI 2.2.5 is missing a dependency.** On Python 3.14, `kaggle` fails at import with
  `ModuleNotFoundError: No module named 'six'`; the package uses `six` but does not declare
  it. Installing `six` fixes it.
- **`kaggle kernels list --mine` prints `Not found`** when the account has no notebooks yet.
  It is not an authentication error: `kaggle datasets list -s mnist` worked with the same
  token.
- **Modal:** `pip install modal` then `python3 -m modal setup` signs in through the browser
  and writes `~/.modal.toml`. `modal profile current` prints the workspace name. Running setup
  twice creates a second token and replaces the first locally; the old one stays valid until
  revoked in Modal's settings.

**Decisions:**

- k2m's `kaggle` extra also installs `six`, so `pip install "k2m[kaggle]"` works out of the box.
- `k2m init` (Phase 9) should check for `~/.kaggle/access_token` or `KAGGLE_API_TOKEN`, and
  for `~/.modal.toml`, and explain how to create whichever is missing.
- k2m must not treat Kaggle's `Not found` as an authentication failure; it checks
  authentication with a call that always returns data.

---

## 1. Push, run and collect a Kaggle notebook from the terminal

**Question:** Can k2m start code on Kaggle, follow its progress and fetch its output without
the website? What does the Kaggle environment look like from inside?

**Method:** `spikes/kaggle_hello/run_spike.py` pushes a private script kernel with GPU and
internet on, polls `kaggle kernels status` every 15 s, records each distinct status with the
time since the push, and downloads the output. The kernel (`kernel.py`) writes a report of its
environment: Python version, `/kaggle` layout, environment variable names, GPU, internet
access and disk space.

**Run:** 2026-12-09, kernel `eyobnebyou/k2m-spike-hello`, GPU and internet on.

**Results:** the push, status checks and output download all worked from the terminal with no
browser step.

| Seconds after push | Status | Raw output |
|---|---|---|
| 5.4 | `queued` | `eyobnebyou/k2m-spike-hello has status "KernelWorkerStatus.QUEUED"` |
| 22.0 | `complete` | `eyobnebyou/k2m-spike-hello has status "KernelWorkerStatus.COMPLETE"` |

The kernel itself ran in about 2 seconds, so with a 15-second poll interval the `RUNNING`
state was never observed.

**Environment seen by the kernel:**

| Item | Value |
|---|---|
| Python | 3.13.16 |
| OS | Linux 6.18, glibc 2.39 |
| GPU | 2 × Tesla T4, 15 360 MiB each, driver 580.178.04 |
| CUDA | 13.0.3 |
| Working directory | `/kaggle/working` (≈ 20.9 GB free) |
| `/kaggle` contains | `huggingface`, `input`, `lib`, `nbdev`, `src`, `working` |
| `/kaggle/input` | empty (no datasets attached) |
| Internet | reachable, HTTP 200 from PyPI in 0.14 s |
| `KAGGLE_KERNEL_RUN_TYPE` | `Batch` |
| `KAGGLE_URL_BASE` | `https://api.kaggle.com` |
| `KAGGLE_GCP_ZONE` | `us-central1-b` |
| Modal SDK | not installed |
| Secrets-related variables | `KAGGLE_USER_SECRETS_TOKEN`, `KAGGLE_API_V1_TOKEN`, `KAGGLE_DATA_PROXY_TOKEN` (values not recorded) |

**Log format:** `kaggle kernels output` downloads `<slug>.log`, a JSON array of entries such as
`{"stream_name": "stdout", "time": 1.88, "data": "..."}`, where `time` is seconds since the
kernel started.

**Decisions:**

- **Running on Kaggle from the terminal works.** The Kaggle runner (Phase 6) uses
  `kaggle kernels push`, `status` and `output` as tested here.
- **Platform detection** (Phase 5) treats the presence of `KAGGLE_KERNEL_RUN_TYPE` as "running on
  Kaggle". It does not depend on the `/kaggle` folder alone.
- **Status parsing** matches `KernelWorkerStatus.<NAME>` and must not assume every state will be
  seen: short jobs can go from `QUEUED` to `COMPLETE` between two polls. Progress comes from the
  heartbeat file (Phase 5), not from the status.
- **Python 3.13 must be supported.** It is inside k2m's 3.10+ range; CI should add 3.13 to its
  matrix (Phase 10).
- **The kernel has to install its own dependencies.** Modal is not preinstalled, so the generated
  kernel starts with `pip install` of k2m and its extras. The time this adds is measured when the
  Modal spike runs inside Kaggle.
- **Log parsing:** k2m reads the `.log` JSON to show Kaggle output in `k2m logs` (Phase 9).
- **Secrets:** `KAGGLE_USER_SECRETS_TOKEN` is how Kaggle's own secrets client authenticates. Whether
  secrets added on the website are available to CLI-pushed kernels is tested in the token spike.

---

## 2. What Kaggle reports when the code fails

**Question:** What status does a kernel get when the training script raises an error, and does
the output (log and any files written before the crash) still download?

**Method:** `run_spike.py --fail` pushes `kernel_fail.py`, which writes a file, prints a line,
then raises an exception. Same polling and download as spike 1.

**Run:** 2026-12-09, kernel `eyobnebyou/k2m-spike-fail`.

**Results:**

| Seconds after push | Status | Raw output |
|---|---|---|
| 5.4 | `running` | `eyobnebyou/k2m-spike-fail has status "KernelWorkerStatus.RUNNING"` |
| 23.5 | `error` | `eyobnebyou/k2m-spike-fail has status "KernelWorkerStatus.ERROR"` |

- **Files written before the crash are kept.** `before_crash.txt` downloaded normally with
  `kaggle kernels output`, alongside the log.
- **The log has the full traceback** on `stderr`, at the same timestamp as the last `stdout`
  line (1.07 s).
- **Kaggle renames the script.** The traceback shows `/kaggle/src/script.py`, not
  `kernel_fail.py`.
- **Kaggle appends its own output after the script ends:** `SyntaxWarning`s from `mistune` and
  `nbconvert`, then `[NbConvertApp] Converting notebook __script__.ipynb to html` and
  `Writing ... bytes to __results__.html`, between 2.5 and 6 seconds later.

**Decisions:**

- **Checkpoints written before a failure survive** in `/kaggle/working`. Storage outside Kaggle is
  still the source of truth, but this gives a fallback copy.
- **The user's script must not depend on `__file__`** to find neighbouring files on Kaggle, because
  of the rename. The generated kernel will `cd` into a known folder and pass paths explicitly.
- **`k2m logs` filters Kaggle's post-run noise:** `[NbConvertApp]` lines and warnings from
  Kaggle's own packages after the script's last line.
- **Open question:** does a deliberate `sys.exit(75)` also show as `ERROR`? If so, the status alone
  cannot tell "time budget reached, hand off" from "the code crashed". Tested in spike 3.

---

## 3. Does Kaggle distinguish exit codes?

**Question:** k2m's training script exits with code `75` when its time budget runs out. Does
Kaggle report that differently from a crash?

**Method:** `run_spike.py --exit75` pushes `kernel_exit75.py`, which writes a `k2m_exit.json`
marker file (as k2m would) and calls `sys.exit(75)`. The run finished overnight; the status and
output were collected the next morning with `kaggle kernels status` and `kaggle kernels output`.

**Results:**

- **Status:** `eyobnebyou/k2m-spike-exit75 has status "KernelWorkerStatus.ERROR"`, the same as the
  crashing kernel in spike 2.
- **The log does not contain the exit code.** It has the script's one `stdout` line, then only
  Kaggle's own post-run output (`SyntaxWarning`s and `[NbConvertApp]` lines). No traceback, since
  `sys.exit` raises none.
- **The marker file came back intact:** `{"exit_code": 75, "reason": "budget_reached", "step": 1234}`.
- **Results can be collected long after the run.** Status and output were still available about
  13 hours later, so the controller does not need to stay running while Kaggle works.

**Decisions:**

- **The platform status cannot tell k2m whether to hand off.** Every non-zero exit is `ERROR`.
  The run's outcome comes from the `k2m_exit.json` marker instead; see
  [ADR-0002](decisions/0002-run-outcome-from-marker-file.md).
- **The controller can be stopped and resumed** (Phase 8): a run's result is still retrievable
  hours later, so `k2m resume` can pick up a run whose controller was closed.

---

## 4. Can a Kaggle kernel write to a Modal Volume?

**Question:** Can code running on Kaggle save checkpoints straight to a Modal Volume, and how
does the Modal token get into a kernel that was pushed from the terminal?

**Method:** `run_spike.py --modal` pushes `kernel_modal.py`. The kernel:

1. installs the Modal SDK with `pip` and times it;
2. looks for a Modal token in Kaggle Secrets (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) and in
   environment variables, recording only *whether* each was found;
3. uploads a 64 MB file of random bytes to the Modal Volume `k2m-spike`, reads it back, checks the
   SHA-256 matches, and times both directions;
4. writes `report_modal.json`.

**Round 1: no token anywhere.** Kernel version 1, as expected:

- `pip install modal` took **7.7 s** on Kaggle (5.8 s and 6.6 s in later runs).
- With no secrets attached, Kaggle's secrets client fails with
  `ConnectionError: Connection error trying to communicate with service.` rather than a
  "secret not found" message.

**Round 2: Kaggle Secrets, then a push from the terminal.** `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET` were added under *Add-ons → Secrets* in the notebook editor and ticked, then
the kernel was pushed again with `kaggle kernels push`. Result: the same `ConnectionError` for
both, and no token found. This matches a report from another project that the link between a
notebook and its Kaggle Secrets is managed only on the website and is not kept when the notebook
is pushed through the CLI or API. Along the way the website editor created extra kernel versions
(the push in round 2 was version 4), which does no harm.

**Round 3: a private dataset.** `make_secrets_dataset.py` asks for the Modal token (without
echoing it) and uploads it as `k2m_secrets.json` in a private dataset `<user>/k2m-secrets`.
`run_spike.py --modal --secrets-dataset` attaches that dataset through `dataset_sources` in
`kernel-metadata.json`, which is part of every push. The kernel searches `/kaggle/input` for the
file, since the mount path is not guaranteed.

**Round 3 results.** The first round 3 push (kernel version 6, with GPU) stayed in `QUEUED` for
more than 40 minutes, although the account had 29 h 58 min of its 30 h weekly GPU quota left. The
same kernel pushed with `--no-gpu` (version 7) started within 5 seconds and completed in 54
seconds.

| Measurement | Value |
|---|---|
| Token source | private dataset, mounted at `/kaggle/input/k2m-secrets/k2m_secrets.json` |
| Kaggle Secrets | still `ConnectionError` (not used) |
| `pip install modal` | 7.6 s |
| Upload 64 MB to Modal Volume `k2m-spike` | 4.37 s (14.6 MB/s) |
| Download 64 MB back | 4.48 s (14.3 MB/s) |
| Bytes read back | 67 108 864 |
| SHA-256 match | yes |

**Decisions:**

- **Kaggle can save checkpoints straight to a Modal Volume.** This was the largest risk in the
  plan, and the Modal Volume stays the default storage backend.
- **The Modal token reaches Kaggle through a private dataset**, not Kaggle Secrets; see
  [ADR-0003](decisions/0003-modal-token-via-private-kaggle-dataset.md).
- **The dataset mount path was `/kaggle/input/<slug>/`**, but the kernel keeps searching
  `/kaggle/input` instead of assuming it.
- **Checkpoint upload speed is about 14 MB/s.** A 1 GB checkpoint takes about 70 seconds, so the
  time guard (Phase 5) must leave enough time before Kaggle's limit to upload the final checkpoint.
  The safety margin will be based on the measured checkpoint size and upload speed.
- **GPU runs can wait in Kaggle's queue for a long time**, even with quota left. k2m needs a
  `kaggle.queue_timeout_minutes` setting: if a run is still `QUEUED` after that long, the
  controller cancels it and starts on Modal instead (Phase 8).
- **The weekly Kaggle GPU quota was 30 hours** for this account. `k2m status` should show how much
  of it a run has used, where Kaggle exposes it.
- **Kaggle Secrets' `ConnectionError`** is translated into a clear message if k2m ever reads them.

---

## 5. Cancelling, live logs and Kaggle's own time limit

**Question:** The controller needs to (a) stop a Kaggle run that waits too long in the queue,
(b) show what a run is doing while it runs, and (c) know what happens if Kaggle itself stops a
run at a time limit.

**Commands available** in Kaggle CLI 2.2.5 (`kaggle kernels -h`): `list`, `files`, `init`,
`push`, `pull`, `output`, `status`, `logs`, `delete`, `topics`. Relevant findings:

- **There is no cancel command**, and the Python API (`KaggleApi`) has no cancel or stop method
  either. k2m cannot stop a queued or running Kaggle kernel from the terminal.
- **`kaggle kernels logs -f <kernel>` streams live execution logs** from the running session.
- **`kaggle kernels push --timeout SECONDS`** limits a run's time; Kaggle's global maximum still
  applies.
- **`push --accelerator`** selects the hardware, for example `NvidiaTeslaT4` (GPU T4 × 2).
  The P100 is retired; requests for it run on a replacement.
- **`push --no-run`** saves a version without running it.

**Method:** `kernel_ticker.py` prints a JSON line with a timestamp every second for 40 seconds
and updates `ticks.txt` each time.

- `run_spike.py --ticker --no-gpu --follow-logs` streams the log with `logs -f` and records how
  long each tick takes to arrive.
- `run_spike.py --ticker --no-gpu --kaggle-timeout 15` lets Kaggle stop the kernel after
  15 seconds, to see the status it reports and whether `ticks.txt` is kept.

**Results, live logs** (`k2m-spike-ticker` version 1, CPU): all 41 tick lines arrived through
`logs -f` while the kernel ran, one per second and in order, followed by Kaggle's post-run lines;
the stream ended by itself when the run completed (70.9 s after the push). The measured delay
was a constant −0.42 s (−0.31 s for the first line): the Mac's clock was about 0.4 s behind
Kaggle's, and a constant value means lines were not buffered or batched. Delivery is effectively
real time.

**Results, Kaggle's time limit** (version 2, `--timeout 15`):

| Seconds after push | Status |
|---|---|
| 12.9 | `running` |
| 47.0 | `cancel_acknowledged` (`KernelWorkerStatus.CANCEL_ACKNOWLEDGED`) |

- The script ran for about **28 seconds**, not 15: the last log line is tick 27 at 27.9 s.
- The stop is **abrupt**: the log ends at tick 27 with no traceback and none of Kaggle's usual
  post-run lines.
- **Output written before the stop is kept:** `ticks.txt` came back containing `27`.

**Decisions:**

- **No cancel, so k2m must never rely on stopping a Kaggle run.** When a run is stuck in the queue
  past `kaggle.queue_timeout_minutes`, the controller starts Modal anyway and records that the run
  now belongs to Modal (the run lock, Phase 8). If the Kaggle kernel starts later, the first thing
  k2m's wrapper does is check that lock; finding the run owned by Modal, it exits at once without
  training. A late Kaggle start therefore costs a few seconds, never a second copy of training
  writing to the same checkpoints.
- **Live logs:** `k2m run` and `k2m logs --follow` (Phase 9) stream the Kaggle log with
  `kaggle kernels logs -f`, filter Kaggle's post-run lines, and show the latest lines under the
  live status line. Training progress no longer depends on polling the status.
- **Kaggle's `--timeout` is a safety net, not the main stop.** k2m passes it set somewhat above its
  own time budget, so a stuck guard cannot overrun Kaggle's 12-hour session. Because Kaggle's stop
  is abrupt and imprecise (about 13 seconds late here), the normal stop remains k2m's own guard,
  which saves a checkpoint and writes the marker first.
- **`CANCEL_ACKNOWLEDGED` means "stopped by a limit"**, distinct from `ERROR`. With no marker file
  present, the controller treats it like the "no marker" row of ADR-0002: hand off if a recent
  checkpoint exists.

---

## 6. The Modal side of a handoff

**Question:** When the handoff lands on Modal, how long does the function take to start, how fast
can it read the checkpoint Kaggle wrote and write a new one, what hardware does it see, and what
does the caller receive when the function exits with code 75?

**Method:** `modal run spikes/modal_hello/probe.py` (CPU) and `... --gpu` (T4). The probe is
called twice in a row (cold, then warm start). It reads `/spike/blob.bin` from spike 4 out of the
mounted Volume, writes a new 64 MB file and commits the Volume. A third function calls
`sys.exit(75)`.

**First attempt:** `modal run` stopped before running anything with
`InvalidError('Please add a payment method to use T4 GPU functions.')`. Modal checks every
function in an app before running any of them, so one GPU function blocked the CPU test too. The
probe was changed to define a single CPU function and choose the GPU at call time with
`probe.with_options(gpu="T4")`.

**Results, CPU:**

| Measurement | Cold call | Warm call (straight after) |
|---|---|---|
| Call to code running (`startup_seconds`) | 4.23 s | 0.78 s |
| Full round trip | 6.13 s | 2.80 s |
| Read the 64 MB file written from Kaggle | 0.65 s (98.5 MB/s) | 0.06 s (cached) |
| Write 64 MB | 0.07 s | 0.08 s |
| `volume.commit()` | 1.63 s | 2.23 s |

- The file read on Modal was the one written from Kaggle in spike 4; both calls computed the same
  checksum (`d4b1be0616f47ff9…`).
- Environment: Python 3.12.16 (from `Image.debian_slim(python_version="3.12")`), 17 CPUs, no GPU.
  Modal sets `MODAL_IS_REMOTE`, `MODAL_TASK_ID`, `MODAL_REGION`, `MODAL_CLOUD_PROVIDER` and others.
- **Exit codes reach the caller on Modal:** `sys.exit(75)` inside the function was raised in the
  caller as `builtins.SystemExit: 75`, with the container's traceback printed.
- **GPU run:** not done. GPU functions require a payment method on the Modal account (see below).

**Decisions:**

- **The handoff path works end to end:** a checkpoint written from Kaggle is readable on Modal a
  few seconds after the Modal function is called.
- **Modal start-up is fast (about 4 s cold),** so the handoff adds seconds, not minutes, plus the
  image build on first use.
- **Writes on Modal are followed by `volume.commit()`** (about 2 s per 64 MB here) before the
  checkpoint counts as saved; otherwise other machines may not see it. The checkpoint manager
  (Phase 3) and storage backend (Phase 4) do this.
- **Platform detection** treats `MODAL_IS_REMOTE` as "running on Modal".
- **The marker file stays the single source of truth** even though Modal reports exit codes, so
  the controller handles both platforms the same way (ADR-0002).
- **GPU on Modal needs a payment method.** Without one, Modal refuses to run GPU functions at all,
  even with free credit left. `k2m init` (Phase 9) checks this and explains it, and the docs say
  so up front. k2m defines Modal functions without a GPU and applies `modal.gpu` from `k2m.yaml`
  at call time with `with_options`, so a missing payment method fails with a clear message rather
  than blocking unrelated functions.



---

## Deferred

- **Writing to the Hugging Face Hub from Kaggle** (the fallback storage). Deferred to Phase 4,
  where the `hf_hub` backend is built and tested; the token travels the same way as the Modal
  token (ADR-0003).
