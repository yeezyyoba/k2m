# Spike results

Phase 2 tests the assumptions k2m depends on against the real Kaggle and Modal before
anything is built on them. Each section records the question, how it was tested, what
happened, and the decision it leads to. The spike scripts live in
[`spikes/`](https://github.com/yeezyyoba/k2m/tree/main/spikes).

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
marker file (as k2m would) and calls `sys.exit(75)`.

**Results:** *pending.*

**Decisions:** *pending.*

---

## Still to test

- What status Kaggle reports for a kernel that is cancelled, and whether the CLI can cancel one.
- Whether a Kaggle kernel can write to a Modal Volume, and to the Hugging Face Hub.
- How to get a Modal or Hugging Face token into a kernel pushed from the CLI.
- Modal cold-start time and Volume read/write speed.
