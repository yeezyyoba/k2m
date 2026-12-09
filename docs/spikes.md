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

**Results:** *pending first run.*

| Seconds after push | Status | Raw output |
|---|---|---|
| | | |

**Environment seen by the kernel:** *pending.*

**Decisions:** *pending.*

---

## Still to test

- What status Kaggle reports for a kernel that raises an error, and for one that is cancelled.
- Whether a Kaggle kernel can write to a Modal Volume, and to the Hugging Face Hub.
- How to get a Modal or Hugging Face token into a kernel pushed from the CLI.
- Modal cold-start time and Volume read/write speed.
