# Running on Kaggle

The `k2m.kaggle` package runs a training script on Kaggle from the terminal, with no browser.
This page explains what happens and why. The [API reference](../reference/kaggle.md) lists
every function; [examples/kaggle](https://github.com/yeezyyoba/k2m/tree/main/examples/kaggle)
is a working example.

```bash
k2m login                          # once: sign in, and give Kaggle a storage token
k2m kaggle run -c k2m.yaml         # check, pack, push, follow, report
```

## Before the first run

| Needed | Where | Why |
|---|---|---|
| Kaggle CLI | `pip install "k2m[kaggle]"` | k2m drives Kaggle through it |
| Kaggle sign-in | `k2m login`, or a token in `~/.kaggle/access_token` (`chmod 600`) or `KAGGLE_API_TOKEN` | k2m acts as you |
| Kaggle username | `kaggle.username` in `k2m.yaml` | a token file does not include it; a browser sign-in does |
| Storage token on Kaggle | `k2m login`, or `k2m kaggle secrets` by hand | Kaggle must write checkpoints to your storage |
| Storage that Kaggle can reach | `storage.backend: modal_volume` or `hf_hub` | a `local` folder is on your machine only |

The older `kaggle.json` and `KAGGLE_USERNAME`/`KAGGLE_KEY` also work. k2m never reads the
Kaggle token itself; it checks that one exists and lets the Kaggle CLI use it.

## What `k2m kaggle run` does

1. **Checks, before anything is uploaded** (`runner.KaggleRunner.prepare`, a method):
   Kaggle is enabled, storage can be reached from Kaggle, credentials and username exist, one
   cheap call proves the token works, and the secrets dataset exists.
2. **Uploads data if it changed** (`dataset.sync_data`, a function): `data.local_path` goes to
   a private dataset `<you>/k2m-<run_name>-data`. k2m hashes the folder and remembers the hash
   of the last upload in `.k2m/state.json`, so unchanged data is not uploaded again.
   `data.kaggle_dataset` attaches an existing dataset instead.
3. **Packs one kernel script** (`package.kernel_script`, a function): the code that runs on
   Kaggle, the run's settings, and a compressed copy of the project folder plus k2m itself.
   See [ADR-0007](../decisions/0007-code-travels-inside-the-kernel-script.md) for why.
4. **Pushes it** (`kernel.push`, a function) as a new version of the private kernel
   `<you>/k2m-<run_name>`, with internet on, the secrets and data datasets attached,
   `--accelerator NvidiaTeslaT4` for GPU runs, and Kaggle's `--timeout` set 20 minutes above the
   time budget as a safety net.
5. **Follows it** (`status.wait_until_stopped`, a function). A status line redraws every second
   with the state and the time since the push. Once the kernel runs, its log streams below
   (`kaggle kernels logs -f`, spike 5).
6. **Collects and decides** (`runner.KaggleRunner.collect`, a method): downloads the output and
   log to `.k2m/kaggle/<run_name>/output-v<version>-<time>/`, reads the exit marker, finds the
   newest checkpoint, and reports the outcome.

## What runs on Kaggle

The kernel script runs `entry.main` (a function in `k2m/kaggle/entry.py`, which uses only the
standard library because nothing is installed yet):

1. Unpacks the project to `/tmp/k2m-project`, not `/kaggle/working`, whose contents Kaggle keeps
   and k2m downloads.
2. Finds `k2m_secrets.json` under `/kaggle/input` and puts its values in the environment.
3. Finds the data dataset and sets `K2M_DATA_DIR` to its folder. Read your data from there:
   `os.environ.get("K2M_DATA_DIR", "data")` works on your machine and on Kaggle.
4. Installs what storage needs (`modal` or `huggingface_hub`) and your `requirements`.
5. Runs your script with k2m's bundled source on `PYTHONPATH` and `K2M_CONFIG` pointing at the
   config, so `Session.from_config()` finds it.
6. If your script wrote no exit marker, writes one from its exit code. If steps 1–4 failed, the
   marker says exit code 2, a k2m problem, not yours.

Lines starting with `[k2m]` in the log come from this code.

## Outcomes

Kaggle reports a handoff and a crash the same way (`ERROR`, spike 3), so the outcome comes
from the exit marker ([ADR-0002](../decisions/0002-run-outcome-from-marker-file.md)).

| Outcome | When | Exit code |
|---|---|---|
| `COMPLETE` | the marker says 0, or there is no readable marker and Kaggle says `complete` (which only ever means exit code 0) | 0 |
| `HANDOFF` | the marker says 75 or 76, or there is no marker but a checkpoint was written during this run | 75 |
| `USER_ERROR` | the marker says 1 or another code from your script | 1 |
| `K2M_ERROR` | the marker says 2, or Kaggle stopped the run before any marker or checkpoint | 2 |

There are two copies of the marker. The one downloaded from `/kaggle/working` always belongs to
this run. The one in storage carries more detail, such as the checkpoint step, but counts only
if it was written after the push, so a marker left over from an earlier run is never mistaken
for this one's.

## What is packed

The folder holding `k2m.yaml`, except: version control, virtual environments, caches, `runs/`,
`.k2m/`, checkpoint files (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), `.env` and Kaggle
credentials. Add your own patterns to a `.k2mignore` file, one glob per line. Symbolic links are
skipped. The packed project must stay under 5 MB; large files belong in `data.local_path`.

The pack is reproducible: the same files give the same bytes, and its SHA-256, shown when
packing and written at the top of the kernel script, identifies exactly what ran.

## Network problems

Reading from Kaggle (status, output, the access check) is retried with growing waits when the
connection drops, Kaggle limits requests or a call times out. While following a run, up to 10
failed checks in a row are tolerated, since a run lasts hours. A push is never retried: if the
connection drops during a push, Kaggle may have saved the new version anyway, and a retry
could start a second one.

## Known limits

- **Kaggle has no cancel command** (spike 5). Ctrl+C stops k2m's waiting, not the kernel.
  `k2m stop` asks the training script itself to stop.
- **Kaggle can keep a run queued for a long time**, even on CPU and with quota left. `k2m run`
  moves to Modal after `kaggle.queue_timeout_minutes`
  ([how](../how-failover-works.md#when-kaggle-starts-late)).
- **The kernel is always private** and always has internet access, which it needs to reach
  storage and install packages.
