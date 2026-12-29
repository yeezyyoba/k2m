# Running on Modal

The `k2m.modal_runner` package runs a training script on Modal, or continues one that Kaggle
handed off. The [API reference](../reference/modal.md) lists every function.

```bash
k2m login                         # once: sign in
k2m modal run -c k2m.yaml         # start or resume, and follow
```

## Before the first run

| Needed | How | Why |
|---|---|---|
| Modal SDK | `pip install "k2m[modal]"` | k2m drives Modal through it |
| Modal sign-in | `k2m login`, or `modal setup` | writes `~/.modal.toml` |
| Payment method on Modal | modal.com → Settings | Modal refuses GPU functions without one (spike 6). `modal.gpu: none` works without. |
| `HF_TOKEN` in the terminal | only for `storage.backend: hf_hub` | sent to the container as a Modal secret |

## Continuing a Kaggle run

There is no import step. Kaggle and Modal use the same `run_name` in the same storage, so the
`Session` on Modal finds the newest checkpoint and continues from it. `resumed_from_step` in the
example's log shows the step Kaggle stopped at.

## What `k2m modal run` does

1. **Checks** (`runner.ModalRunner.prepare`, a method): Modal can reach the storage, the GPU's
   price is known, no earlier call of this run is still going (two would write the same
   checkpoints), and the spending cap has room.
2. **Copies data if this version is new** (`data_sync.sync_folder`, a function) to the Volume
   `k2m-<run_name>-data`, in a folder named after the hash of its contents. With only
   `data.kaggle_dataset`, k2m first downloads it to `.k2m/data/` on your computer. The script
   finds the folder in `K2M_DATA_DIR`, as on Kaggle.
3. **Packs the project** as for Kaggle ([ADR-0007](../decisions/0007-code-travels-inside-the-kernel-script.md)).
4. **Deploys and starts** (`launcher.Launcher`, a class): an app `k2m-<run_name>` with one
   function, then one call to it. The image has PyTorch, k2m's needs and your `requirements`.
   Modal caches it, and your code is not part of it, so only the first run and changed
   requirements cause a build.
5. **Follows** the call. The status line shows the latest step (from the heartbeat) and the
   estimated cost, with the log streaming below.
6. **Decides the outcome** from the exit marker and the newest checkpoint, as on Kaggle
   ([ADR-0002](../decisions/0002-run-outcome-from-marker-file.md)).

## Closing the laptop

The call belongs to Modal, not to your terminal. Ctrl+C, a closed lid or a lost connection stops
the *following*, not the training. From any terminal in the same project folder:

```bash
k2m modal status -c k2m.yaml      # running? which step? what has it cost?
k2m modal attach -c k2m.yaml      # follow it again
k2m modal stop -c k2m.yaml        # save a checkpoint, then stop
```

k2m knows the call from `.k2m/modal/<run_name>/calls.json`, so do not delete that file while a
run is going.

## The spending cap

`modal.spend_cap_usd` covers **all Modal calls of a run together**. k2m turns what is left of it
into a time limit when it starts a call:

```
time limit = smaller of  time_budget_hours
                         (spend_cap_usd - already spent) / price per second
```

The training script enforces that limit itself, with the same time guard that stops it before
Kaggle's 12 hours, so the cap holds while your computer is asleep. It saves a checkpoint and the
run ends with `CAP_REACHED`. Raise the cap and run the command again to continue.

What to know about the estimate:

- **It uses Modal's list prices**, read on the date in `cost.PRICES_AS_OF`. If a price changed,
  set `modal.gpu_usd_per_hour`. A GPU k2m has no price for is refused without that setting.
- **It includes CPU and memory**, which Modal bills on top of the GPU. The container cannot use
  more than `modal.cpu` and `modal.memory_gb`.
- **It counts from the launch**, including any wait for a GPU, so it tends to be too high.
- **It does not know about** free credits, storage or image builds. modal.com has the real bill.
- **A stuck script** that never reports a step cannot stop itself. Modal then ends the call 10
  minutes after the limit.

## Preemption

Modal may take a container away and start the same call again on another machine. k2m passes the
warning on to the training script, which saves at the end of its step. The new container resumes
from there, and the deadline does not move.

## Outcomes

| Outcome | When | Exit code |
|---|---|---|
| `COMPLETE` | training finished | 0 |
| `HANDOFF` | time budget reached, stopped by a signal, or the container was lost after a checkpoint | 75 |
| `CAP_REACHED` | the spending cap stopped it, after a checkpoint | 75 |
| `USER_ERROR` | your script failed | 1 |
| `K2M_ERROR` | k2m or Modal failed before any checkpoint | 2 |
