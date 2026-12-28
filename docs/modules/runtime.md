# Runtime and the `Session`

A training script uses k2m through one object, the `Session` (`k2m.session.Session`, a class).
It resumes from the last checkpoint, saves on schedule, and **stops the script on its own**
before the platform kills it. It also leaves two small files in storage that tell the controller
what happened: `heartbeat.json` (progress so far) and `k2m_exit.json` (how the run ended).

This page explains what the session does and why. The
[API reference](../reference/runtime.md) lists every parameter.

## Using it

```python
from k2m.session import Session

with Session.from_config("k2m.yaml") as session:
    info = session.resume_or_start(
        model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, loader=loader
    )
    if session.already_finished:
        raise SystemExit(0)            # this run was completed earlier; nothing to do

    step = info.step
    for epoch in range(info.epoch, epochs):
        sampler.set_epoch(epoch)
        consumed = info.samples_in_epoch if epoch == info.epoch else 0
        for batch in loader:
            ...                        # forward, backward, optimizer.step()
            step += 1
            consumed += batch_size
            session.step(step, epoch=epoch, samples_in_epoch=consumed,
                         metrics={"loss": loss.item()})

    session.finish(step=step, epoch=epochs)
```

[`examples/quickstart/train.py`](https://github.com/yeezyyoba/k2m/blob/main/examples/quickstart/train.py)
is a complete, runnable version that needs no config file.

Four calls:

| Call | What it does |
|---|---|
| `with Session...` | Starts listening for stop signals. If the code inside raises, records the crash in `k2m_exit.json`, then lets the error through. |
| `resume_or_start()` | Loads the newest valid checkpoint (or starts fresh). Reads `k2m_exit.json`: if the run already finished, sets `already_finished`; otherwise removes the old marker, because this run is now the live one. |
| `step()` | Call after **every** optimizer step. Saves when one is due, writes the heartbeat, and stops the script if time is nearly up or a stop signal arrived. |
| `finish()` | Saves a final checkpoint (unless this step was just saved) and writes a "finished" marker. |

## Where the script is running

`k2m.runtime.detect.detect_platform()` (a function) reads environment variables:

| Variable | Means | Found by |
|---|---|---|
| `K2M_PLATFORM` | an explicit override: `kaggle`, `modal` or `local` | set by you or by tests |
| `KAGGLE_KERNEL_RUN_TYPE` | Kaggle (`Batch` for a pushed run) | spike 1 |
| `MODAL_IS_REMOTE` | inside a Modal container | spike 6 |

Anything else is `local`. The platform decides the default time budget and is recorded in each
checkpoint's manifest and in the marker.

## Stopping before the time budget

Kaggle kills a run at 12 hours, and that kill gives no warning and no chance to save (spike 5).
Modal ends a function call at 24 hours. So the script must stop **itself**, early enough to save.

The `TimeGuard` (`k2m.runtime.guard.TimeGuard`, a class) keeps the clock. After each step it
compares the time left with what stopping will need:

```
reserve = slowest of the last 50 steps + longest save so far + safety margin
stop when: time left <= reserve
```

- **Budget.** `kaggle.time_budget_hours` (default 11.5) and `modal.time_budget_hours` (default
  23.5) in `k2m.yaml`. A local run has no budget unless you give one.
- **Slowest recent step, not the average.** The next step can be as slow as the slowest recent
  one, and it must finish before the save starts. Only the last 50 steps count, so a slow first
  step (compilation, data caching) does not shorten the whole run.
- **Longest save.** Saving uploads the checkpoint to storage, which for a large model over a slow
  link can take minutes. The guard learns this from real saves.
- **Safety margin.** `checkpoint.safety_margin_seconds` (default 120) absorbs a slow upload or a
  pause. Raise it if your saves vary a lot.

When the guard trips, `step()` saves (unless that step was just saved), writes the heartbeat and
the marker, and exits with code **75** ("budget reached; resume elsewhere"). The clock starts
when the session is created, so time spent importing and loading data before that counts against
the budget only through the margin. Create the session early.

!!! warning "Do not catch `SystemExit`"
    The session stops the script by raising `SystemExit`. A bare `except:` or
    `except BaseException:` around the training loop would swallow it and keep training until the
    platform kills the run, losing everything since the last checkpoint.

## Stop signals

Modal sends `SIGTERM` before it shuts a container down, and you may press Ctrl+C (`SIGINT`) on a
local run. Saving inside a signal handler is unsafe: the handler can run half-way through an
optimizer step, when the model and optimizer disagree. So `StopRequest`
(`k2m.runtime.signals.StopRequest`, a class) only **records** the signal, and the next `step()`
call saves at a consistent point and exits with code **76**.

A second signal means "stop now": the original handler is put back and the signal delivered
again, so a stuck save can still be interrupted. Python allows signal handlers only in the main
thread; elsewhere the session logs a warning and runs without them.

## The heartbeat

`Heartbeat` (`k2m.runtime.heartbeat.Heartbeat`, a class) writes `<run_name>/heartbeat.json`:

```json
{"metrics": {"loss": 0.31}, "platform": "kaggle", "step": 1200, "updated_unix": 1765459200.0}
```

Kaggle's own status only says "running", so the controller reads this file to show
progress and to notice a run that has stopped moving. Writes happen at most every
`checkpoint.heartbeat_seconds` (default 60), plus once at every stop. A failed write is logged
and training continues.

## The exit marker

`<run_name>/k2m_exit.json` records how the run ended. Kaggle reports every non-zero exit as
`ERROR`, so this file, not the platform status, is how the controller tells a deliberate handoff
from a crash ([ADR-0002](../decisions/0002-run-outcome-from-marker-file.md)).

```json
{"exit_code": 75, "finished_unix": 1765500000.0, "message": "stopped after step 4120",
 "platform": "kaggle", "reason": "budget_reached", "schema_version": 1, "step": 4120}
```

| `exit_code` | `reason` | Written when | Controller then |
|---|---|---|---|
| 0 | `finished` | `finish()` | reports success |
| 1 | `error` | your code raised inside the `with` block | reports the error, does not retry |
| 75 | `budget_reached` | the time guard tripped | resumes on the next platform |
| 76 | `interrupted` | SIGTERM, Ctrl+C | resumes on the next platform |

`step` is the newest checkpoint that exists, which is where the next run continues. On Kaggle
the marker is also copied to `/kaggle/working/`, so it comes back with the run's output even if
the storage upload failed. A marker that cannot be written is logged, never raised: the exit code
still reaches the platform.

## One attempt at a time

k2m gives every start an attempt ID and writes it to `<run_name>/owner.json` before starting. The
`Session` compares it with its own at the start, before every save and with every heartbeat. If a
newer attempt has taken over, it exits with code **77** and writes nothing. If the file asks it to
stop, it saves and exits with code **76**. A script you start by hand has no attempt ID and is
never stopped this way. See [ADR-0009](../decisions/0009-newest-attempt-owns-the-run.md).

## Testing your script locally

Run with a tiny budget and check the exit code, then run again:

```bash
python examples/quickstart/train.py --ckpt-dir runs/qs --budget-seconds 2 --step-delay 0.05
echo $?            # 75
cat runs/qs/k2m_exit.json
python examples/quickstart/train.py --ckpt-dir runs/qs     # continues and finishes
python examples/quickstart/train.py --ckpt-dir runs/qs     # {"already_finished": true, ...}
```

`tests/test_budget_handoff.py` does exactly this and checks that every step's loss matches a
run that was never stopped. It also sends `SIGTERM` part-way and checks for exit code 76.

## When storage cannot be reached

Each storage call is already tried several times. If it still fails:

| When | What happens |
|---|---|
| At the start | The script stops with the error. Nothing was trained yet, and starting from step 0 would be wrong. |
| At a periodic save | Training goes on. The save is tried again every minute; after half an hour without one, the script stops with the error. |
| At the save before stopping | The run still ends in an orderly way and continues from the checkpoint before. |
| When deleting old checkpoints | Only a warning. The new checkpoint is safe. |
