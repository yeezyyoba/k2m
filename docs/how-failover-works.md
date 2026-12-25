# How failover works

`k2m run` trains on Kaggle for as long as Kaggle allows, then moves the run to Modal, which
continues from the last checkpoint. This page explains when it moves, what it saves, and what
happens when things go wrong.

## The course of a run

```
k2m run
   │
   ├─ 1. Check that Modal could take over: price known, image builds, payment method there
   │
   ▼
KAGGLE ── finished ─────────────────────────────────────────────► COMPLETE
   │  ├── your script failed ───────────────────────────────────► FAILED
   │  └── lost without a checkpoint: once more on Kaggle
   │
   │  time budget reached · queued too long · GPU quota used up
   │  · lost after a checkpoint · lost twice
   ▼
MODAL ─── finished ─────────────────────────────────────────────► COMPLETE
   │  ├── your script failed, or no progress since last time ───► FAILED
   │  └── spending cap reached ─────────────────────────────────► CAPPED
   │
   └─ time budget reached: a new Modal call, from the checkpoint

k2m stop, at any point: save, then ─────────────────────────────► STOPPED
```

**Modal is checked first, while you are there.** A handoff can come in the middle of the night. A
missing payment method or a package that does not install shows up in the first minute instead.
The check also builds the image, so the handoff itself takes seconds. Nothing runs on Modal yet.

**A bug in your script does not move to Modal.** It would fail there too, for money.

**A run that stops making progress ends.** If a Modal call ends without getting further than the
attempts before it, k2m stops instead of paying for the same steps again.

## When Kaggle starts late

Kaggle can keep a run in its queue for an hour, and has no command to cancel it. After
`kaggle.queue_timeout_minutes` (default 30), k2m trains on Modal instead. The Kaggle kernel may
still start later, when Modal is half-way through.

That is harmless. Before every start, k2m writes the new attempt's ID to `owner.json`, next to the
checkpoints. The late kernel's `Session` finds another ID there, exits with code 77 and writes
nothing. An attempt that is already training checks again before each save and with each
heartbeat, so it gives way within about a minute.

## Closing the laptop

The *training* never depends on your computer. The *decision to move* does: k2m runs on your
computer, so it can only start Modal while it is running and awake.

- **Ctrl+C, a closed terminal, a restart:** training goes on where it is. `k2m resume` finds the
  same attempt and continues. If Kaggle has ended meanwhile, it moves the run to Modal then.
- **A sleeping laptop:** the move waits until it wakes up. Nothing is lost but time. To keep a Mac
  awake for a run: `caffeinate -i k2m run`.

k2m saves what it has done after every step in `.k2m/runs/<run_name>.json`. Training progress is
not in there: it is in checkpoint storage. If the file is lost, `k2m run` still continues from the
last checkpoint.

## Running it again

| The run is | `k2m run` |
|---|---|
| on Kaggle or Modal | continues to follow it |
| `COMPLETE` | does nothing; change `run_name` to train again |
| `FAILED` | starts on Kaggle again, from the last checkpoint |
| `STOPPED` | the same |
| `CAPPED` | continues on Modal, once `modal.spend_cap_usd` is higher |

## The rules in full

::: k2m.controller.decide
    options:
      members: []
      show_root_heading: false
