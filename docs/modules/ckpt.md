# Checkpoints (`k2m.ckpt`)

`k2m.ckpt` saves the **complete** training state at regular steps and restores it, so a run
that stops (a Kaggle time limit, a crash, `kill -9`) continues exactly where it left off, on
the same machine or another one.

It is the part of k2m that runs **inside your training script**. Everything else in k2m (the
Kaggle and Modal runners, the controller) exists to start that script somewhere and let it
resume.

## Quick start

```python
import torch
from torch.utils.data import DataLoader

from k2m.ckpt.manager import Checkpointer
from k2m.ckpt.sampler import ResumableSampler

sampler = ResumableSampler(len(dataset), seed=42)
loader = DataLoader(dataset, batch_size=32, sampler=sampler, generator=torch.Generator())

ckpt = Checkpointer("checkpoints", every_steps=500, keep_last=3)  # a local folder
# or, in a k2m run, a remote storage with one folder per run:
# ckpt = Checkpointer(make_storage(config.storage), prefix=config.run_name, ...)
info = ckpt.resume_or_start(
    model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, loader=loader
)

step = info.step
for epoch in range(info.epoch, epochs):
    sampler.set_epoch(epoch)
    consumed = info.samples_in_epoch if epoch == info.epoch else 0
    for batch in loader:
        loss = train_step(batch)
        step += 1
        consumed += len(batch[0])
        if ckpt.should_save(step):
            ckpt.save(step=step, epoch=epoch, samples_in_epoch=consumed, metrics={"loss": loss})
```

A complete, runnable version is
[`examples/quickstart/train.py`](https://github.com/yeezyyoba/k2m/blob/main/examples/quickstart/train.py).

## What gets saved

| Saved | Why it matters |
|---|---|
| Model weights | Obviously |
| Optimizer state | Adam's moment estimates; without them the loss jumps after a resume |
| LR scheduler state | Otherwise the schedule (including warm-up) restarts |
| Mixed-precision `GradScaler` | Otherwise the loss scale resets and steps get skipped |
| Python, NumPy, PyTorch and CUDA random states | Same dropout masks, augmentations and data order |
| Step, epoch, samples used in the epoch | No samples repeated or skipped |
| Your own `extra` values | e.g. the best validation loss so far |

The reasons behind these choices are in
[ADR-0004](../decisions/0004-checkpoint-contents-and-safe-loading.md). The file layout is
specified in [Checkpoint format](../checkpoint-format.md).

## Rules for an exact resume

Follow these and a resumed run produces **exactly** the same losses as a run that never
stopped. The test suite checks this by killing a real training process with `SIGKILL` and
restarting it.

1. **Use `ResumableSampler`**, not `shuffle=True`. Its order is rebuilt from `(seed, epoch)`, so
   it can skip the samples already used.
2. **Give the `DataLoader` its own generator:** `DataLoader(..., generator=torch.Generator())`.
   Otherwise, starting to iterate the loader draws a number from PyTorch's global random
   generator, and because a resumed run starts iterating mid-epoch, every random number after
   the resume point changes. Pass `loader=` to `resume_or_start` and k2m warns if you forget.
3. **Count the samples you actually trained on** and pass them as `samples_in_epoch`. The
   sampler cannot know: a `DataLoader` with workers fetches indices ahead of time.
4. **Call `sampler.set_epoch(epoch)` at the start of every epoch**, including the first one after
   resuming; that call keeps the mid-epoch position.
5. **Make the rest of training deterministic** if you need bit-for-bit equality
   (`torch.use_deterministic_algorithms(True)`). Without it, a resume is still correct, just not
   bit-identical; the same is true of two runs that were never stopped.

When the number of GPUs differs between save and resume (Kaggle's two T4s, then one GPU on
Modal), the CUDA random states that fit are restored and a warning is shown.

## How saving stays safe when a process is killed

- `state.pt` is written to a temporary file, flushed to disk with `fsync`, then renamed into
  place. A rename is atomic, so there is never a half-written `state.pt`.
- `manifest.json` is written **after** `state.pt`, with its size and SHA-256. A folder without a
  valid manifest is treated as unfinished and ignored, then deleted at the next save.
- When resuming, checkpoints are tried newest first. One whose checksum does not match is
  skipped with a warning (`skipping checkpoint step-…: … is corrupted`) and the previous one is
  used, which is why keeping at least two checkpoints (`keep_last >= 2`) is recommended.
- If there are checkpoints but **none** can be loaded, that is an error, not a fresh start. The usual reason is a
  changed model, and starting again would silently give up the run. The same goes for storage that cannot be
  read: it is never mistaken for storage without checkpoints.
- Checkpoints are loaded with `torch.load(weights_only=True)`, which cannot run code hidden in a
  tampered file. The price: `extra` may only hold tensors, numbers, strings, lists and dicts.

## Where checkpoints are stored

`Checkpointer` takes a [storage backend](storage.md) (a Modal Volume, a Hugging Face repository
or a local folder) or simply a folder path. With `prefix`, each run keeps its checkpoints in its
own folder, so one storage holds many runs. Files are written locally first, then uploaded with
the manifest last; an upload cut off half-way leaves a checkpoint without a manifest, which is
ignored ([ADR-0005](../decisions/0005-storage-layer.md)).

## Retention

After every save, the `Checkpointer` keeps the `keep_last` newest complete checkpoints and
deletes older ones and unfinished leftovers. Folders whose names do not look like
`step-0000001500` are never touched.

## API

See the [API reference](../reference/ckpt.md) for every class and function.
