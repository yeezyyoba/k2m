# Changelog

All notable changes to k2m are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and k2m uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). What counts as a breaking change is in
[How releases work](docs/releasing.md#version-numbers).

## [Unreleased]

## [1.0.0] - 2026-12-29

The first release. k2m trains a PyTorch script on Kaggle's free GPU and, when Kaggle stops, continues on
[Modal](https://modal.com) from the last checkpoint.

### Running

- **`k2m run`** starts on Kaggle and moves to Modal by itself when Kaggle runs out of time or quota, loses the
  run, or keeps it in its queue too long. It checks that Modal could take over before it starts.
- `k2m resume`, `status`, `stop`, `logs`, `download` and `list` for everything around a run. Training goes on
  when the terminal is closed.
- `k2m init` sets up a project, with a small training script if there is none. `k2m check` shows every setup
  problem at once, each with its fix.
- A spending cap for Modal, which stops the run with a checkpoint before the estimated cost passes it.
- Two platforms never train the same run at once: a Kaggle kernel that starts late sees that it was replaced and
  stops.

### Checkpoints

- The full state: model, optimizer, scheduler, gradient scaler, random numbers and the position in the data. A
  resumed run gives exactly the same model as an uninterrupted one on the same kind of machine.
- Scripts stop themselves, and save, before the platform's time limit and on SIGTERM.
- Kept in a Modal Volume, a private Hugging Face repository or a local folder.
- Every file has a checksum. If the newest checkpoint is damaged, the one before it is used.
- Training goes on when storage cannot be reached for a while, and saves as soon as it can.
- If no checkpoint can be loaded, for example because the model was changed, the run stops and says so. It never
  quietly starts again from the beginning.

### Good to know

- Python 3.10 to 3.14, on macOS and Linux. PyTorch is not needed on your own computer.
- Examples: MNIST with mixed precision, a Hugging Face model, a `LightningModule` with Fabric.
- [What k2m cannot do](docs/limitations.md): `transformers.Trainer`, `lightning.Trainer`, several processes and
  notebooks, among others.

How k2m was built, step by step, is in the [development log](docs/dev-log/index.md).
