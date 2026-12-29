# k2m

[![CI](https://github.com/yeezyyoba/k2m/actions/workflows/ci.yml/badge.svg)](https://github.com/yeezyyoba/k2m/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/k2m.svg)](https://pypi.org/project/k2m/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**Train on Kaggle's free GPU. When Kaggle stops, carry on with Modal from the last checkpoint, automatically.**

Kaggle gives you a free GPU, but sessions end after 12 hours and weekly quota runs out.
k2m runs your PyTorch training script on Kaggle and keeps checkpoints in storage that
both platforms can reach. When the Kaggle session times out, fails, or runs out of
quota, k2m starts the same script on [Modal](https://modal.com), which loads the latest
checkpoint and continues from the same step.

```console
$ k2m run
✓ Modal is ready to take over
✓ Kaggle: running
  │ {"step": 50, "epoch": 3, "loss": 0.1228}
  │ stopping after step 50 (budget_reached); exit code 75
! moving from Kaggle to Modal: time budget reached; continue from step 50
✓ Modal: running
  │ {"device": "cpu", "resumed_from_step": 50}
  │ {"step": 51, "epoch": 3, "loss": 0.2216}
  ...
COMPLETE training finished
Modal cost: less than $0.01 (estimate)
```

*(A real run, shortened. The time budget was set to 20 seconds to show the move.)*

> **New.** Every part is tested, and the move from Kaggle to Modal also on the real platforms, but few people
> use k2m yet. If something goes wrong, please [open an issue](https://github.com/yeezyyoba/k2m/issues).

---

## How it works

```
             your train.py + k2m.yaml
                        │
                        ▼
              ┌───────────────────┐
              │   k2m controller  │  (runs on your machine)
              └─────────┬─────────┘
          1. push & run │                3. on timeout / error / quota:
                        ▼                     start the same script
              ┌───────────────────┐       ┌───────────────────┐
              │  Kaggle notebook  │       │   Modal function  │
              │   (free GPU)      │       │   (paid GPU)      │
              └─────────┬─────────┘       └─────────┬─────────┘
       2. save every N  │                           │ 4. load latest
          steps         ▼                           ▼    checkpoint, continue
              ┌─────────────────────────────────────────────┐
              │  shared checkpoint storage                  │
              │  (Modal Volume or Hugging Face Hub)         │
              └─────────────────────────────────────────────┘
```

A checkpoint holds the **full** training state (model, optimizer, scheduler, mixed-precision
scaler, random-number states, epoch, step and data position), so training continues where it
stopped instead of restarting. Your script also stops itself shortly before Kaggle's limit, so
at most a few steps of work are lost.

## Features

| Feature | Status |
|---|---|
| `k2m.yaml` config with validation and clear error messages | ✅ Done |
| Sign in through the browser, without copying tokens: `k2m login` | ✅ Done |
| Guided setup: `k2m init`, and `k2m check` with a fix for every problem | ✅ Done |
| Full-state checkpoints that resume at the same step, with identical results | ✅ Done |
| Modal Volume and Hugging Face Hub storage (Modal verified against the real service) | ✅ Done |
| Self-stop before the platform's time limit, and clean stop on SIGTERM / Ctrl+C | ✅ Done |
| Run on Kaggle from the terminal (no browser) | ✅ Done |
| Run and resume on Modal, with a spending cap | ✅ Done |
| Automatic Kaggle → Modal failover: `k2m run`, `resume`, `status`, `stop` | ✅ Done |
| Logs, results and past runs: `k2m logs`, `download`, `list` | ✅ Done |
| Survives storage outages, damaged checkpoints and a changed model without losing work | ✅ Done |

## Quick start

You need Python 3.10+, a [Kaggle](https://www.kaggle.com) account with a verified phone number, and a
[Modal](https://modal.com) account. The starter project uses CPUs, so Modal needs no payment method.

```bash
python3 -m venv k2m-env && source k2m-env/bin/activate
pip install "k2m[kaggle,modal]"

k2m login                # connect Kaggle and Modal in your browser, once
k2m init my-project      # writes k2m.yaml and a small train.py that works
cd my-project
k2m check                # is everything ready?
```

`k2m login` opens the sign-in pages for you; there are no tokens to copy. The [quick start](docs/quickstart.md)
explains each step.

When it says `Ready.`:

```bash
k2m run                  # train; moves to Modal by itself if Kaggle stops
k2m download             # get the trained model
```

**Your own script** needs a few lines from k2m around its training loop:
[what to add](docs/quickstart.md#use-your-own-training-script). The [examples](examples/) show a CNN with
mixed precision, a Hugging Face model and a `LightningModule`.

## Commands

| Command | What it does |
|---|---|
| `k2m login` | Connect your Kaggle and Modal accounts in the browser |
| `k2m init` | Set up a project |
| `k2m check` | Is everything ready? |
| `k2m run` | Train on Kaggle, then on Modal if needed. Run it again to continue |
| `k2m resume` | Continue after closing the terminal |
| `k2m status` | Where the run stands, every attempt, and the cost |
| `k2m logs` | The training log, live while it is going |
| `k2m stop` | Save a checkpoint and stop |
| `k2m download` | Get a checkpoint, or only the model's weights |
| `k2m list` | Every run started from this folder |

## Configuration at a glance

```yaml
run_name: mnist-demo
script: train.py
storage:
  backend: modal_volume
  volume: k2m-checkpoints
kaggle:
  time_budget_hours: 11.5   # hand off before Kaggle's 12 h cap
modal:
  gpu: L4
  spend_cap_usd: 25         # stop before Modal costs pass this
```

See [`examples/k2m.example.yaml`](examples/k2m.example.yaml) for every option.

## Bring your own accounts

k2m never shares credentials. Each user runs training on their own Kaggle account (their own
free quota) and their own Modal account (their own credit), with tokens kept on their own
machine.

## Project layout

```
src/k2m/
├── session.py   Session: what a training script uses (resume, save, stop in time)
├── ckpt/        checkpoints: save and resume the full training state
├── runtime/     platform detection, time budget, stop signals, heartbeat, exit marker
├── kaggle/      run on Kaggle: credentials, packing, push, follow, outcome
├── modal_runner/  run on Modal: cost and cap, data, image, launch, follow, outcome
├── controller/  k2m run: the failover rules, saved state and main loop
├── cli/         the `k2m` command (Typer)
├── storage/     where checkpoints live: Modal Volume, Hugging Face Hub, local folder
├── config/      k2m.yaml models and loader (pydantic)
├── errors.py    K2mError and subclasses
├── templates/   the training script `k2m init` writes
├── checks.py    k2m check
├── results.py   k2m logs, download and list
├── utils/       shared helpers (retry with backoff, safe file writing)
└── exitcodes.py exit-code contract shared by all components
scripts/         for maintainers: ship a change, release, test like a new user
tests/           pytest suite (100% docstring coverage, ≥85% test coverage enforced)
examples/        MNIST, Hugging Face, Lightning, and every way a run can move
spikes/          Phase 2 experiments against the real Kaggle and Modal (not packaged)
docs/            documentation site (MkDocs), spike results, decision records, dev log
```

## Documentation

- [Quick start](docs/quickstart.md)
- [Questions and problems](docs/faq.md)
- [Limitations](docs/limitations.md)
- [How failover works](docs/how-failover-works.md)
- [Checkpoint guide](docs/modules/ckpt.md) and [checkpoint format](docs/checkpoint-format.md)
- [Storage guide](docs/modules/storage.md)
- [Runtime guide](docs/modules/runtime.md): the `Session`, time budgets, stop signals, the exit marker
- [Kaggle guide](docs/modules/kaggle.md): running on Kaggle from the terminal
- [Modal guide](docs/modules/modal.md): running on Modal, and the spending cap
- [Configuration reference](docs/config.md)
- [CLI reference](docs/cli.md)
- [Spike results](docs/spikes.md): what was tested against the real Kaggle and Modal
- [Architecture decision records](docs/decisions/)
- [Development log](docs/dev-log/)
- [Changelog](CHANGELOG.md) and [how releases work](docs/releasing.md)
- [Roadmap](ROADMAP.md) and [implementation plan](IMPLEMENTATION_PLAN.md)

Build the docs site locally with `pip install -e ".[docs]" && mkdocs serve`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, coding standards and the commit format.

## License

[MIT](LICENSE) © 2026 Eyob Nebyou
