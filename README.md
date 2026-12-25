# k2m

[![CI](https://github.com/yeezyyoba/k2m/actions/workflows/ci.yml/badge.svg)](https://github.com/yeezyyoba/k2m/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Status](https://img.shields.io/badge/status-pre--alpha-orange.svg)

**Train on Kaggle's free GPU. When Kaggle stops, carry on with Modal from the last checkpoint, automatically.**

Kaggle gives you a free GPU, but sessions end after 12 hours and weekly quota runs out.
k2m runs your PyTorch training script on Kaggle and keeps checkpoints in storage that
both platforms can reach. When the Kaggle session times out, fails, or runs out of
quota, k2m starts the same script on [Modal](https://modal.com), which loads the latest
checkpoint and continues from the same step.

> **Status: pre-alpha.** k2m is being built in public, phase by phase (see the
> [roadmap](ROADMAP.md)). Today it has its configuration format and the `k2m validate`
> command, and checkpointing that survives a killed process (try
> [`examples/quickstart`](examples/quickstart/)). Checkpoints can be stored in a Modal Volume or a
> Hugging Face repository, and a training script stops itself cleanly before its time budget runs
> out. `k2m kaggle run` (hidden while in testing) runs a project on Kaggle and reports how it
> ended, and `k2m modal run` continues it on Modal. Automatic failover arrives in Phase 8.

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
| `k2m --version`, `k2m validate` | ✅ Done |
| Full-state checkpoints that resume at the same step, with identical results | ✅ Done |
| Modal Volume and Hugging Face Hub storage (Modal verified against the real service) | ✅ Done |
| Self-stop before the platform's time limit, and clean stop on SIGTERM / Ctrl+C | ✅ Done |
| Run on Kaggle from the terminal (no browser) | ✅ Done (`k2m kaggle run`, hidden until Phase 8) |
| Run and resume on Modal, with a spending cap | ✅ Done (`k2m modal run`, hidden until Phase 8) |
| Automatic Kaggle → Modal failover | 🔜 Phase 8 |
| `pip install k2m` | 🔜 Phase 10 |

## Install

k2m is not on PyPI yet. Install it from source:

```bash
git clone https://github.com/yeezyyoba/k2m.git
cd k2m
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
k2m --version
```

## Quick start (what works today)

1. Copy the example config next to your training script:

   ```bash
   cp examples/k2m.example.yaml my-project/k2m.yaml
   ```

2. Edit it. The [configuration reference](docs/config.md) explains every field.

3. Check it:

   ```bash
   k2m validate -c my-project/k2m.yaml
   ```

   A valid file prints a summary of the run. An invalid one lists every problem, for example:

   ```
   Invalid config: k2m.yaml has 2 problem(s):
     - run_name: use 1-50 lowercase letters, digits and hyphens, starting with a letter or digit (for example 'mnist-demo'), got 'BAD NAME'
     - storage: Field required
   ```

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
├── cli/         the `k2m` command (Typer)
├── storage/     where checkpoints live: Modal Volume, Hugging Face Hub, local folder
├── config/      k2m.yaml models and loader (pydantic)
├── errors.py    K2mError and subclasses
├── utils/       shared helpers (retry with backoff)
└── exitcodes.py exit-code contract shared by all components
tests/           pytest suite (100% docstring coverage, ≥85% test coverage enforced)
examples/        example config and the quickstart training script
spikes/          Phase 2 experiments against the real Kaggle and Modal (not packaged)
docs/            documentation site (MkDocs), spike results, decision records, dev log
```

## Documentation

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
- [Roadmap](ROADMAP.md) and [implementation plan](IMPLEMENTATION_PLAN.md)

Build the docs site locally with `pip install -e ".[docs]" && mkdocs serve`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, coding standards and the commit format.

## License

[MIT](LICENSE) © 2026 Eyob Nebyou
