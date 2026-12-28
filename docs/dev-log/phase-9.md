# Phase 9: Commands, examples and docs

- **Dates:** 2026-12-26
- **Branch:** `phase-9-cli-docs`
- **Goal:** someone who has never seen k2m can install it and finish a run.

## What was built

- `k2m init` and `k2m check` (`k2m.cli.setup_cmd`, a module). `k2m.checks.run_checks` (a function) runs every
  check and gives each result as it comes; `k2m.project` (a module) writes the config.
- `k2m/templates/train.py` (a file): the script `k2m init` puts in an empty folder.
- `k2m logs`, `k2m download` and `k2m list` (`k2m.cli.results_cmd` and `k2m.results`, modules).
- `k2m.ckpt.catalog` (a module): finds checkpoints without PyTorch.
- Examples: `mnist`, `text-classifier` and `lightning`.
- Docs: quick start, questions and problems, limitations. The README now starts with a real run.

## Problems found by acting like a new user

- **k2m did not start without PyTorch.** On a clean machine, even `k2m --version` failed with
  `No module named 'torch'`. Every environment so far, CI included, had PyTorch for the tests, so nothing
  noticed. Finding checkpoints and writing files are now separate from saving and loading them, and a
  test runs k2m with PyTorch blocked.
- **A run could lose its progress when moving from a CPU to a GPU.** A `GradScaler` that is switched off
  saves an empty state, and one that is switched on refuses to load it. k2m took that for a damaged
  checkpoint. Found while writing the MNIST example.
- **Fabric's data loader breaks exact resumes.** `fabric.setup_dataloaders()` sets the sampler's epoch
  itself, counting from 0 after a resume. The test that compares a resumed run with a whole one caught
  it. The example does without the wrapper and says why.

- **The live Kaggle log garbled everything but English.** Progress bars showed as `âââ`, and Amharic would
  have too: the Kaggle CLI reads the live log as Latin-1. k2m now turns it back. Seen in the first real run
  of the Hugging Face example.

## Changes from the plan

- **`k2m check` is new.** The plan had the checks in `k2m init` only, but nobody passes all of them the first
  time, so they need a command to repeat.
- **`k2m cancel` is `k2m stop`,** built in Phase 8.
- **Lightning means Fabric, not `Trainer`.** The Trainer owns the loop, so k2m could not stop inside it.
- **No animated picture in the README.** It shows the text of a real run, which can be searched and copied.

## Done-when check

- [x] A clean environment without PyTorch: install, `k2m init`, `k2m check`
- [x] Each example, stopped half-way and resumed, ends with the same model as a run that was not stopped
  (local storage; made-up data in place of the two downloads)
- [x] On the real platforms: a project made by `k2m init` finishes, and `k2m logs`, `download` and `list` work
- [x] On the real platforms: the MNIST, text classifier and Lightning examples finish on Kaggle (test
  accuracy 99.1%, 76.5% and 89.9%)
- [ ] After the release: someone else follows the README on their own computer and finishes a run
