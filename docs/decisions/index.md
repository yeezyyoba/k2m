# Architecture decision records

An Architecture Decision Record (ADR) captures one significant design decision: the problem,
the options considered, what was chosen, and what follows from it. ADRs are never edited after
they are accepted; a later ADR that changes a decision marks the earlier one as superseded.

To add one, copy [`0000-template.md`](0000-template.md) to the next number and fill it in.

| # | Title | Status |
|---|---|---|
| [0001](0001-project-structure-and-tooling.md) | Project structure and tooling | Accepted |
| [0002](0002-run-outcome-from-marker-file.md) | Read a run's outcome from a marker file, not the platform status | Accepted |
| [0003](0003-modal-token-via-private-kaggle-dataset.md) | Deliver the Modal token to Kaggle through a private dataset | Accepted |
| [0004](0004-checkpoint-contents-and-safe-loading.md) | What a checkpoint contains, and loading it safely | Accepted |
| [0005](0005-storage-layer.md) | Checkpoints are written through a small storage interface | Accepted |
| [0006](0006-stop-before-the-budget.md) | The training script stops itself before the time budget | Accepted |
| [0007](0007-code-travels-inside-the-kernel-script.md) | The project's code travels inside the kernel script | Accepted |
| [0008](0008-detached-modal-calls-with-a-deadline.md) | Modal calls are detached, and the spending cap is a deadline inside them | Accepted |
| [0009](0009-newest-attempt-owns-the-run.md) | The newest attempt owns the run | Accepted |
| [0010](0010-sign-in-with-the-platforms-own-commands.md) | Sign in with the platforms' own commands | Accepted |
