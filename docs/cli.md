# CLI reference

k2m is used through the `k2m` command. Where the command is not on your `PATH` (for example
inside a notebook), `python -m k2m` does the same thing.

## Global options

| Option | Description |
|---|---|
| `--version`, `-V` | Print the installed k2m version and exit. |
| `--help` | Show help for `k2m` or for any command (`k2m validate --help`). |

Running `k2m` with no command prints the help and exits with code 2.

## `k2m validate`

Check a `k2m.yaml` without starting anything. It never contacts Kaggle or Modal, so it is safe
to run anywhere, including CI.

```bash
k2m validate [--config PATH]
```

| Option | Default | Description |
|---|---|---|
| `--config`, `-c` | `k2m.yaml` | Path to the config file. |

**Valid file:** prints a summary to standard output and exits with `0`.

```text
                      k2m run: mnist-demo
┌─────────────┬────────────────────────────────────────────────┐
│ script      │ /home/you/project/train.py                     │
│ storage     │ Modal Volume 'k2m-checkpoints'                 │
│ checkpoints │ every 500 steps, keep last 3                   │
│ kaggle      │ gpu, hand off after 11.5 h                     │
│ modal       │ L4, 23.5 h per call, spend cap $25             │
└─────────────┴────────────────────────────────────────────────┘
✓ k2m.yaml is valid.
```

**Invalid file:** prints every problem to standard error and exits with `2`.

```text
Invalid config: k2m.yaml has 2 problem(s):
  - run_name: use 1-50 lowercase letters, digits and hyphens, starting with a letter or digit (for example 'mnist-demo'), got 'BAD NAME'
  - storage: Field required
```

## Exit codes

Every k2m command, and every training script that uses k2m, follows the same exit codes.
They are defined in `k2m.exitcodes.ExitCode`.

| Code | Name | Meaning |
|---|---|---|
| `0` | `SUCCESS` | Finished normally. |
| `1` | `USER_ERROR` | The training script itself raised an error. |
| `2` | `K2M_ERROR` | A setup problem: invalid config, bad command-line usage, unreachable storage. |
| `75` | `BUDGET_REACHED` | The time budget ran out; a checkpoint was saved and the run should resume elsewhere. |
| `76` | `INTERRUPTED` | The process was stopped (SIGTERM or SIGINT); a checkpoint was saved first. |
