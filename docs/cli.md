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

## `k2m run`

Train on Kaggle, and move to Modal from the last checkpoint when Kaggle cannot go on. See
[How failover works](how-failover-works.md).

```bash
k2m run -c k2m.yaml
```

| Option | What it does |
|---|---|
| `--config`, `-c` | The config file (default `k2m.yaml`). |
| `--no-follow` | Do not stream the training log. |
| `--poll SECONDS` | Seconds between checks (default 15, at least 2). |

It ends with one of these lines and exit codes:

| Line | Meaning | Exit code |
|---|---|---|
| `COMPLETE` | training finished | 0 |
| `FAILED` | needs you: a bug in the script, or no progress | 1 (script) or 2 |
| `CAPPED` | the Modal spending cap is used up | 75 |
| `STOPPED` | you ran `k2m stop` | 76 |

Running it again continues the run where it stands. After `COMPLETE`, change `run_name` to train
again.

## `k2m resume`

The same as `k2m run`, but refuses to start a run that does not exist. Use it after Ctrl+C, a
closed terminal or a restart.

## `k2m status`

Where the run stands, its latest step, every attempt so far and the Modal cost.

## `k2m stop`

Ask the run to save a checkpoint and stop. On Modal this takes seconds. On Kaggle the training
script sees the request with its next heartbeat (`checkpoint.heartbeat_seconds`), since Kaggle has
no cancel command.

## `k2m kaggle` (hidden, for testing)

These commands run a config on Kaggle alone. They are hidden from `k2m --help` because `k2m run`
(Phase 8) will use them together with Modal. See the [Kaggle guide](modules/kaggle.md).

| Command | What it does |
|---|---|
| `k2m kaggle run -c k2m.yaml` | Check, pack, push and follow the run; print `COMPLETE`, `HANDOFF`, `USER_ERROR` or `K2M_ERROR` and exit with 0, 75, 1 or 2. |
| `... --dry-run` | Check everything and write the kernel folder, but do not push. |
| `... --no-wait` | Push and return at once. |
| `... --no-follow` | Do not stream the log; print its last 20 lines at the end. |
| `... --poll SECONDS` | Seconds between status checks (default 15, at least 2). |
| `k2m kaggle status -c k2m.yaml` | The kernel's current Kaggle state. |
| `k2m kaggle secrets -c k2m.yaml` | Ask for the storage token at a hidden prompt and store it in the private `<you>/k2m-secrets` dataset. |

## `k2m modal` (hidden, for testing)

These commands run a config on Modal alone, until `k2m run` (Phase 8) uses both platforms. See
the [Modal guide](modules/modal.md).

| Command | What it does |
|---|---|
| `k2m modal run -c k2m.yaml` | Start or resume the run on Modal and follow it. Prints `COMPLETE`, `HANDOFF`, `CAP_REACHED`, `USER_ERROR` or `K2M_ERROR` and exits with 0, 75, 75, 1 or 2. Ctrl+C stops following, not the run. |
| `... --dry-run` | Check, copy the data and pack, but start nothing. |
| `... --no-wait` | Start and return at once. |
| `... --no-follow` | Do not stream the log. |
| `... --poll SECONDS` | Seconds between checks (default 10, at least 2). |
| `k2m modal attach -c k2m.yaml` | Follow the newest call again, from any terminal. |
| `k2m modal status -c k2m.yaml` | Whether it is running, its latest step and its cost. |
| `k2m modal stop -c k2m.yaml` | Save a checkpoint and stop. |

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
| `77` | `SUPERSEDED` | A newer attempt has taken the run over; this one stopped without saving. Only seen in a platform's log. |
