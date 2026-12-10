# Spikes

Short experiments that answer one question each about Kaggle or Modal before k2m is
built on top of the answer. They are **not** part of the k2m package: they are not
installed, not tested in CI, and may be deleted once their findings are recorded.

Every spike writes its results to [`docs/spikes.md`](../docs/spikes.md), which is the
permanent record.

| Spike | Question | How to run |
|---|---|---|
| [`kaggle_hello/`](kaggle_hello/) | Can we push, run, watch and collect a Kaggle notebook entirely from the terminal? What does the Kaggle environment look like? What does a failed run report? Can Kaggle write to a Modal Volume? | `python spikes/kaggle_hello/run_spike.py --username <kaggle-user>` (add `--fail`, `--exit75` or `--modal` for the other kernels) |

Requirements: the dev environment plus `pip install -e ".[kaggle,modal]"`, a Kaggle API
token in `~/.kaggle/access_token`, and `modal setup` done.
