# Spikes

Short experiments that answer one question each about Kaggle or Modal before k2m is
built on top of the answer. They are **not** part of the k2m package: they are not
installed, not tested in CI, and may be deleted once their findings are recorded.

Every spike writes its results to [`docs/spikes.md`](../docs/spikes.md), which is the
permanent record.

| Spike | Question | How to run |
|---|---|---|
| [`kaggle_hello/`](kaggle_hello/) | Can we push, run, watch and collect a Kaggle notebook entirely from the terminal? What does the Kaggle environment look like? What does a failed run report? Can Kaggle write to a Modal Volume? | `python spikes/kaggle_hello/run_spike.py --username <kaggle-user>` (add `--fail`, `--exit75`, `--modal` or `--ticker` for the other kernels) |

Requirements: the dev environment plus `pip install -e ".[kaggle,modal]"`, a Kaggle API
token in `~/.kaggle/access_token`, and `modal setup` done.
| [`kaggle_hello/make_secrets_dataset.py`](kaggle_hello/make_secrets_dataset.py) | Can a private Kaggle Dataset carry the Modal token into a CLI-pushed kernel? | `python spikes/kaggle_hello/make_secrets_dataset.py --username <kaggle-user>`, then `run_spike.py --modal --secrets-dataset` |
| [`modal_hello/probe.py`](modal_hello/probe.py) | How does the Modal side of a handoff behave (start-up time, Volume speed, GPU, exit codes)? | `modal run spikes/modal_hello/probe.py` (add `--gpu` for a T4) |
