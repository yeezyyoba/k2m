# Run on Kaggle, finish on Modal

`train.py` is a small classifier that runs unchanged on your machine, Kaggle and Modal. Its
checkpoints go to the Modal Volume `k2m-examples`.

## Once: give Kaggle a storage token

Kaggle needs a Modal token to write checkpoints. This creates one used **only** for this, so you can revoke it on
its own, and signs you in if needed:

```bash
k2m login -c examples/kaggle/k2m.yaml
```

The token goes from your browser's approval into a private Kaggle dataset, `<you>/k2m-secrets`
([why a dataset](../../docs/decisions/0003-modal-token-via-private-kaggle-dataset.md)).

## A run that finishes

```bash
k2m kaggle run -c examples/kaggle/k2m.yaml
```

k2m checks your credentials, packs this folder, pushes it as a private kernel and follows it.
The log streams while it runs. It ends with `COMPLETE` and exit code `0`.

Add `--dry-run` to stop before pushing and look at what would be sent, in
`examples/kaggle/.k2m/kaggle/kaggle-quickstart/kernel/`.

## A run that hands off

```bash
k2m kaggle run -c examples/kaggle/k2m-handoff.yaml; echo $?
```

The budget is about 20 seconds, so the script stops itself, saves, and the run ends with
`HANDOFF` and exit code `75`.

## Finish it on Modal

```bash
k2m modal run -c examples/kaggle/k2m-handoff.yaml; echo $?
```

The log starts with `"resumed_from_step"` and the step Kaggle stopped at, and the run ends with
`COMPLETE`. All configs here use a small CPU container (`modal.gpu: none`), which costs well under a
cent here and needs no payment method on Modal.

## Both in one command

```bash
k2m run -c examples/kaggle/k2m-failover.yaml; echo $?
```

k2m starts on Kaggle and moves to Modal by itself. `k2m-queue.yaml` shows the other reason to
move: Kaggle keeps the run in its queue for too long. (If Kaggle starts it at once, it finishes
there.)

## When both platforms have the run

Kaggle has no cancel command, so a queued kernel can start after k2m has moved to Modal:

```bash
k2m kaggle run --no-wait -c examples/kaggle/k2m-takeover.yaml
k2m modal run -c examples/kaggle/k2m-takeover.yaml; echo $?
```

Modal finishes the run. The Kaggle kernel sees that it was replaced and stops with exit code `77`,
without touching the checkpoints. Kaggle shows that as an error; it is not one.

Change `kaggle.username` in the configs to your Kaggle username first.
