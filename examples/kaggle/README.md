# Run on Kaggle, finish on Modal

`train.py` is a small classifier that runs unchanged on your machine, Kaggle and Modal. Its
checkpoints go to the Modal Volume `k2m-examples`.

## Once: give Kaggle a storage token

Kaggle needs a Modal token to write checkpoints. Create one used **only** for this, so you can
revoke it on its own: in Modal, *Settings → API Tokens → New Token*. Then:

```bash
k2m kaggle secrets -c examples/kaggle/k2m.yaml
```

It asks for the token ID (`ak-...`) and secret (`as-...`) at a hidden prompt and stores them in
a private Kaggle dataset, `<you>/k2m-secrets`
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
`COMPLETE`. Both configs use a small CPU container (`modal.gpu: none`), which costs well under a
cent here and needs no payment method on Modal. From Phase 8, `k2m run` does both parts for you.

Change `kaggle.username` in both configs to your Kaggle username first.
