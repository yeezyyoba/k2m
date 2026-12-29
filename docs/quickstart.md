# Quick start

From nothing to a finished run on Kaggle, with Modal ready to take over. You need Python 3.10 or
newer, a [Kaggle](https://www.kaggle.com) account and a [Modal](https://modal.com) account. The
starter project runs on CPUs, so it needs no payment method on Modal and costs less than a cent
there, if it moves there at all.

## 1. Install

```bash
python3 -m venv k2m-env
source k2m-env/bin/activate
pip install "k2m[kaggle,modal]"
```

Your computer does not need PyTorch: training happens elsewhere.

## 2. Connect your accounts (once)

```bash
k2m login
```

Your browser opens three times. Each time, sign in and approve; there is nothing to copy.

1. **Kaggle**, for this computer.
2. **Modal**, for this computer.
3. **Modal again**, for a second token that only Kaggle uses. The script on Kaggle saves its checkpoints in your
   Modal account with it. Choose the same workspace as before. k2m puts this token in a **private** Kaggle
   dataset, `<you>/k2m-secrets` ([why](decisions/0003-modal-token-via-private-kaggle-dataset.md)).

What already works is skipped, so you can run `k2m login` again at any time.

If you have no accounts yet, register first at [kaggle.com](https://www.kaggle.com) and
[modal.com](https://modal.com/signup). Kaggle gives internet access and GPUs only to accounts with a **verified
phone number** ([*Settings → Phone verification*](https://www.kaggle.com/settings)), and k2m needs the internet
access to save checkpoints.

No browser on this computer, for example on a server? [Connect it by hand](#without-a-browser).

## 3. Create a project

```bash
k2m init my-project
cd my-project
```

It asks a few questions; press Enter to accept a suggestion. In a folder without a training script it also writes
`train.py`, a small one that works as it is. Then it checks that everything is ready.

## 4. Check

```bash
k2m check
```

Repeat until it says `Ready.` It starts nothing and costs nothing.

## 5. Train

```bash
k2m run
```

k2m first makes sure Modal could take over; the first time, building the image takes a few minutes. Then
it starts the script on Kaggle and shows its log. It ends with `COMPLETE training finished`.

You can close the terminal at any time. `k2m resume` continues where you were
([what happens meanwhile](how-failover-works.md#closing-the-laptop)).

## 6. Get the model

```bash
k2m download --model-only
```

This one needs PyTorch on your computer (`pip install torch`). Without `--model-only` it does not.

## Use your own training script

Your script needs six things from k2m. This is all of them, in a complete loop:

```python
import torch
from torch.utils.data import DataLoader

from k2m.ckpt.sampler import ResumableSampler
from k2m.session import Session

sampler = ResumableSampler(len(dataset), seed=0)                              # 1
loader = DataLoader(dataset, batch_size=32, sampler=sampler,
                    generator=torch.Generator())                              # 2

with Session.from_config() as session:                                        # 3
    info = session.resume_or_start(model=model, optimizer=optimizer,
                                   sampler=sampler, loader=loader)            # 4
    if session.already_finished:
        raise SystemExit(0)

    step = info.step
    for epoch in range(info.epoch, EPOCHS):
        sampler.set_epoch(epoch)
        seen = info.samples_in_epoch if epoch == info.epoch else 0
        for inputs, labels in loader:
            ...                          # your forward, backward and optimizer.step()
            step += 1
            seen += len(labels)
            session.step(step, epoch=epoch, samples_in_epoch=seen,
                         metrics={"loss": loss.item()})                       # 5
    session.finish(step=step, epoch=EPOCHS)                                   # 6
```

1. **A sampler that can restart inside an epoch**, in place of `shuffle=True`.
2. **A generator for the loader**, so a resumed run uses the same random numbers.
3. **The session**, around the whole loop.
4. **Load the last checkpoint**, if there is one. Pass everything that has a state: also `scheduler=` and
   `scaler=` if you use them.
5. **Report every step.** The session saves when it is time, and stops before the platform does.
6. **The end**: saves the final checkpoint and marks the run as finished.

Then:

- **Packages:** list them in `requirements.txt` and set `requirements: requirements.txt` in `k2m.yaml`.
  PyTorch and NumPy are always there.
- **Data:** set `data.local_path` to a folder. k2m copies it to both platforms, and your script finds it in
  the folder `os.environ["K2M_DATA_DIR"]`. Or download the data in the script, as the
  [MNIST example](https://github.com/yeezyyoba/k2m/tree/main/examples/mnist) does.
- **GPU:** set `kaggle.accelerator: gpu` and, for example, `modal.gpu: L4`. A GPU on Modal needs a payment
  method there. `modal.spend_cap_usd` is the most the run may cost.
- **A new run:** change `run_name`. The same name continues the same run.

The [examples](https://github.com/yeezyyoba/k2m/tree/main/examples) show a CNN with mixed precision, a
Hugging Face model and a `LightningModule`.

## Without a browser

These steps do the same as `k2m login`, with tokens that you create on the websites. Never put a token in
`k2m.yaml` or in your code.

**Kaggle, on your computer.** On kaggle.com, open *Settings → API Tokens → Generate New Token* and copy the
token. This command waits for you to paste it and press Enter. It does not show the token, and the token does
not end up in your shell's history:

```bash
mkdir -p ~/.kaggle
python3 -c "import getpass, pathlib; pathlib.Path('~/.kaggle/access_token').expanduser().write_text(getpass.getpass('Kaggle token: '))"
chmod 600 ~/.kaggle/access_token
```

**Modal, on your computer.** `modal setup` shows a link that you can open on any device.

**Modal, for Kaggle.** On modal.com, open *Settings → API Tokens → New Token* and make a token only for this, so
you can revoke it on its own. In your project's folder:

```bash
k2m kaggle secrets
```

It asks for the token's ID (`ak-...`) and secret (`as-...`) without showing them.
