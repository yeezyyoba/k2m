# k2m

**Train on Kaggle's free GPU. When Kaggle stops, carry on with Modal from the last checkpoint, automatically.**

Kaggle gives you a free GPU, but sessions end after 12 hours and the weekly quota runs out. k2m runs your
PyTorch training script on Kaggle and keeps checkpoints in storage that both platforms can reach. When
Kaggle stops, k2m starts the same script on [Modal](https://modal.com), which loads the last checkpoint
and continues from the same step.

```bash
k2m init my-project    # write k2m.yaml, and a training script if you have none
k2m check              # is everything ready?
k2m run                # Kaggle first, then Modal if needed
k2m download           # get the trained model
```

[Start here: the quick start](quickstart.md){ .md-button .md-button--primary }

## Where to go next

| If you want to… | Read |
|---|---|
| Train something for the first time | [Quick start](quickstart.md) |
| Know when and why a run moves | [How failover works](how-failover-works.md) |
| Fix a problem | [Questions and problems](faq.md) |
| Know whether k2m fits | [Limitations](limitations.md) |
| Look up a setting | [Configuration reference](config.md) |
| Look up a command | [CLI reference](cli.md) |
| Understand why things are built this way | [Architecture decisions](decisions/index.md) |
| Follow how the project is made | [Development log](dev-log/index.md) |
