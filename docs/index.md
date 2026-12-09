# k2m

**Train on Kaggle's free GPU. When Kaggle stops, carry on with Modal from the last checkpoint, automatically.**

Kaggle gives you a free GPU, but sessions end after 12 hours and weekly quota runs out.
k2m runs your PyTorch training script on Kaggle and keeps checkpoints in storage that both
platforms can reach. When the Kaggle session times out, fails, or runs out of quota, k2m starts
the same script on [Modal](https://modal.com), which loads the latest checkpoint and continues
from the same step.

!!! warning "Pre-alpha"
    k2m is being built in public, phase by phase. Today it has its configuration format and the
    `k2m validate` command. Training and platform support arrive in later phases; see the
    [roadmap](https://github.com/yeezyyoba/k2m/blob/main/ROADMAP.md).

## Where to go next

| If you want to… | Read |
|---|---|
| Write a `k2m.yaml` | [Configuration reference](config.md) |
| See every command and flag | [CLI reference](cli.md) |
| Understand why things are built this way | [Architecture decisions](decisions/index.md) |
| Follow how the project is progressing | [Development log](dev-log/index.md) |
| Look up a class or function | [API reference](reference/config.md) |
