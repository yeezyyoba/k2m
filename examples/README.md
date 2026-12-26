# Examples

| Folder | Shows | Data |
|---|---|---|
| [`mnist`](mnist/) | a CNN with a learning-rate schedule and mixed precision | downloads MNIST (11 MB) |
| [`text-classifier`](text-classifier/) | fine-tuning a Hugging Face model, with extra packages | downloads 10,662 movie reviews |
| [`lightning`](lightning/) | an existing `LightningModule`, with Lightning Fabric | included in scikit-learn |
| [`kaggle`](kaggle/) | every way a run can move between Kaggle and Modal | made up |
| [`quickstart`](quickstart/) | checkpoints alone, on your own computer | made up |

To run one, first [install k2m and connect your accounts](../docs/quickstart.md). Then change
`kaggle.username` in its `k2m.yaml` and:

```bash
cd examples/mnist
k2m check
k2m run
k2m download
```

All of them use CPUs, so they start quickly on Kaggle and need no payment method on Modal. For a GPU, set
`kaggle.accelerator: gpu` and, with a payment method, `modal.gpu: T4`.

To start your own project, `k2m init` writes the smallest script that works.
[`k2m.example.yaml`](k2m.example.yaml) shows every setting.
