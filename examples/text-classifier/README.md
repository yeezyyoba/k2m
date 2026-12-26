# Fine-tuning a Hugging Face model

A very small BERT (18 MB) learns to tell good movie reviews from bad ones in three epochs (801 steps).
It gets about 77% of the test reviews right.

```bash
k2m run
```

Worth a look:

- **`requirements.txt`** adds `transformers` and `datasets` on both platforms.
- **A plain loop, not `transformers.Trainer`.** The Trainer runs the loop itself, so k2m could not save or stop
  inside it.
- **`AutoModelForSequenceClassification` needs nothing special:** it is a PyTorch module.

For better results, use a GPU and set `MODEL = "distilbert/distilbert-base-uncased"`.
