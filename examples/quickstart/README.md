# Quickstart: checkpoint and resume

A small, complete training script that uses k2m's checkpointing. It trains a classifier on
synthetic data, so it needs no downloads and runs in seconds on a CPU.

```bash
python examples/quickstart/train.py --ckpt-dir runs/quickstart
```

**Try the resume:** start it with a delay so there is time to stop it, press **Ctrl+C**
part-way through, then run the same command again.

```bash
python examples/quickstart/train.py --ckpt-dir runs/quickstart --step-delay 0.1
# ... Ctrl+C ...
python examples/quickstart/train.py --ckpt-dir runs/quickstart --step-delay 0.1
```

The second run prints `{"resumed_from_step": ...}` and continues from the last checkpoint. Its
losses are exactly the same as those of a run that was never stopped; `tests/test_kill_resume.py`
checks this by killing the script with `SIGKILL`.

The lines marked `# k2m:` in `train.py` are the ones that make the resume exact. The
[checkpoint guide](../../docs/modules/ckpt.md) explains each of them.

| Option | Default | Meaning |
|---|---|---|
| `--ckpt-dir` | `runs/quickstart` | Where checkpoints are kept |
| `--epochs` | `4` | Epochs to train |
| `--batch-size` | `32` | Batch size |
| `--every-steps` | `10` | Save a checkpoint this often |
| `--keep-last` | `2` | Checkpoints to keep |
| `--step-delay` | `0` | Seconds to sleep per step, to make stopping it easy |
