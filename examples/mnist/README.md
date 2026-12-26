# MNIST with mixed precision

A small CNN, trained for three epochs (1,407 steps).

```bash
k2m run
```

Worth a look in `train.py`:

- **The scheduler and the gradient scaler are part of the checkpoint.** They are passed to
  `session.resume_or_start()`. Without them, a resumed run would restart the learning-rate schedule.
- **The scaler is only switched on with a GPU.** The run can still move between a GPU and a CPU.
- **The script downloads the data itself** and checks its SHA-256. That is simplest for a public dataset. For
  your own files, use `data.local_path`.
- **Only every 50th step is printed,** but `session.step()` is called after every one.
