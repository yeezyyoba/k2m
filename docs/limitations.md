# Limitations

What k2m does not do, so you can tell early whether it fits.

- **PyTorch only**, and your script needs a training loop you can add a line to. `lightning.Trainer` and
  `transformers.Trainer` run the loop themselves, so k2m cannot save or stop inside them. Fabric and a plain
  loop work: see the [examples](https://github.com/yeezyyoba/k2m/tree/main/examples).
- **One process.** Training spread over several processes (`DistributedDataParallel`) is not supported.
  Kaggle's second T4 stays idle unless your script uses `DataParallel`.
- **Python scripts, not notebooks.**
- **k2m moves the run, so it has to be running.** Training never depends on your computer, but the move to
  Modal waits until k2m runs again ([details](how-failover-works.md#closing-the-laptop)).
- **From Kaggle to Modal, not back.** A run that moved stays on Modal, even when Kaggle's quota resets.
- **Kaggle cannot be told to stop.** It has no cancel command. A kernel that starts late stops itself, and
  `k2m stop` takes effect with the script's next heartbeat, about a minute.
- **The spending cap is an estimate**, from prices built into k2m. If Modal changes a price, set
  `modal.gpu_usd_per_hour`.
- **The project folder is limited to 5 MB**, packed. Data goes in `data.local_path`.
- **`DataLoader` workers with random augmentation** may not repeat exactly after a resume. Training is
  still correct.
- **macOS and Linux.** Windows is not tested; use WSL there.
