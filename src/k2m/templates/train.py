"""A small training script that runs unchanged on your computer, Kaggle and Modal.

``k2m init`` wrote it. It trains a tiny classifier on made-up points in about a
minute on a CPU. Replace the dataset and the model with your own; the lines marked
``# k2m`` are what lets a run continue where it stopped.
"""

from __future__ import annotations

import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from k2m.ckpt.sampler import ResumableSampler
from k2m.session import Session

EPOCHS = 10
BATCH_SIZE = 32
STEP_PAUSE = 0.1  # seconds; only here so the demo lasts long enough to watch


def make_dataset(n: int = 512) -> TensorDataset:
    """Two overlapping clusters of points, labelled 0 and 1. Replace with your data.

    With ``data.local_path`` in ``k2m.yaml``, your files are in the folder
    ``os.environ["K2M_DATA_DIR"]``.
    """
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 2, (n,), generator=generator)
    centers = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])[labels]
    return TensorDataset(centers + 0.8 * torch.randn(n, 2, generator=generator), labels)


def main() -> None:
    """Train, continuing from the last checkpoint if there is one."""
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = make_dataset()
    model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    sampler = ResumableSampler(len(dataset), seed=0)  # k2m: can restart inside an epoch
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        generator=torch.Generator(),  # k2m: keeps resumed runs identical
    )

    with Session.from_config() as session:  # k2m: reads k2m.yaml, finds the platform
        info = session.resume_or_start(  # k2m: loads the last checkpoint, if any
            model=model, optimizer=optimizer, sampler=sampler, loader=loader
        )
        if session.already_finished:
            print("this run is already finished; change run_name to train again", flush=True)
            return
        print(json.dumps({"device": device, "resumed_from_step": info.step}), flush=True)

        step = info.step
        for epoch in range(info.epoch, EPOCHS):
            sampler.set_epoch(epoch)
            seen = info.samples_in_epoch if epoch == info.epoch else 0
            for points, labels in loader:
                loss = loss_fn(model(points.to(device)), labels.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                step += 1
                seen += len(labels)
                print(json.dumps({"step": step, "epoch": epoch, "loss": loss.item()}), flush=True)
                time.sleep(STEP_PAUSE)
                # k2m: after every step. Saves when due, and stops in time.
                session.step(
                    step, epoch=epoch, samples_in_epoch=seen, metrics={"loss": loss.item()}
                )
        session.finish(step=step, epoch=EPOCHS)  # k2m: the final checkpoint


if __name__ == "__main__":
    main()
