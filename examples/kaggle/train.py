"""A small training script that runs unchanged on your machine, Kaggle and Modal.

It is the quickstart classifier, using :class:`k2m.session.Session` with the
settings in ``k2m.yaml``. On Kaggle, k2m packs this folder, runs this script,
and checkpoints go to the Modal Volume named in the config.

Each step prints one JSON line, ``{"step": ..., "epoch": ..., "loss": ...}``.
A short pause per step makes the run last about a minute, long enough to watch
it live and to hand off with ``k2m-handoff.yaml``.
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
STEP_PAUSE = 0.1  # seconds; only to make the demo last long enough to watch


def make_dataset(n: int = 512, seed: int = 0) -> TensorDataset:
    """Two noisy, overlapping clusters of 2-D points, labelled 0 and 1."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=generator)
    centers = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])[labels]
    points = centers + 0.8 * torch.randn(n, 2, generator=generator)
    return TensorDataset(points, labels)


def main() -> None:
    """Train, resuming from the last checkpoint wherever it was written."""
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = make_dataset()
    model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sampler = ResumableSampler(len(dataset), seed=42)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler, generator=torch.Generator())

    # Reads k2m.yaml (or the file k2m was started with) and detects the platform.
    with Session.from_config() as session:
        info = session.resume_or_start(
            model=model, optimizer=optimizer, sampler=sampler, loader=loader
        )
        if session.already_finished:
            print(json.dumps({"already_finished": True, "steps": info.step}), flush=True)
            return
        print(json.dumps({"device": device, "resumed_from_step": info.step}), flush=True)

        loss_fn = nn.CrossEntropyLoss()
        step = info.step
        for epoch in range(info.epoch, EPOCHS):
            sampler.set_epoch(epoch)
            consumed = info.samples_in_epoch if epoch == info.epoch else 0
            for points, labels in loader:
                points, labels = points.to(device), labels.to(device)
                loss = loss_fn(model(points), labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                consumed += len(labels)
                print(json.dumps({"step": step, "epoch": epoch, "loss": loss.item()}), flush=True)
                time.sleep(STEP_PAUSE)
                session.step(
                    step, epoch=epoch, samples_in_epoch=consumed, metrics={"loss": loss.item()}
                )
        session.finish(step=step, epoch=EPOCHS)
        print(json.dumps({"done": True, "steps": step}), flush=True)


if __name__ == "__main__":
    main()
