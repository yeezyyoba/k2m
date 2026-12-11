"""A complete training script that saves checkpoints with k2m and resumes after a crash.

It trains a small classifier on synthetic data, so it needs no downloads and
runs in seconds on a CPU. Stop it at any point (Ctrl+C, ``kill -9``, a closed
laptop) and run the same command again: it continues from the last checkpoint
and produces exactly the same results as a run that was never stopped.

Run it from the repository root::

    python examples/quickstart/train.py --ckpt-dir runs/quickstart

Every line it prints is one JSON object, ``{"step": ..., "epoch": ..., "loss": ...}``,
so tests (and you) can compare runs line by line.

The five things that make the resume exact are marked ``# k2m:`` below.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from k2m.ckpt.manager import Checkpointer
from k2m.ckpt.sampler import ResumableSampler


def make_dataset(n: int = 512, seed: int = 0) -> TensorDataset:
    """Two noisy, overlapping clusters of 2-D points, labelled 0 and 1."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=generator)
    centers = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])[labels]
    points = centers + 0.8 * torch.randn(n, 2, generator=generator)
    return TensorDataset(points, labels)


def make_model() -> nn.Module:
    """A small classifier with dropout, so the random state matters."""
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 2))


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-dir", type=Path, default=Path("runs/quickstart"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--every-steps", type=int, default=10, help="save a checkpoint this often")
    parser.add_argument("--keep-last", type=int, default=2, help="checkpoints to keep")
    parser.add_argument(
        "--step-delay", type=float, default=0.0, help="seconds to sleep per step (for kill tests)"
    )
    return parser.parse_args()


def main() -> None:
    """Train, saving checkpoints, and resume automatically if any exist."""
    args = parse_args()

    # Same results on every run and every machine for this CPU example.
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    dataset = make_dataset()
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * 16)

    # k2m: a sampler whose order can be rebuilt and restarted mid-epoch.
    sampler = ResumableSampler(len(dataset), seed=42)
    # k2m: the loader gets its own generator so it never touches the global RNG.
    loader = DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, generator=torch.Generator()
    )

    # k2m: one Checkpointer, and one call that resumes or starts fresh.
    ckpt = Checkpointer(args.ckpt_dir, every_steps=args.every_steps, keep_last=args.keep_last)
    info = ckpt.resume_or_start(
        model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, loader=loader
    )
    if info.resumed:
        print(json.dumps({"resumed_from_step": info.step}), flush=True)

    loss_fn = nn.CrossEntropyLoss()
    step = info.step
    for epoch in range(info.epoch, args.epochs):
        sampler.set_epoch(epoch)
        # k2m: count the samples actually trained on in this epoch.
        consumed = info.samples_in_epoch if epoch == info.epoch else 0
        for points, labels in loader:
            loss = loss_fn(model(points), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            step += 1
            consumed += len(labels)
            print(json.dumps({"step": step, "epoch": epoch, "loss": loss.item()}), flush=True)

            # k2m: save on schedule, with the step, epoch and position in the epoch.
            if ckpt.should_save(step):
                ckpt.save(
                    step=step,
                    epoch=epoch,
                    samples_in_epoch=consumed,
                    metrics={"loss": loss.item()},
                )
            if args.step_delay:
                time.sleep(args.step_delay)

    print(json.dumps({"done": True, "steps": step}), flush=True)


if __name__ == "__main__":
    main()
