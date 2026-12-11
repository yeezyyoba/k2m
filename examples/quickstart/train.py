"""A complete training script that saves checkpoints with k2m and resumes after a crash.

It trains a small classifier on synthetic data, so it needs no downloads and
runs in seconds on a CPU. Stop it at any point (Ctrl+C, ``kill -9``, a closed
laptop) and run the same command again: it continues from the last checkpoint
and produces exactly the same results as a run that was never stopped.

Run it from the repository root::

    python examples/quickstart/train.py --ckpt-dir runs/quickstart

Every line it prints is one JSON object, ``{"step": ..., "epoch": ..., "loss": ...}``,
so tests (and you) can compare runs line by line.

The things that make the resume exact are marked ``# k2m:`` below. The
:class:`~k2m.session.Session` also stops the script cleanly before a time budget
runs out (exit code 75) and on SIGTERM or Ctrl+C (exit code 76), saving first.
Try it with a tiny budget, then run the same command again to continue::

    python examples/quickstart/train.py --ckpt-dir runs/quickstart --budget-seconds 2 \
        --step-delay 0.05

A real project builds the session from its ``k2m.yaml`` with
``Session.from_config()``; this example builds one by hand so it runs without a
config file.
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
from k2m.runtime.detect import detect_platform
from k2m.runtime.guard import TimeGuard
from k2m.session import Session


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
    parser.add_argument(
        "--budget-seconds",
        type=float,
        default=None,
        help="stop with exit code 75 before this many seconds (default: the platform's budget)",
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

    # k2m: one Session (checkpoints, time budget, stop signals, exit marker),
    # and one call that resumes or starts fresh.
    platform = detect_platform()
    ckpt = Checkpointer(
        args.ckpt_dir, every_steps=args.every_steps, keep_last=args.keep_last, platform=platform
    )
    if args.budget_seconds is not None:
        guard = TimeGuard(args.budget_seconds, margin_seconds=0.0)
    else:
        guard = TimeGuard.for_platform(platform)
    with Session(ckpt, guard=guard, platform=platform) as session:
        info = session.resume_or_start(
            model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, loader=loader
        )
        if session.already_finished:
            print(json.dumps({"already_finished": True, "steps": info.step}), flush=True)
            return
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

                # k2m: report every step; the session saves on schedule and stops
                # (after saving) when the budget is nearly used up or a stop signal came.
                session.step(
                    step, epoch=epoch, samples_in_epoch=consumed, metrics={"loss": loss.item()}
                )
                if args.step_delay:
                    time.sleep(args.step_delay)

        # k2m: a final checkpoint and a "finished" marker.
        session.finish(step=step, epoch=args.epochs)

    print(json.dumps({"done": True, "steps": step}), flush=True)


if __name__ == "__main__":
    main()
