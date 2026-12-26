"""Train a small CNN on MNIST, with mixed precision, on Kaggle and Modal.

The dataset is downloaded where the script runs (11 MB). On a GPU it trains with
16-bit mixed precision; the gradient scaler is part of the checkpoint. The lines
marked ``# k2m`` are what lets the run continue where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from k2m.ckpt.sampler import ResumableSampler
from k2m.session import Session

EPOCHS = 3
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_mnist() -> tuple[TensorDataset, TensorDataset]:
    """Download MNIST (once per machine) and return its training and test sets."""
    path = Path(tempfile.gettempdir()) / "mnist.npz"
    if not path.is_file():
        urllib.request.urlretrieve(MNIST_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != MNIST_SHA256:
        path.unlink()
        raise RuntimeError("the MNIST download is damaged; run the script again")
    with np.load(path) as arrays:  # plain arrays; np.load refuses pickled objects

        def split(name: str) -> TensorDataset:
            """One split as normalized images and labels."""
            images = torch.from_numpy(arrays[f"x_{name}"]).float().div(255).sub(0.1307).div(0.3081)
            return TensorDataset(images.unsqueeze(1), torch.from_numpy(arrays[f"y_{name}"]).long())

        return split("train"), split("test")


def make_model() -> nn.Module:
    """Two convolutions and two linear layers; about 99% accurate after three epochs."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.25), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10),
    )  # fmt: skip


@torch.no_grad()
def accuracy(model: nn.Module, data: TensorDataset, device: str) -> float:
    """Share of the test images classified correctly."""
    model.eval()
    right = sum(
        int((model(images.to(device)).argmax(1) == labels.to(device)).sum())
        for images, labels in DataLoader(data, batch_size=1000, generator=torch.Generator())
    )
    model.train()
    return right / len(data)


def main() -> None:
    """Train, continuing from the last checkpoint if there is one."""
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_set, test_set = load_mnist()
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    sampler = ResumableSampler(len(train_set), seed=0)  # k2m
    loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, sampler=sampler, generator=torch.Generator()
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3 * LEARNING_RATE, total_steps=EPOCHS * len(loader)
    )

    with Session.from_config() as session:  # k2m
        info = session.resume_or_start(  # k2m
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            sampler=sampler, loader=loader,
        )  # fmt: skip
        if session.already_finished:
            print("this run is already finished; change run_name to train again", flush=True)
            return
        print(json.dumps({"device": device, "resumed_from_step": info.step}), flush=True)

        step = info.step
        for epoch in range(info.epoch, EPOCHS):
            sampler.set_epoch(epoch)
            seen = info.samples_in_epoch if epoch == info.epoch else 0
            for images, labels in loader:
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                step += 1
                seen += len(labels)
                if step % 50 == 0:
                    line = {"step": step, "epoch": epoch, "loss": round(loss.item(), 4)}
                    print(json.dumps(line), flush=True)
                session.step(  # k2m: after every step
                    step, epoch=epoch, samples_in_epoch=seen, metrics={"loss": loss.item()}
                )
        result = accuracy(model, test_set, device)
        session.finish(step=step, epoch=EPOCHS, metrics={"test_accuracy": result})  # k2m
        print(json.dumps({"done": True, "steps": step, "test_accuracy": result}), flush=True)


if __name__ == "__main__":
    main()
