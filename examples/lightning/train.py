"""Train an existing ``LightningModule`` with k2m, using Lightning Fabric.

``lightning.Trainer`` runs the training loop itself, so k2m could not save or stop
inside it. Fabric keeps your ``LightningModule`` as it is, and Lightning's device
handling, but leaves the loop to you: that is where k2m goes (lines marked ``# k2m``).
"""

from __future__ import annotations

import json
from typing import Any

import lightning
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from k2m.ckpt.sampler import ResumableSampler
from k2m.session import Session

EPOCHS = 20
BATCH_SIZE = 32
TRAIN_SIZE = 1500


class Digits(lightning.LightningModule):
    """A classifier for 8x8 digits: an ordinary LightningModule, with nothing about k2m."""

    def __init__(self, hidden: int = 64, lr: float = 1e-3) -> None:
        """Create the layers."""
        super().__init__()
        self.lr = lr
        self.net = nn.Sequential(
            nn.Linear(64, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 10)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Scores per digit."""
        scores: torch.Tensor = self.net(images)
        return scores

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """The loss of one batch."""
        images, labels = batch
        return nn.functional.cross_entropy(self(images), labels)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """AdamW on every parameter."""
        return torch.optim.AdamW(self.parameters(), lr=self.lr)


def main() -> None:
    """Train, continuing from the last checkpoint if there is one."""
    lightning.seed_everything(0)
    fabric = lightning.Fabric(accelerator="auto", devices=1)
    digits = load_digits()
    images = torch.tensor(digits.data, dtype=torch.float32) / 16
    labels = torch.tensor(digits.target, dtype=torch.long)
    train_set = TensorDataset(images[:TRAIN_SIZE], labels[:TRAIN_SIZE])

    module = Digits()
    optimizer = module.configure_optimizers()
    model, fabric_optimizer = fabric.setup(module, optimizer)

    sampler = ResumableSampler(len(train_set), seed=0)  # k2m
    loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, sampler=sampler, generator=torch.Generator()
    )
    # k2m: no fabric.setup_dataloaders(). Its wrapper sets the sampler's epoch itself, counting
    # from 0 after a resume, which would repeat data. fabric.to_device() does the useful part.

    with Session.from_config() as session:  # k2m
        # k2m: the original objects, not Fabric's wrappers, so the checkpoint is plain PyTorch.
        info = session.resume_or_start(
            model=module, optimizer=optimizer, sampler=sampler, loader=loader
        )
        if session.already_finished:
            print("this run is already finished; change run_name to train again", flush=True)
            return
        print(
            json.dumps({"device": str(fabric.device), "resumed_from_step": info.step}), flush=True
        )

        step = info.step
        for epoch in range(info.epoch, EPOCHS):
            sampler.set_epoch(epoch)
            seen = info.samples_in_epoch if epoch == info.epoch else 0
            for index, batch in enumerate(loader):
                loss = model.training_step(fabric.to_device(batch), index)
                fabric_optimizer.zero_grad()
                fabric.backward(loss)
                fabric_optimizer.step()

                step += 1
                seen += len(batch[1])
                if step % 50 == 0:
                    line = {"step": step, "epoch": epoch, "loss": round(loss.item(), 4)}
                    print(json.dumps(line), flush=True)
                session.step(  # k2m: after every step
                    step, epoch=epoch, samples_in_epoch=seen, metrics={"loss": loss.item()}
                )
        module.eval()
        with torch.no_grad():
            guesses = module(images[TRAIN_SIZE:].to(fabric.device)).argmax(1).cpu()
        result = float((guesses == labels[TRAIN_SIZE:]).float().mean())
        session.finish(step=step, epoch=EPOCHS, metrics={"test_accuracy": result})  # k2m
        print(json.dumps({"done": True, "steps": step, "test_accuracy": result}), flush=True)


if __name__ == "__main__":
    main()
