"""Fine-tune a small BERT from Hugging Face to tell good movie reviews from bad ones.

The model (18 MB) and the dataset (10,662 reviews) are downloaded where the script
runs. The lines marked ``# k2m`` are what lets the run continue where it stopped.

This uses its own training loop, not ``transformers.Trainer``: k2m has to see every
step to save, and to stop before the platform does.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup as linear_schedule

from k2m.ckpt.sampler import ResumableSampler
from k2m.session import Session

MODEL = "google/bert_uncased_L-2_H-128_A-2"  # try distilbert/distilbert-base-uncased on a GPU
DATASET = "cornell-movie-review-data/rotten_tomatoes"
EPOCHS = 3
BATCH_SIZE = 32
MAX_TOKENS = 64
LEARNING_RATE = 1e-4


def main() -> None:
    """Fine-tune, continuing from the last checkpoint if there is one."""
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_dataset(DATASET)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)

    def collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Turn reviews into one batch of tokens and labels."""
        batch = tokenizer(
            [row["text"] for row in rows], truncation=True, max_length=MAX_TOKENS,
            padding=True, return_tensors="pt",
        )  # fmt: skip
        return {**batch, "labels": torch.tensor([row["label"] for row in rows])}

    sampler = ResumableSampler(len(data["train"]), seed=0)  # k2m
    loader = DataLoader(
        data["train"], batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate,
        generator=torch.Generator(),
    )  # fmt: skip
    total = EPOCHS * len(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = linear_schedule(optimizer, num_warmup_steps=total // 10, num_training_steps=total)

    @torch.no_grad()
    def accuracy(split: str) -> float:
        """Share of a split classified correctly."""
        model.eval()
        right = 0
        for batch in DataLoader(
            data[split], batch_size=128, collate_fn=collate, generator=torch.Generator()
        ):
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            right += int((model(**batch).logits.argmax(1) == batch["labels"]).sum())
        model.train()
        return right / len(data[split])

    with Session.from_config() as session:  # k2m
        info = session.resume_or_start(  # k2m
            model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, loader=loader
        )
        if session.already_finished:
            print("this run is already finished; change run_name to train again", flush=True)
            return
        print(json.dumps({"device": device, "resumed_from_step": info.step}), flush=True)

        model.train()
        step = info.step
        for epoch in range(info.epoch, EPOCHS):
            sampler.set_epoch(epoch)
            seen = info.samples_in_epoch if epoch == info.epoch else 0
            for batch in loader:
                loss = model(**{name: tensor.to(device) for name, tensor in batch.items()}).loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                step += 1
                seen += len(batch["labels"])
                if step % 50 == 0:
                    line = {"step": step, "epoch": epoch, "loss": round(loss.item(), 4)}
                    print(json.dumps(line), flush=True)
                session.step(  # k2m: after every step
                    step, epoch=epoch, samples_in_epoch=seen, metrics={"loss": loss.item()}
                )
        result = accuracy("test")
        session.finish(step=step, epoch=EPOCHS, metrics={"test_accuracy": result})  # k2m
        print(json.dumps({"done": True, "steps": step, "test_accuracy": result}), flush=True)


if __name__ == "__main__":
    main()
