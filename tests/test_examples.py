"""The examples: their configs load, and their scripts resume exactly.

Each script is stopped half-way with SIGTERM, run again, and compared with a run
that was never stopped. The Hugging Face and Lightning examples are skipped where
those libraries are not installed, as in CI; the downloads are replaced by small
made-up data.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import signal
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from k2m.ckpt.manager import Checkpointer
from k2m.config.loader import load_config
from k2m.session import Session

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "path", sorted(EXAMPLES.glob("*/*.yaml")), ids=lambda path: f"{path.parent.name}/{path.name}"
)
def test_config_loads_and_its_files_exist(path: Path) -> None:
    config = load_config(path)
    assert config.script.is_file()
    assert config.requirements is None or config.requirements.is_file()


def load(name: str) -> ModuleType:
    """Import ``examples/<name>/train.py``."""
    spec = importlib.util.spec_from_file_location(
        f"example_{name.replace('-', '_')}", EXAMPLES / name / "train.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train(module: ModuleType, folder: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the script with local storage in ``folder``; returns the final model."""
    folder.mkdir(exist_ok=True)
    (folder / "k2m.yaml").write_text(
        "run_name: demo\nscript: train.py\nstorage:\n  backend: local\n  path: ckpts\n"
        "checkpoint:\n  every_steps: 1000\n"
    )
    (folder / "train.py").touch()
    monkeypatch.chdir(folder)
    monkeypatch.setenv("K2M_PLATFORM", "local")
    module.main()
    newest = Checkpointer(folder / "ckpts", prefix="demo").latest()
    assert newest is not None
    state = torch.load(folder / "ckpts" / newest[1] / "state.pt", weights_only=True)
    model: dict[str, Any] = state["model"]
    return model


def check_resume(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_at: int
) -> None:
    """Stop at a step, resume, and compare with an uninterrupted run."""
    whole = train(module, tmp_path / "whole", monkeypatch)
    original = Session.step

    def step(self: Session, step: int, **kwargs: Any) -> None:
        """Send SIGTERM during step ``stop_at``."""
        if step == stop_at:
            os.kill(os.getpid(), signal.SIGTERM)
        original(self, step, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Session, "step", step)
        with pytest.raises(SystemExit) as info:
            train(module, tmp_path / "parts", patch)
        assert info.value.code == 76
    resumed = train(module, tmp_path / "parts", monkeypatch)
    assert resumed.keys() == whole.keys()
    for name, value in whole.items():
        assert torch.equal(resumed[name], value), name


def test_mnist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load("mnist")
    rng = np.random.default_rng(0)
    path = tmp_path / "mnist.npz"
    path.write_bytes(b"not MNIST")
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(RuntimeError, match="damaged"):
        module.load_mnist()
    np.savez(
        path,
        x_train=rng.integers(0, 256, (256, 28, 28), dtype=np.uint8),
        y_train=rng.integers(0, 10, 256, dtype=np.uint8),
        x_test=rng.integers(0, 256, (64, 28, 28), dtype=np.uint8),
        y_test=rng.integers(0, 10, 64, dtype=np.uint8),
    )
    monkeypatch.setattr(module, "MNIST_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(module, "BATCH_SIZE", 32)
    check_resume(module, tmp_path, monkeypatch, stop_at=11)  # inside the second epoch


@pytest.mark.filterwarnings("default")
def test_lightning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("lightning")
    pytest.importorskip("sklearn")
    module = load("lightning")
    monkeypatch.setattr(module, "EPOCHS", 3)
    check_resume(module, tmp_path, monkeypatch, stop_at=60)


@pytest.mark.filterwarnings("default")
def test_text_classifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transformers = pytest.importorskip("transformers")
    datasets = pytest.importorskip("datasets")
    module = load("text-classifier")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad"]))
    tokenizer = transformers.BertTokenizerFast(str(vocab))
    config = transformers.BertConfig(
        vocab_size=7, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, num_labels=2,
    )  # fmt: skip

    def rows(count: int) -> Any:
        """Made-up reviews."""
        return datasets.Dataset.from_dict(
            {"text": ["good good", "bad"] * (count // 2), "label": [1, 0] * (count // 2)}
        )

    monkeypatch.setattr(module, "load_dataset", lambda name: {"train": rows(320), "test": rows(20)})
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda name: tokenizer)
    monkeypatch.setattr(
        module.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda name, num_labels: transformers.BertForSequenceClassification(config),
    )
    check_resume(module, tmp_path, monkeypatch, stop_at=13)
