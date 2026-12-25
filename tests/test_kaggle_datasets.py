"""Tests for k2m.kaggle.datasets, k2m.kaggle.dataset and k2m.kaggle.secrets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from k2m.config.models import K2mConfig, StorageConfig
from k2m.errors import KaggleError
from k2m.kaggle.cli import CliResult
from k2m.kaggle.dataset import STATE_FILE, data_dataset_ref, folder_hash, sync_data
from k2m.kaggle.datasets import dataset_status, upload, wait_until_ready
from k2m.kaggle.secrets import (
    check_secrets_dataset,
    needed_secrets,
    prompt_values,
    upload_secrets,
    validate_values,
)
from tests.kaggle_fakes import FakeKaggle


def config(tmp_path: Path, **data: object) -> K2mConfig:
    """A config with the given data section."""
    return K2mConfig.model_validate(
        {
            "run_name": "demo",
            "script": "train.py",
            "storage": {"volume": "v"},
            "data": data,
        }
    )


@pytest.mark.parametrize(
    ("output", "code", "expected"),
    [("ready", 0, "ready"), ('"pending"', 0, "pending"), ("404 - Not Found", 1, None),
     ("Dataset not found", 0, None), ("", 0, "unknown")],
)  # fmt: skip
def test_dataset_status(output: str, code: int, expected: str | None) -> None:
    fake = FakeKaggle().on("status", output=output, code=code)
    assert dataset_status(fake.cli(), "me/d") == expected


def test_dataset_status_raises_on_other_errors() -> None:
    fake = FakeKaggle().on("status", output="401 - Unauthorized", code=1)
    with pytest.raises(KaggleError) as info:
        dataset_status(fake.cli(), "me/d")
    assert info.value.kind == "auth"


def test_upload_creates_then_versions(tmp_path: Path) -> None:
    fake = FakeKaggle().on("status", output="404", code=1, once=True).on("create")
    assert upload(fake.cli(), tmp_path, "me/d", message="m") == "created"
    fake.on("status", output="ready").on("version")
    assert upload(fake.cli(), tmp_path, "me/d", message="m") == "versioned"
    assert fake.called("--dir-mode", "zip") == [fake.called("create")[0], fake.called("version")[0]]


def test_wait_until_ready_polls() -> None:
    answers = iter(["pending", "pending", "ready"])
    fake = FakeKaggle().on_call("status", answer=lambda args: CliResult(args, 0, next(answers)))
    sleeps: list[float] = []
    wait_until_ready(fake.cli(), "me/d", poll=3, sleep=sleeps.append)
    assert sleeps == [3, 3]


def test_wait_until_ready_reports_processing_errors() -> None:
    fake = FakeKaggle().on("status", output="error")
    with pytest.raises(KaggleError, match="could not process"):
        wait_until_ready(fake.cli(), "me/d", sleep=lambda s: None)


def test_wait_until_ready_times_out() -> None:
    fake = FakeKaggle().on("status", output="pending")
    now = iter([0.0, 10.0, 20.0])
    with pytest.raises(KaggleError) as info:
        wait_until_ready(fake.cli(), "me/d", timeout=15, sleep=lambda s: None,
                         clock=lambda: next(now))  # fmt: skip
    assert info.value.kind == "timeout"


def test_folder_hash_follows_content_and_names(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("1")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("2")
    first = folder_hash(tmp_path)
    (tmp_path / "a.txt").touch()
    assert folder_hash(tmp_path) == first
    (tmp_path / "sub" / "b.txt").rename(tmp_path / "sub" / "c.txt")
    assert folder_hash(tmp_path) != first


def test_data_dataset_ref(tmp_path: Path) -> None:
    assert data_dataset_ref(config(tmp_path), "me") is None
    assert data_dataset_ref(config(tmp_path, local_path=str(tmp_path)), "me") == "me/k2m-demo-data"
    assert data_dataset_ref(config(tmp_path, kaggle_dataset="o/x"), "me") == "o/x"


def test_sync_without_data(tmp_path: Path) -> None:
    assert sync_data(FakeKaggle().cli(), config(tmp_path), tmp_path, "me") == (None, "none")


def test_sync_existing_dataset_is_just_attached(tmp_path: Path) -> None:
    fake = FakeKaggle()
    assert sync_data(fake.cli(), config(tmp_path, kaggle_dataset="o/x"), tmp_path, "me") == (
        "o/x",
        "attached",
    )
    assert fake.calls == []


def test_sync_uploads_once_then_skips(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("x,y\n1,2\n")
    uploaded: list[list[str]] = []

    def record(args: tuple[str, ...]) -> CliResult:
        folder = Path(args[args.index("-p") + 1])
        uploaded.append(sorted(p.name for p in folder.iterdir()))
        meta = json.loads((folder / "dataset-metadata.json").read_text())
        assert meta["id"] == "me/k2m-demo-data"
        return CliResult(args, 0, "Dataset is being created")

    fake = (
        FakeKaggle()
        .on("status", output="404", code=1, once=True)
        .on_call("create", answer=record)
        .on("status", output="ready")
    )
    cfg = config(tmp_path, local_path=str(data))
    assert sync_data(fake.cli(), cfg, tmp_path, "me") == ("me/k2m-demo-data", "created")
    assert uploaded == [["dataset-metadata.json", "train.csv"]]
    assert "me/k2m-demo-data" in (tmp_path / STATE_FILE).read_text()

    assert sync_data(fake.cli(), cfg, tmp_path, "me") == ("me/k2m-demo-data", "unchanged")
    assert len(uploaded) == 1

    (data / "train.csv").write_text("changed")
    fake.on("version", output="ok")
    assert sync_data(fake.cli(), cfg, tmp_path, "me")[1] == "versioned"


def test_sync_refuses_empty_data_and_others_datasets(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(KaggleError, match="missing or empty"):
        sync_data(FakeKaggle().cli(), config(tmp_path, local_path=str(tmp_path / "empty")),
                  tmp_path, "me")  # fmt: skip
    (tmp_path / "empty" / "f").write_text("1")
    cfg = config(tmp_path, local_path=str(tmp_path / "empty"), kaggle_dataset="other/x")
    with pytest.raises(KaggleError, match="belongs to another account"):
        sync_data(FakeKaggle().cli(), cfg, tmp_path, "me")


def test_damaged_state_file_means_upload_again(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "f").write_text("1")
    (tmp_path / STATE_FILE).parent.mkdir()
    (tmp_path / STATE_FILE).write_text("[not, a, dict]")
    fake = FakeKaggle().on("status", output="ready").on("version")
    cfg = config(tmp_path, local_path=str(data))
    assert sync_data(fake.cli(), cfg, tmp_path, "me")[1] == "versioned"


def test_needed_secrets() -> None:
    assert set(needed_secrets(StorageConfig(volume="v"))) == {
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
    }
    assert needed_secrets(StorageConfig(backend="hf_hub", repo_id="a/b")) == {"HF_TOKEN": "hf_"}
    with pytest.raises(KaggleError, match="Kaggle cannot reach"):
        needed_secrets(StorageConfig(backend="local", path=Path("/x")))


def test_check_secrets_dataset() -> None:
    check_secrets_dataset(FakeKaggle().on("status", output="ready").cli(), "me")
    with pytest.raises(KaggleError) as info:
        check_secrets_dataset(FakeKaggle().on("status", output="404", code=1).cli(), "me")
    assert "k2m kaggle secrets" in (info.value.hint or "")
    answers = iter(["pending", "ready"])
    fake = FakeKaggle().on_call("status", answer=lambda a: CliResult(a, 0, next(answers)))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("time.sleep", lambda s: None)
        check_secrets_dataset(fake.cli(), "me")


def test_validate_values_never_shows_a_value() -> None:
    needed = {"MODAL_TOKEN_ID": "ak-", "MODAL_TOKEN_SECRET": "as-"}
    validate_values({"MODAL_TOKEN_ID": "ak-1", "MODAL_TOKEN_SECRET": "as-2"}, needed)
    with pytest.raises(KaggleError) as info:
        validate_values({"MODAL_TOKEN_ID": "ak-1", "MODAL_TOKEN_SECRET": "wrong-secret"}, needed)
    assert "wrong-secret" not in info.value.message
    with pytest.raises(KaggleError, match="MODAL_TOKEN_ID is empty"):
        validate_values({}, needed)


def test_prompt_values() -> None:
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        return " hf_x "

    assert prompt_values({"HF_TOKEN": "hf_"}, ask) == {"HF_TOKEN": "hf_x"}
    assert asked == ["HF_TOKEN (hf_...): "]


def test_upload_secrets_writes_a_private_file_then_deletes_it(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def record(args: tuple[str, ...]) -> CliResult:
        folder = Path(args[args.index("-p") + 1])
        secret = folder / "k2m_secrets.json"
        seen["mode"] = secret.stat().st_mode & 0o777
        seen["values"] = json.loads(secret.read_text())
        seen["folder"] = folder
        return CliResult(args, 0, "ok")

    fake = (
        FakeKaggle()
        .on("status", output="404", code=1, once=True)
        .on_call("create", answer=record)
        .on("status", output="ready")
    )
    assert upload_secrets(fake.cli(), "me", {"HF_TOKEN": "hf_x"}) == "created"
    assert seen["mode"] == 0o600
    assert seen["values"] == {"HF_TOKEN": "hf_x"}
    assert not Path(str(seen["folder"])).exists()
