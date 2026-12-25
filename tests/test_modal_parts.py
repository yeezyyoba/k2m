"""Tests for the Modal runner's parts: cost, ledger, SDK errors, data, image, launcher."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from k2m.config.models import K2mConfig, ModalConfig
from k2m.errors import KaggleError, ModalError
from k2m.modal_runner import remote
from k2m.modal_runner.cost import (
    CPU_USD_PER_SECOND,
    GPU_USD_PER_SECOND,
    MEMORY_USD_PER_SECOND,
    parse_gpu,
    plan_call,
    usd_per_second,
)
from k2m.modal_runner.data_sync import COMPLETE_MARKER, local_data, sync_folder
from k2m.modal_runner.image import TORCH_CPU_INDEX, build_image
from k2m.modal_runner.launcher import Launcher, modal_timeout
from k2m.modal_runner.ledger import CallRecord, Ledger
from k2m.modal_runner.sdk import call_modal, classify, load_sdk
from tests import fake_modal_sdk as fake
from tests.fake_modal import FakeVolume
from tests.fake_modal_sdk import PENDING, FakeModal
from tests.kaggle_fakes import FakeKaggle


def config(**sections: Any) -> K2mConfig:
    """A valid config with the given sections."""
    base = {"run_name": "demo", "script": "train.py", "storage": {"volume": "vol"}}
    return K2mConfig.model_validate({**base, **sections})


# ------------------------------------------------------------------- cost
def test_price_adds_gpu_cpu_and_memory() -> None:
    base = 2 * CPU_USD_PER_SECOND + 16 * MEMORY_USD_PER_SECOND
    assert usd_per_second(ModalConfig(gpu="none")) == pytest.approx(base)
    assert usd_per_second(ModalConfig(gpu="L4")) == pytest.approx(base + GPU_USD_PER_SECOND["L4"])
    two = usd_per_second(ModalConfig(gpu="H100:2"))
    assert two == pytest.approx(base + 2 * GPU_USD_PER_SECOND["H100"])


def test_price_can_be_overridden_and_unknown_gpus_need_it() -> None:
    base = usd_per_second(ModalConfig(gpu="none"))
    assert usd_per_second(ModalConfig(gpu="X1", gpu_usd_per_hour=3.6)) == pytest.approx(
        base + 0.001
    )
    with pytest.raises(ModalError, match="could not enforce the spending cap") as info:
        usd_per_second(ModalConfig(gpu="X1"))
    assert "gpu_usd_per_hour" in (info.value.hint or "")


def test_bad_gpu_count() -> None:
    with pytest.raises(ModalError, match="not valid"):
        parse_gpu("A100:two")


def test_call_is_limited_by_time_or_by_money() -> None:
    by_time = plan_call(ModalConfig(gpu="L4", time_budget_hours=1), spent_usd=0)
    assert by_time.limited_by == "time_budget"
    assert by_time.seconds == 3600
    by_money = plan_call(ModalConfig(gpu="H100", spend_cap_usd=2), spent_usd=1)
    assert by_money.limited_by == "spend_cap"
    assert by_money.max_usd == pytest.approx(1.0)  # exactly what was left


def test_used_up_cap_refuses_to_start() -> None:
    with pytest.raises(ModalError) as info:
        plan_call(ModalConfig(spend_cap_usd=5), spent_usd=4.999)
    assert info.value.kind == "spend_cap"
    assert plan_call(ModalConfig(time_budget_hours=0.005), spent_usd=0).seconds == 18


# ----------------------------------------------------------------- ledger
def record(call_id: str, seconds: float | None = None) -> CallRecord:
    """A call at one cent per second with a 100-second budget."""
    return CallRecord(
        call_id=call_id, app_name="k2m-demo", launched_unix=0, budget_seconds=100,
        usd_per_second=0.01, seconds=seconds,
    )  # fmt: skip


def test_ledger_keeps_calls_and_counts_unknown_ones_in_full(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "calls.json"
    ledger = Ledger(path)
    assert ledger.last is None and ledger.spent_usd == 0
    ledger.add(record("fc-1", seconds=20))
    ledger.add(record("fc-2"))
    again = Ledger(path)
    assert again.last is not None and again.last.call_id == "fc-2"
    assert again.spent_usd == pytest.approx(0.2 + 1.0)
    again.finish("fc-2", 50)
    assert Ledger(path).spent_usd == pytest.approx(0.7)


def test_damaged_ledger_is_an_error_not_zero_spent(tmp_path: Path) -> None:
    (tmp_path / "calls.json").write_text("{oops")
    with pytest.raises(ModalError, match="records what this run has spent"):
        Ledger(tmp_path / "calls.json")


# -------------------------------------------------------------------- sdk
@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (fake.AuthError("bad token"), "auth"),
        (RuntimeError("Token missing. Could not authenticate client."), "auth"),
        (RuntimeError("Please add a payment method to use L4 GPU functions."), "payment"),
        (RuntimeError("Image build for im-1 failed"), "build"),
        (fake.ServiceError("unavailable"), "network"),
        (RuntimeError("odd"), "other"),
    ],
)
def test_sdk_errors_are_classified(error: Exception, kind: str) -> None:
    found = classify(error, "deploy the run")
    assert found.kind == kind
    assert str(error) in found.message
    assert kind == "other" or found.hint


def test_dropped_connections_are_retried_and_others_are_not() -> None:
    answers: list[Any] = [fake.ServiceError("blip"), fake.ServiceError("blip"), "ok"]
    sleeps: list[float] = []

    def operation() -> str:
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return str(item)

    assert call_modal(operation, what="x", sleep=sleeps.append) == "ok"
    assert len(sleeps) == 2
    answers[:] = [fake.AuthError("no"), "never reached"]
    with pytest.raises(ModalError):
        call_modal(operation, what="x", sleep=sleeps.append)
    assert answers == ["never reached"]


def test_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "modal", None)
    with pytest.raises(ModalError) as info:
        load_sdk()
    assert info.value.kind == "missing_sdk"


# ------------------------------------------------------------------- data
def test_data_is_uploaded_once_per_version(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.csv").write_text("1")
    (tmp_path / "sub" / "b.csv").write_text("2")
    volume = FakeVolume()
    name, action = sync_folder(volume, tmp_path)
    assert action == "uploaded"
    assert volume.files[f"{name}/sub/b.csv"] == b"2"
    assert sync_folder(volume, tmp_path) == (name, "unchanged")
    (tmp_path / "a.csv").write_text("changed")
    other, action = sync_folder(volume, tmp_path)
    assert action == "uploaded" and other != name
    assert volume.files[f"{name}/a.csv"] == b"1"  # a running call keeps its data


def test_interrupted_upload_is_repeated(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("1")
    volume = FakeVolume()
    name, _ = sync_folder(volume, tmp_path)
    del volume.files[f"{name}/{COMPLETE_MARKER}"]
    assert sync_folder(volume, tmp_path) == (name, "uploaded")


def test_local_data(tmp_path: Path) -> None:
    def no_cli() -> Any:
        raise AssertionError("Kaggle is not needed")

    assert local_data(config(), tmp_path, no_cli) is None
    (tmp_path / "d").mkdir()
    with_data = config(data={"local_path": str(tmp_path / "d")})
    with pytest.raises(ModalError, match="missing or empty"):
        local_data(with_data, tmp_path, no_cli)
    (tmp_path / "d" / "x").write_text("1")
    assert local_data(with_data, tmp_path, no_cli) == tmp_path / "d"


def test_kaggle_dataset_is_downloaded_once(tmp_path: Path) -> None:
    cfg = config(data={"kaggle_dataset": "zalando/fashion"})
    broken = FakeKaggle().on("download", output="404 - Not Found", code=1)
    with pytest.raises(KaggleError):
        local_data(cfg, tmp_path, broken.cli)
    kaggle = FakeKaggle().on("download", output="done")
    folder = local_data(cfg, tmp_path, kaggle.cli)
    assert folder == tmp_path / ".k2m" / "data" / "zalando--fashion"
    assert local_data(cfg, tmp_path, kaggle.cli) == folder
    assert len(kaggle.calls) == 1


# --------------------------------------------------------- image, launcher
def test_image_layers(tmp_path: Path) -> None:
    sdk = FakeModal()
    gpu = build_image(sdk, gpu=True, packages=["modal>=1.0"], requirements=tmp_path / "r.txt")
    assert [step[0] for step in gpu.steps] == [
        "debian_slim", "pip_install", "pip_install", "pip_install_from_requirements",
        "add_local_python_source",
    ]  # fmt: skip
    cpu = build_image(sdk, gpu=False, packages=[], requirements=None)
    assert ("pip_install", ("torch",), {"index_url": TORCH_CPU_INDEX}) in cpu.steps


def deploy(sdk: FakeModal, cfg: K2mConfig, **options: Any) -> dict[str, Any]:
    """Deploy with defaults and return what was deployed."""
    defaults: dict[str, Any] = {
        "packages": [], "requirements": None, "budget_seconds": 3600.0,
        "data_volume": None, "secrets": {},
    }  # fmt: skip
    Launcher(sdk, cfg).deploy(**{**defaults, **options})
    return sdk.deployed[-1]


def test_deploy_options() -> None:
    sdk = FakeModal()
    options = deploy(sdk, config(), show_build=True)
    assert options["app"] == "k2m-demo"
    assert options["function"] is remote.train
    assert options["gpu"] == "L4:1"
    assert options["cpu"] == (2.0, 2.0) and options["memory"] == (16384, 16384)
    assert options["timeout"] == 4200
    assert options["max_containers"] == 1 and options["single_use_containers"] is True
    assert list(options["volumes"]) == [remote.CKPT_MOUNT]
    assert sdk.build_shown == 1
    cpu = deploy(
        sdk,
        config(storage={"backend": "hf_hub", "repo_id": "a/b"}, modal={"gpu": "none"}),
        secrets={"HF_TOKEN": "hf_x"},
    )
    assert cpu["gpu"] is None
    assert cpu["volumes"] == {}
    assert cpu["secrets"] == [{"HF_TOKEN": "hf_x"}]


def test_modal_limit_is_capped_at_24_hours() -> None:
    assert modal_timeout(24 * 3600) == 86400


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (fake.InputCancellation(), "cancelled"),
        (fake.FunctionTimeoutError(), "time limit"),
        (fake.OutputExpiredError(), "more than a week ago"),
        (fake.RemoteError("worker lost"), "worker lost"),
    ],
)
def test_poll_when_modal_ended_the_call(result: BaseException, message: str) -> None:
    end = Launcher(FakeModal(result), config()).poll("fc-1")
    assert end is not None and end.exit_code is None
    assert message in end.message


def test_poll_pending_and_unreachable() -> None:
    assert Launcher(FakeModal(PENDING), config()).poll("fc-1") is None
    with pytest.raises(ModalError) as info:
        Launcher(FakeModal(fake.ServiceError("blip")), config()).poll("fc-1")
    assert info.value.kind == "network"
    with pytest.raises(KeyboardInterrupt):
        Launcher(FakeModal(KeyboardInterrupt()), config()).poll("fc-1")


def test_real_sdk_accepts_the_definition(tmp_path: Path) -> None:
    """Build the image and function with the installed ``modal``; nothing is contacted."""
    sdk = pytest.importorskip("modal")
    (tmp_path / "requirements.txt").write_text("rich\n")
    app = sdk.App("k2m-demo", include_source=False)
    image = build_image(
        sdk, gpu=False, packages=["modal>=1.0"], requirements=tmp_path / "requirements.txt"
    )
    function = app.function(
        name="train", image=image, gpu="L4:1", cpu=(2.0, 2.0), memory=(16384, 16384),
        timeout=600, max_containers=1, single_use_containers=True,
        volumes={remote.CKPT_MOUNT: sdk.Volume.from_name("v")}, secrets=[],
    )(remote.train)  # fmt: skip
    assert function is not None
