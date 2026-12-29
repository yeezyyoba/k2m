"""Check that a project is ready to run, for ``k2m check`` and ``k2m init``.

``k2m run`` stops at the first problem. Setting up two platforms has several
steps, so here every check runs and each one that fails says how to fix it.
Nothing is started and nothing costs money. The checkpoint Volume is created if
it does not exist yet.

A missing payment method on Modal cannot be seen from here: Modal only says so
when a GPU app is deployed, which ``k2m run`` does before it starts Kaggle.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from k2m.config.models import K2mConfig
from k2m.errors import K2mError, KaggleError, ModalError
from k2m.kaggle.auth import check_access, find_credentials, find_username, signed_in_username
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.package import build_bundle, build_launch
from k2m.kaggle.secrets import check_secrets_dataset, needed_secrets, secrets_ref
from k2m.modal_runner.cost import describe_gpu, usd_per_second
from k2m.modal_runner.sdk import call_modal, error_name, load_sdk
from k2m.storage.base import Storage
from k2m.storage.factory import make_storage


class Level(Enum):
    """How a check ended."""

    OK = "ok"
    WARNING = "warning"  # may be fine
    PROBLEM = "problem"  # `k2m run` would fail


@dataclass(frozen=True)
class Check:
    """The result of one check.

    Attributes:
        name: What was checked.
        level: How it ended.
        detail: What was found.
        hint: How to fix it.
    """

    name: str
    level: Level
    detail: str
    hint: str | None = None


def _problem(name: str, exc: K2mError) -> Check:
    """A failed check, from the error."""
    return Check(name, Level.PROBLEM, exc.message, exc.hint)


def run_checks(
    config: K2mConfig,
    config_path: Path,
    *,
    make_cli: Callable[[], KaggleCli] = KaggleCli,
    get_sdk: Callable[[], Any] = load_sdk,
    open_storage: Callable[..., Storage] = make_storage,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Iterator[Check]:
    """Run every check, giving each result as soon as it is known.

    Args:
        config: The loaded ``k2m.yaml``.
        config_path: Its path.
        make_cli: Creates the Kaggle CLI.
        get_sdk: Imports the ``modal`` package.
        open_storage: Connects to checkpoint storage.
        environ: Environment variables; defaults to ``os.environ``.
        home: Home folder, for credentials.
    """
    env = os.environ if environ is None else environ
    yield _check_script(config)
    yield _check_project(config, config_path)
    if config.kaggle.enabled:
        yield from _check_kaggle(config, make_cli, env, home)
    modal_ok = _check_modal(config, get_sdk, env)
    yield modal_ok
    if config.storage.backend == "modal_volume" and modal_ok.level is Level.PROBLEM:
        return  # the same problem again
    yield _check_storage(config, open_storage, env)


def _check_script(config: K2mConfig) -> Check:
    """The script exists and uses k2m."""
    if not config.script.is_file():
        return Check(
            "script",
            Level.PROBLEM,
            f"{config.script} does not exist",
            "Set script: in k2m.yaml to your training script. `k2m init` in an empty folder "
            "writes a working one.",
        )
    if "k2m" not in config.script.read_text(encoding="utf-8", errors="replace"):
        return Check(
            "script",
            Level.WARNING,
            f"{config.script.name} does not mention k2m, so it may not save checkpoints",
            "Use k2m's Session in the training loop: "
            "https://github.com/yeezyyoba/k2m/blob/main/docs/quickstart.md",
        )
    return Check("script", Level.OK, config.script.name)


def _check_project(config: K2mConfig, config_path: Path) -> Check:
    """Everything that is sent to the platforms exists and is small enough."""
    if config.requirements is not None and not config.requirements.is_file():
        return Check(
            "project",
            Level.PROBLEM,
            f"{config.requirements} does not exist",
            "Create it, or remove requirements: from k2m.yaml.",
        )
    data = config.data.local_path
    if data is not None and not data.is_dir():
        return Check(
            "project",
            Level.PROBLEM,
            f"the data folder {data} does not exist",
            "Set data.local_path in k2m.yaml to the folder that holds your data.",
        )
    try:
        build_launch(config, config_path, data_dataset=None, needs_secrets=False)
        bundle = build_bundle(config_path.resolve().parent)
    except K2mError as exc:
        return _problem("project", exc)
    return Check("project", Level.OK, f"{len(bundle.data) / 1024:.0f} KB to send with each run")


def _check_kaggle(
    config: K2mConfig,
    make_cli: Callable[[], KaggleCli],
    env: Mapping[str, str],
    home: Path | None,
) -> Iterator[Check]:
    """Kaggle can be reached with this account, and has the storage token."""
    try:
        cli = make_cli()
        credentials = find_credentials(env, home)
        username = find_username(config.kaggle.username, env, home)
        check_access(cli)
    except K2mError as exc:
        yield _problem("Kaggle", exc)
        return
    actual = signed_in_username(env, home)
    if actual is not None and actual.lower() != username.lower():
        yield Check(
            "Kaggle",
            Level.PROBLEM,
            f"k2m.yaml says {username}, but you are signed in as {actual}",
            f"Set kaggle.username: {actual} in k2m.yaml.",
        )
        return
    yield Check("Kaggle", Level.OK, f"signed in as {username} ({credentials.source})")
    try:
        if needed_secrets(config.storage):
            check_secrets_dataset(cli, username)
            yield Check("storage token on Kaggle", Level.OK, secrets_ref(username))
    except KaggleError as exc:
        yield _problem("storage token on Kaggle", exc)


def _check_modal(config: K2mConfig, get_sdk: Callable[[], Any], env: Mapping[str, str]) -> Check:
    """Modal is installed and signed in, and k2m knows what the GPU costs."""
    try:
        sdk = get_sdk()
        price = usd_per_second(config.modal) * 3600

        def ask() -> None:
            """Make one cheap call that needs a valid token."""
            try:
                sdk.Volume.from_name("k2m-sign-in-check", create_if_missing=False).hydrate()
            except Exception as exc:
                if error_name(exc) != "NotFoundError":  # not found: signed in
                    raise

        call_modal(ask, what="sign in")
        if config.storage.backend == "hf_hub" and not env.get("HF_TOKEN"):
            raise ModalError(
                "HF_TOKEN is not set, so a run on Modal could not reach your Hugging Face "
                "repository",
                hint="Create a token with write access at huggingface.co/settings/tokens and "
                "export HF_TOKEN in this terminal.",
            )
    except K2mError as exc:
        return _problem("Modal", exc)
    detail = (
        f"signed in; {describe_gpu(config.modal.gpu)}, about ${price:.2f}/h, stops at "
        f"${config.modal.spend_cap_usd:g}"
    )
    if config.modal.gpu.lower() != "none":
        detail += " (GPUs need a payment method on Modal; `k2m run` checks that first)"
    return Check("Modal", Level.OK, detail)


def _check_storage(
    config: K2mConfig, open_storage: Callable[..., Storage], env: Mapping[str, str]
) -> Check:
    """Checkpoint storage can be read from here."""
    try:
        open_storage(config.storage, environ=env).list(config.run_name)
    except K2mError as exc:
        return _problem("checkpoint storage", exc)
    storage = config.storage
    where = storage.volume or storage.repo_id or str(storage.path)
    return Check("checkpoint storage", Level.OK, where)
