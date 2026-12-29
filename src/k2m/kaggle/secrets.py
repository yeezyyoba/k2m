"""The private ``k2m-secrets`` dataset that carries the storage token to Kaggle.

Kaggle Secrets do not reach kernels pushed from the command line (spike 4), so
the token travels in a private dataset, ``<username>/k2m-secrets``, holding
``k2m_secrets.json`` (ADR-0003). The kernel's entry code loads it into the
environment, where the storage SDKs look for it.

Use a token made only for this purpose, so it can be revoked on its own.
``k2m login`` creates one; ``k2m kaggle secrets`` asks for one at a hidden prompt.
The values are written to a temporary file readable only by you, uploaded, and the file is deleted.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

from k2m.config.models import StorageConfig
from k2m.errors import KaggleError
from k2m.kaggle.cli import KaggleCli
from k2m.kaggle.datasets import dataset_status, upload, wait_until_ready, write_metadata
from k2m.kaggle.entry import SECRETS_FILE
from k2m.kaggle.metadata import SECRETS_SLUG

#: Variable names each storage backend needs, with the expected prefix of each value.
NEEDED: dict[str, dict[str, str]] = {
    "modal_volume": {"MODAL_TOKEN_ID": "ak-", "MODAL_TOKEN_SECRET": "as-"},
    "hf_hub": {"HF_TOKEN": "hf_"},
}


def secrets_ref(username: str) -> str:
    """``<username>/k2m-secrets``."""
    return f"{username}/{SECRETS_SLUG}"


def needed_secrets(storage: StorageConfig) -> dict[str, str]:
    """The variables the storage backend needs on Kaggle, with each value's prefix.

    Raises:
        KaggleError: For ``local`` storage, which a Kaggle machine cannot reach.
    """
    if storage.backend == "local":
        raise KaggleError(
            "storage.backend 'local' is a folder on your machine, which Kaggle cannot reach",
            hint="Use backend: modal_volume (or hf_hub) for runs on Kaggle.",
        )
    return NEEDED[storage.backend]


def check_secrets_dataset(cli: KaggleCli, username: str) -> None:
    """Make sure the secrets dataset exists and is ready.

    Raises:
        KaggleError: ``not_found`` with a hint to create it.
    """
    ref = secrets_ref(username)
    status = dataset_status(cli, ref)
    if status is None:
        raise KaggleError(
            f"the private dataset {ref}, which carries your storage token to Kaggle, does not "
            "exist yet",
            hint="Create it with: k2m login",
            kind="not_found",
        )
    if status != "ready":
        wait_until_ready(cli, ref)


def validate_values(values: Mapping[str, str], needed: Mapping[str, str]) -> None:
    """Check every needed value is present and starts as expected, without showing it.

    Raises:
        KaggleError: Naming the variable, never its value.
    """
    for name, prefix in needed.items():
        value = values.get(name, "")
        if not value:
            raise KaggleError(f"{name} is empty")
        if not value.startswith(prefix):
            raise KaggleError(
                f"{name} should start with {prefix!r}; check you pasted the right value"
            )


def prompt_values(needed: Mapping[str, str], ask: Callable[[str], str]) -> dict[str, str]:
    """Ask for each needed value with ``ask`` (a hidden prompt such as ``getpass``)."""
    return {name: ask(f"{name} ({prefix}...): ").strip() for name, prefix in needed.items()}


def upload_secrets(cli: KaggleCli, username: str, values: Mapping[str, str]) -> str:
    """Create or update the secrets dataset with ``values``.

    The values are written to a temporary file readable only by the current
    user, uploaded, and deleted, also on failure.

    Returns:
        ``"created"`` or ``"versioned"``.
    """
    ref = secrets_ref(username)
    with tempfile.TemporaryDirectory(prefix="k2m-secrets-") as tmp:
        folder = Path(tmp)
        path = folder / SECRETS_FILE
        path.touch(mode=0o600)
        path.write_text(json.dumps(dict(values)), encoding="utf-8")
        write_metadata(folder, ref)
        action = upload(cli, folder, ref, message="k2m: update token")
    wait_until_ready(cli, ref)
    return action
