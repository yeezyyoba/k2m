"""Spike helper: put a Modal token into a private Kaggle Dataset.

Kaggle Secrets do not reach kernels pushed from the CLI (spike 4), so this
tests the workaround: a private dataset named ``k2m-secrets`` holding
``k2m_secrets.json``, attached to the kernel through ``dataset_sources``.

Usage (from the repository root, venv active)::

    python spikes/kaggle_hello/make_secrets_dataset.py --username YOUR_KAGGLE_USERNAME

You are asked for the Modal token ID and secret; nothing is echoed to the
screen. Use a Modal token made only for Kaggle, so it can be revoked on its own.
The files are written to a temporary folder that is deleted afterwards.
"""

from __future__ import annotations

import argparse
import getpass
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SLUG = "k2m-secrets"
FILENAME = "k2m_secrets.json"


def main() -> int:
    """Ask for the token, then create (or update) the private dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--username", required=True, help="your Kaggle username")
    args = parser.parse_args()

    token_id = getpass.getpass("Modal token ID (ak-...): ").strip()
    token_secret = getpass.getpass("Modal token secret (as-...): ").strip()
    if not token_id.startswith("ak-") or not token_secret.startswith("as-"):
        print(
            "Expected an ID starting with 'ak-' and a secret starting with 'as-'.", file=sys.stderr
        )
        return 2

    folder = Path(tempfile.mkdtemp(prefix="k2m-secrets-"))
    try:
        secrets = {"MODAL_TOKEN_ID": token_id, "MODAL_TOKEN_SECRET": token_secret}
        (folder / FILENAME).write_text(json.dumps(secrets), encoding="utf-8")
        (folder / FILENAME).chmod(0o600)
        metadata = {
            "title": SLUG,
            "id": f"{args.username}/{SLUG}",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (folder / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

        # `datasets create` makes a private dataset unless --public is passed.
        result = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(folder)],
            capture_output=True,
            text=True,
            check=False,
        )
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0 or "already" in output.lower():
            # The dataset exists: upload a new version instead (e.g. a rotated token).
            result = subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(folder), "-m", "Update token"],
                capture_output=True,
                text=True,
                check=False,
            )
            output = (result.stdout + result.stderr).strip()
        print(output)
        return result.returncode
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # never leave the token on disk


if __name__ == "__main__":
    sys.exit(main())
