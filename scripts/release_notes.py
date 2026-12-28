"""Print the changelog section of a version, for its GitHub release.

    python scripts/release_notes.py v1.0.0

A trial such as ``v1.0.0rc1`` uses the section of the version it leads to. Fails if
there is no such section, so a release cannot go out without notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

BLOB = "https://github.com/yeezyyoba/k2m/blob"
CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def notes(tag: str, changelog: str) -> str:
    """The text under ``## [version]``.

    Raises:
        ValueError: If the tag is not a version, or has no section or an empty one.
    """
    match = re.fullmatch(r"v(\d+\.\d+\.\d+)(rc\d+)?", tag)
    if match is None:
        raise ValueError(f"{tag!r} is not a version tag such as v1.2.3 or v1.2.3rc1")
    version, trial = match.groups()
    section = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S
    )
    text = section.group(1).strip() if section else ""
    if not text:
        raise ValueError(f"CHANGELOG.md has no notes under '## [{version}]'")
    # Links in the changelog are relative to the repository; on a release page they are not.
    text = re.sub(r"\]\((?!https?://|#)", f"]({BLOB}/{tag}/", text)
    if trial:
        trial_note = f"**A trial release of {version}.** `pip install k2m` does not pick it."
        text = f"{trial_note}\n\n{text}"
    return text


if __name__ == "__main__":
    try:
        print(notes(sys.argv[1], CHANGELOG.read_text(encoding="utf-8")))
    except (IndexError, ValueError) as exc:
        sys.exit(f"error: {exc or 'give a tag, such as v1.0.0'}")
