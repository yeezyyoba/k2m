"""Pack the project and k2m into the single script Kaggle runs.

A Kaggle script kernel is one file. k2m makes that file self-contained:

* the source of :mod:`k2m.kaggle.entry` (the code that runs on Kaggle);
* ``LAUNCH``: the run's settings, as JSON;
* ``BUNDLE``: a base64 ``tar.gz`` of the project folder (the folder holding
  ``k2m.yaml``) plus k2m's own source under ``_k2m_src/``, since k2m is not
  installed on Kaggle.

Carrying the code inside the script means a push never waits for a Kaggle
dataset to be processed, and every kernel version runs exactly the code that
was pushed. Large files belong in ``data.local_path`` (uploaded once as a
dataset, see :mod:`k2m.kaggle.dataset`), not in the project folder, so the
bundle is limited to :data:`MAX_BUNDLE_BYTES`.

The bundle is **reproducible**: the same files give the same bytes (sorted
names, fixed times and owners), so its hash identifies the code that ran.
"""

from __future__ import annotations

import base64
import fnmatch
import gzip
import hashlib
import io
import json
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import k2m
from k2m.config.models import K2mConfig
from k2m.errors import KaggleError
from k2m.kaggle import entry
from k2m.kaggle.metadata import CODE_FILE

#: Largest packed project k2m will put in a kernel script.
MAX_BUNDLE_BYTES = 5 * 1024 * 1024

#: Never packed: version control, environments, caches, checkpoints, outputs.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "*.pyc",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".DS_Store",
    "node_modules",
    ".k2m",
    "runs",
    "wandb",
    "checkpoints",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.safetensors",
    ".env",
    "kaggle.json",
    "access_token",
    "credentials.json",
    ".modal.toml",
)

#: Per-project extra patterns, one glob per line, ``#`` for comments.
IGNORE_FILE = ".k2mignore"

#: What each storage backend needs installed on Kaggle. k2m's own dependencies
#: are listed too: Kaggle has them, but possibly too old.
_BASE_PACKAGES = ["pydantic>=2.6", "PyYAML>=6.0"]
_BACKEND_PACKAGES = {
    "modal_volume": ["modal>=1.0"],
    "hf_hub": ["huggingface_hub>=0.24"],
    "local": [],
}


@dataclass(frozen=True)
class Bundle:
    """A packed project.

    Attributes:
        data: The ``tar.gz`` bytes.
        files: Paths inside the bundle, in order.
        sha256: Hash of ``data``.
    """

    data: bytes
    files: tuple[str, ...]
    sha256: str

    def encoded(self) -> str:
        """The bundle as base64 text, as it is stored in the kernel script."""
        return base64.b64encode(self.data).decode("ascii")


def read_ignore_file(project_dir: Path) -> list[str]:
    """The patterns in the project's ``.k2mignore``, or none if it does not exist."""
    path = project_dir / IGNORE_FILE
    if not path.is_file():
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line.rstrip("/") for line in lines if line and not line.startswith("#")]


def is_excluded(relative: PurePosixPath, patterns: Iterable[str]) -> bool:
    """Whether a path inside the project matches any exclude pattern.

    A pattern matches the whole relative path (``data/*.csv``) or any single
    folder or file name in it (``__pycache__``, ``*.pt``).

    Example:
        >>> is_excluded(PurePosixPath("src/__pycache__/a.pyc"), ["__pycache__"])
        True
        >>> is_excluded(PurePosixPath("data/train.csv"), ["data/*.csv"])
        True
        >>> is_excluded(PurePosixPath("train.py"), ["*.pt"])
        False
    """
    text = str(relative)
    for pattern in patterns:
        if fnmatch.fnmatchcase(text, pattern):
            return True
        if any(fnmatch.fnmatchcase(part, pattern) for part in relative.parts):
            return True
    return False


def collect_files(root: Path, patterns: Iterable[str]) -> list[PurePosixPath]:
    """Every file under ``root`` not excluded by ``patterns``, sorted.

    Excluded folders are not entered. Symbolic links are skipped, so a link
    cannot pull in files from outside the project.
    """
    patterns = list(patterns)
    found: list[PurePosixPath] = []
    pending = [root]
    while pending:
        folder = pending.pop()
        for child in sorted(folder.iterdir()):
            relative = PurePosixPath(child.relative_to(root).as_posix())
            if child.is_symlink() or is_excluded(relative, patterns):
                continue
            if child.is_dir():
                pending.append(child)
            elif child.is_file():
                found.append(relative)
    return sorted(found)


def _add_file(archive: tarfile.TarFile, source: Path, name: str) -> None:
    """Add one file with fixed metadata, so identical files give identical bytes."""
    data = source.read_bytes()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    archive.addfile(info, io.BytesIO(data))


def build_bundle(
    project_dir: Path,
    *,
    exclude: Iterable[str] = (),
    k2m_source: Path | None = None,
    max_bytes: int = MAX_BUNDLE_BYTES,
) -> Bundle:
    """Pack the project folder and k2m's source into a reproducible ``tar.gz``.

    Args:
        project_dir: The folder that holds ``k2m.yaml``.
        exclude: Extra patterns on top of :data:`DEFAULT_EXCLUDES` and ``.k2mignore``.
        k2m_source: k2m's package folder; defaults to the installed one.
        max_bytes: Refuse bundles larger than this.

    Returns:
        The bundle.

    Raises:
        KaggleError: If the bundle is too large; the message lists the largest files.
    """
    patterns = [*DEFAULT_EXCLUDES, *read_ignore_file(project_dir), *exclude]
    source = k2m_source or Path(k2m.__file__).resolve().parent
    project_files = collect_files(project_dir, patterns)
    k2m_files = collect_files(source, ["__pycache__", "*.pyc"])

    raw = io.BytesIO()
    names = []
    with (
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for relative in project_files:
            _add_file(archive, project_dir / relative, str(relative))
            names.append(str(relative))
        for relative in k2m_files:
            name = f"{entry.K2M_SOURCE_DIR}/k2m/{relative}"
            _add_file(archive, source / relative, name)
            names.append(name)
    data = raw.getvalue()
    if len(data) > max_bytes:
        largest = sorted(project_files, key=lambda r: (project_dir / r).stat().st_size)[-5:]
        listing = ", ".join(
            f"{r} ({(project_dir / r).stat().st_size / 1e6:.1f} MB)" for r in reversed(largest)
        )
        raise KaggleError(
            f"the packed project is {len(data) / 1e6:.1f} MB, over the "
            f"{max_bytes / 1e6:.0f} MB limit. Largest files: {listing}",
            hint="Move large files (data, weights) into data.local_path, which is uploaded "
            "once as a Kaggle dataset, or list them in .k2mignore.",
        )
    return Bundle(data, tuple(names), hashlib.sha256(data).hexdigest())


def build_launch(
    config: K2mConfig,
    config_path: Path,
    *,
    data_dataset: str | None,
    needs_secrets: bool,
) -> dict[str, Any]:
    """The settings :func:`k2m.kaggle.entry.main` needs on Kaggle.

    Args:
        config: The loaded config (its paths are absolute).
        config_path: The config file; its folder is the project folder.
        data_dataset: ``owner/slug`` of the attached data dataset, if any.
        needs_secrets: Whether storage needs a token from ``k2m-secrets``.

    Returns:
        JSON-compatible settings. Paths are relative to the project folder.

    Raises:
        KaggleError: If the script or requirements file is outside the project
            folder, so it would not be packed.
    """
    project = config_path.resolve().parent
    launch: dict[str, Any] = {
        "run_name": config.run_name,
        "config": config_path.name,
        "script": _inside(config.script, project, "script"),
        "requirements": (
            _inside(config.requirements, project, "requirements") if config.requirements else None
        ),
        "packages": [*_BASE_PACKAGES, *_BACKEND_PACKAGES[config.storage.backend]],
        "data_dataset": data_dataset,
        "needs_secrets": needs_secrets,
        "k2m_version": k2m.__version__,
    }
    return launch


def _inside(path: Path, project: Path, field: str) -> str:
    """``path`` relative to the project folder, as POSIX text."""
    resolved = (project / path).resolve()
    try:
        return resolved.relative_to(project).as_posix()
    except ValueError as exc:
        raise KaggleError(
            f"{field} {path} is outside the project folder {project}, so it would not be "
            "sent to Kaggle",
            hint="Keep the training script and requirements.txt next to k2m.yaml or below it.",
        ) from exc


def kernel_script(launch: dict[str, Any], bundle: Bundle) -> str:
    """The complete kernel script: the entry code, ``LAUNCH``, ``BUNDLE`` and a call to it.

    Args:
        launch: From :func:`build_launch`.
        bundle: From :func:`build_bundle`.

    Returns:
        Python source text.
    """
    source = Path(entry.__file__).read_text(encoding="utf-8")
    settings = base64.b64encode(json.dumps(launch, sort_keys=True).encode("utf-8")).decode()
    return (
        f"# Generated by k2m {k2m.__version__} for run {launch['run_name']!r}. Do not edit:\n"
        "# k2m pushes a new version of this kernel for each run.\n"
        f"# Bundle sha256: {bundle.sha256}\n\n"
        f"{source}\n\n"
        f'LAUNCH = json.loads(base64.b64decode("{settings}").decode("utf-8"))\n'
        f'BUNDLE = "{bundle.encoded()}"\n\n'
        'if __name__ == "__main__":\n'
        "    sys.exit(main(LAUNCH, BUNDLE))\n"
    )


def write_kernel_folder(folder: Path, script: str, metadata: dict[str, Any]) -> Path:
    """Write the kernel script and ``kernel-metadata.json`` into ``folder``.

    Returns:
        The folder, ready for ``kaggle kernels push -p``.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / CODE_FILE).write_text(script, encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return folder
