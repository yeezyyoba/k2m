"""Tests for k2m.kaggle.package and k2m.kaggle.metadata."""

from __future__ import annotations

import ast
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from k2m.config.loader import load_config
from k2m.errors import KaggleError
from k2m.kaggle.metadata import CODE_FILE, build_metadata, kernel_slug
from k2m.kaggle.package import (
    build_bundle,
    build_launch,
    collect_files,
    kernel_script,
    write_kernel_folder,
)


def make_project(root: Path) -> Path:
    """A small project folder with files that should and should not be packed."""
    files = {
        "k2m.yaml": "run_name: demo\nscript: train.py\nstorage:\n  volume: vol\n",
        "train.py": "print('training')\n",
        "lib/helpers.py": "X = 1\n",
        "lib/__pycache__/helpers.cpython-313.pyc": "junk",
        ".git/HEAD": "ref",
        ".venv/bin/python": "",
        "runs/qs/step-1/state.pt": "big",
        "weights.pt": "big",
        "notes/secret.txt": "keep out",
        ".k2mignore": "# comment\nnotes/\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def names_in(data: bytes) -> list[str]:
    """The member names of a tar.gz."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        return archive.getnames()


def test_only_project_files_are_packed(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    files = collect_files(project, [".git", ".venv", "__pycache__", "runs", "*.pt", "notes"])
    assert files == [
        PurePosixPath(".k2mignore"),
        PurePosixPath("k2m.yaml"),
        PurePosixPath("lib/helpers.py"),
        PurePosixPath("train.py"),
    ]


def test_bundle_contains_project_and_k2m(tmp_path: Path) -> None:
    bundle = build_bundle(make_project(tmp_path / "p"))
    names = names_in(bundle.data)
    assert {"k2m.yaml", "train.py", "lib/helpers.py"} <= set(names)
    assert "_k2m_src/k2m/session.py" in names
    assert "_k2m_src/k2m/kaggle/entry.py" in names
    assert not any("notes" in n or ".pt" in n or "__pycache__" in n for n in names)
    assert names == list(bundle.files)


def test_bundle_is_reproducible(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    first = build_bundle(project)
    (project / "train.py").touch()  # a new modification time must not change the bytes
    second = build_bundle(project)
    assert first.sha256 == second.sha256
    (project / "train.py").write_text("print('changed')\n")
    assert build_bundle(project).sha256 != first.sha256


def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    (project / "link.txt").symlink_to(outside)
    assert "link.txt" not in names_in(build_bundle(project).data)


def test_bundle_too_large_names_the_largest_files(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    (project / "data.bin").write_bytes(bytes(range(256)) * 4000)
    with pytest.raises(KaggleError) as info:
        build_bundle(project, max_bytes=10_000)
    assert "data.bin" in info.value.message
    assert "data.local_path" in (info.value.hint or "")


def test_launch_settings(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    (project / "requirements.txt").write_text("numpy\n")
    config_path = project / "k2m.yaml"
    config_path.write_text(config_path.read_text() + "requirements: requirements.txt\n")
    config = load_config(config_path)
    launch = build_launch(config, config_path, data_dataset="me/k2m-demo-data", needs_secrets=True)
    assert launch["script"] == "train.py"
    assert launch["config"] == "k2m.yaml"
    assert launch["requirements"] == "requirements.txt"
    assert "modal>=1.0" in launch["packages"]
    assert launch["data_dataset"] == "me/k2m-demo-data"
    assert launch["needs_secrets"] is True


def test_script_outside_the_project_is_refused(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    config_path = project / "k2m.yaml"
    config_path.write_text(config_path.read_text().replace("train.py", "../elsewhere.py"))
    with pytest.raises(KaggleError, match="outside the project folder"):
        build_launch(load_config(config_path), config_path, data_dataset=None, needs_secrets=False)


def test_kernel_script_is_valid_python_with_settings(tmp_path: Path) -> None:
    project = make_project(tmp_path / "p")
    config_path = project / "k2m.yaml"
    launch = build_launch(
        load_config(config_path), config_path, data_dataset=None, needs_secrets=False
    )
    bundle = build_bundle(project)
    script = kernel_script(launch, bundle)
    ast.parse(script)
    assert bundle.sha256 in script
    assert script.rstrip().endswith("sys.exit(main(LAUNCH, BUNDLE))")


def test_metadata() -> None:
    meta = build_metadata("me", "demo", gpu=True, dataset_sources=["me/b", "me/a", "me/a"])
    assert meta["id"] == "me/k2m-demo"
    assert meta["title"] == kernel_slug("demo")
    assert meta["code_file"] == CODE_FILE
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["dataset_sources"] == ["me/a", "me/b"]


def test_write_kernel_folder(tmp_path: Path) -> None:
    meta = build_metadata("me", "demo", gpu=False, dataset_sources=[])
    folder = write_kernel_folder(tmp_path / "k", "print(1)\n", meta)
    assert (folder / CODE_FILE).read_text() == "print(1)\n"
    assert json.loads((folder / "kernel-metadata.json").read_text()) == meta
