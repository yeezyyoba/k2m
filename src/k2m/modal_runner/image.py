"""The container image a run uses on Modal.

Modal builds an image in layers and reuses every layer that did not change. The
layers go from slow and stable to quick and changeable:

1. Python and PyTorch. Kaggle machines come with PyTorch; Modal's do not.
2. What k2m and the storage backend need.
3. The project's requirements file, if it has one.
4. k2m's own source, added when a container starts rather than built in.

The project's code is **not** in the image: it travels with each call (ADR-0007),
so editing ``train.py`` never triggers a build.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: Python version in the container. Checkpoints do not depend on it.
PYTHON_VERSION = "3.12"
#: PyTorch's index of CPU-only builds, about a tenth of the size.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def build_image(sdk: Any, *, gpu: bool, packages: list[str], requirements: Path | None) -> Any:
    """Describe the image; Modal builds it when the app is deployed.

    Args:
        sdk: The ``modal`` package.
        gpu: Install PyTorch with CUDA, not the CPU-only build.
        packages: What k2m and the storage backend need.
        requirements: The project's requirements file, if any.

    Returns:
        A ``modal.Image``.
    """
    image = sdk.Image.debian_slim(python_version=PYTHON_VERSION)
    if gpu:
        image = image.pip_install("torch", "numpy")
    else:
        image = image.pip_install("numpy").pip_install("torch", index_url=TORCH_CPU_INDEX)
    image = image.pip_install(*packages)
    if requirements is not None:
        image = image.pip_install_from_requirements(str(requirements))
    return image.add_local_python_source("k2m")
