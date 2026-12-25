"""Names on Kaggle and the ``kernel-metadata.json`` file pushed with each kernel.

Kaggle derives a kernel's URL slug from its title (spike 1), so k2m makes the
title identical to the slug, ``k2m-<run_name>``. Run names are already limited
to lowercase letters, digits and hyphens, which Kaggle keeps unchanged.
"""

from __future__ import annotations

from typing import Any

#: File name of the kernel script inside the pushed folder.
CODE_FILE = "k2m_kernel.py"
#: Slug of the private dataset that carries the storage token (ADR-0003).
SECRETS_SLUG = "k2m-secrets"


def kernel_slug(run_name: str) -> str:
    """The kernel's slug (and title) for a run.

    Example:
        >>> kernel_slug("mnist-demo")
        'k2m-mnist-demo'
    """
    return f"k2m-{run_name}"


def data_dataset_slug(run_name: str) -> str:
    """The slug of the private dataset k2m uploads ``data.local_path`` to.

    Example:
        >>> data_dataset_slug("mnist-demo")
        'k2m-mnist-demo-data'
    """
    return f"k2m-{run_name}-data"


def build_metadata(
    username: str,
    run_name: str,
    *,
    gpu: bool,
    dataset_sources: list[str],
) -> dict[str, Any]:
    """The contents of ``kernel-metadata.json`` for a run.

    Args:
        username: Kaggle account that owns the kernel.
        run_name: The run, from ``k2m.yaml``.
        gpu: Ask for a GPU (2 x T4, spike 1).
        dataset_sources: Datasets to attach, as ``owner/slug``.

    Returns:
        The metadata. The kernel is always private and has internet access,
        which it needs to reach checkpoint storage and install packages.
    """
    slug = kernel_slug(run_name)
    return {
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": CODE_FILE,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": sorted(set(dataset_sources)),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
