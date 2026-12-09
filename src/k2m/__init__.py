"""k2m: train on Kaggle, fail over to Modal.

k2m runs a PyTorch training script on Kaggle's free GPU. When the Kaggle
session times out, errors, or runs out of weekly quota, k2m starts the same
script on Modal, which resumes from the last checkpoint saved to shared
storage.

The package is split into these subpackages (added phase by phase):

* ``k2m.ckpt``: saving and restoring the full training state.
* ``k2m.storage``: where checkpoints live (Modal Volume, Hugging Face Hub, local).
* ``k2m.runtime``: platform detection, time budget and signal handling.
* ``k2m.kaggle``: running a script on Kaggle through the Kaggle API.
* ``k2m.modal_runner``: running the same script on Modal.
* ``k2m.controller``: the state machine that decides when to hand off.
* ``k2m.cli``: the ``k2m`` command-line interface.

Attributes:
    __version__: The installed version of k2m, read from package metadata.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("k2m")
except PackageNotFoundError:  # pragma: no cover - only when run from an uninstalled source tree
    # Importing straight from a source checkout (without `pip install -e .`)
    # has no package metadata. Fall back to a clearly fake version instead of
    # crashing on import.
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
