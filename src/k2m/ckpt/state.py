"""Capture and restore the full training state as plain, safely loadable data.

Saving only ``model.state_dict()`` is not enough to resume training: a fresh
optimizer loses Adam's moment estimates, a fresh scheduler restarts the
learning-rate schedule, a fresh gradient scaler restarts its loss scale, and
fresh random-number generators change dropout masks and data order. This
module captures all of them.

Everything returned by :func:`capture_state` is built only from tensors, numbers,
strings, lists, tuples and dicts, so the checkpoint can be loaded with
``torch.load(weights_only=True)``. That matters because checkpoints are read
back from shared storage, and full unpickling would let a tampered file run
code (see ADR-0004).
"""

from __future__ import annotations

import random
import warnings
from typing import Any, Protocol

import torch

#: Version of the state layout. Bump it when the layout changes, and teach
#: :func:`restore_state` to read older versions.
STATE_SCHEMA = 1


class Stateful(Protocol):
    """Anything with PyTorch-style ``state_dict`` / ``load_state_dict`` methods.

    Optimizers, LR schedulers and ``torch.amp.GradScaler`` all qualify.
    """

    def state_dict(self) -> dict[str, Any]:
        """Return the object's state."""
        ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> Any:
        """Restore the object's state."""
        ...


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying model inside DataParallel/DDP or ``torch.compile`` wrappers.

    Wrappers add prefixes (``module.``, ``_orig_mod.``) to parameter names.
    Saving the unwrapped model keeps checkpoints loadable whether or not the
    resuming run uses the same wrapper, for example 2 GPUs on Kaggle and 1 on
    Modal.

    Args:
        model: A model, possibly wrapped.

    Returns:
        The innermost model.
    """
    inner: Any = model
    while True:
        if isinstance(inner, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            inner = inner.module
        elif hasattr(inner, "_orig_mod"):  # set by torch.compile
            inner = inner._orig_mod
        else:
            return inner  # type: ignore[no-any-return]


def capture_rng() -> dict[str, Any]:
    """Capture the state of every random-number generator training depends on.

    Returns:
        A dict with ``python``, ``torch``, optionally ``numpy`` (when NumPy is
        installed) and ``cuda`` (one state per visible GPU, empty without GPUs).
        NumPy's state array is stored as a tensor so the result stays safe to
        load with ``weights_only=True``.
    """
    rng: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    try:
        import numpy as np
    except ImportError:  # NumPy is optional; skip its state when absent
        return rng
    kind, keys, pos, has_gauss, cached = np.random.get_state(legacy=True)
    rng["numpy"] = {
        "kind": kind,
        "keys": torch.from_numpy(keys.astype(np.int64)),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }
    return rng


def restore_rng(rng: dict[str, Any]) -> None:
    """Restore random-number generator states captured by :func:`capture_rng`.

    If the number of visible GPUs differs from when the state was captured (for
    example 2 GPUs on Kaggle, 1 on Modal), the states that fit are restored and
    a warning is issued: the run continues correctly, but GPU-side randomness is
    no longer bit-for-bit identical.

    Args:
        rng: The dict returned by :func:`capture_rng`.
    """
    random.setstate(_as_python_rng_state(rng["python"]))
    torch.set_rng_state(rng["torch"])

    saved_cuda: list[torch.Tensor] = list(rng.get("cuda", []))
    if torch.cuda.is_available() and saved_cuda:
        count = torch.cuda.device_count()
        if count != len(saved_cuda):
            warnings.warn(
                f"checkpoint has CUDA RNG state for {len(saved_cuda)} GPU(s) but "
                f"{count} are visible; restoring the first {min(count, len(saved_cuda))}",
                stacklevel=2,
            )
        for device, state in enumerate(saved_cuda[:count]):
            torch.cuda.set_rng_state(state, device)

    if "numpy" in rng:
        try:
            import numpy as np
        except ImportError:
            warnings.warn("checkpoint has NumPy RNG state but NumPy is not installed", stacklevel=2)
            return
        saved = rng["numpy"]
        np.random.set_state(
            (
                saved["kind"],
                saved["keys"].numpy().astype(np.uint32),
                saved["pos"],
                saved["has_gauss"],
                saved["cached_gaussian"],
            )
        )


def _as_python_rng_state(state: Any) -> tuple[Any, ...]:
    """Convert a saved Python RNG state back to the nested tuples ``random`` expects.

    Serialisation can turn the inner tuple into a list; ``random.setstate``
    accepts only tuples.
    """
    version, internal, gauss = state
    return (version, tuple(internal), gauss)


def capture_state(
    *,
    model: torch.nn.Module,
    optimizer: Stateful | None = None,
    scheduler: Stateful | None = None,
    scaler: Stateful | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect everything needed to resume training into one dict.

    Args:
        model: The model being trained. Wrappers (DDP, ``torch.compile``) are
            removed first; see :func:`unwrap_model`.
        optimizer: The optimizer, if any.
        scheduler: The learning-rate scheduler, if any.
        scaler: The mixed-precision ``GradScaler``, if any.
        extra: Any other small, safely serialisable state the training script
            wants back (tensors, numbers, strings, lists, dicts).

    Returns:
        A dict with keys ``schema``, ``model``, ``optimizer``, ``scheduler``,
        ``scaler``, ``rng`` and ``extra``. Components not given are ``None``.

    Example:
        >>> state = capture_state(model=net, optimizer=opt)  # doctest: +SKIP
        >>> torch.save(state, "checkpoint.pt")  # doctest: +SKIP
    """
    return {
        "schema": STATE_SCHEMA,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(),
        "extra": extra or {},
    }


def restore_state(
    state: dict[str, Any],
    *,
    model: torch.nn.Module,
    optimizer: Stateful | None = None,
    scheduler: Stateful | None = None,
    scaler: Stateful | None = None,
    restore_random: bool = True,
) -> dict[str, Any]:
    """Load a state captured by :func:`capture_state` back into live objects.

    Restore order matters: the model first, then the optimizer (its state is
    moved to the device of the model's parameters), then the scheduler and
    scaler, and the RNG last so nothing above consumes random numbers after it.

    Args:
        state: The dict returned by :func:`capture_state` (usually after
            :func:`k2m.ckpt.io.load_checkpoint`).
        model: The model to load weights into. Wrappers are removed first.
        optimizer: The optimizer to restore, if the run uses one.
        scheduler: The scheduler to restore, if any.
        scaler: The gradient scaler to restore, if any.
        restore_random: Set to ``False`` to keep the current RNG states.

    Returns:
        The ``extra`` dict that was saved.

    Raises:
        ValueError: If the state comes from a newer, unknown schema, or a
            component is passed here that was not saved (for example an
            optimizer when the checkpoint has none).
    """
    schema = state.get("schema")
    if schema != STATE_SCHEMA:
        raise ValueError(
            f"checkpoint state schema {schema!r} is not supported "
            f"(this k2m reads schema {STATE_SCHEMA}); upgrade k2m"
        )

    unwrap_model(model).load_state_dict(state["model"])
    for name, target in (("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
        if target is None:
            continue
        if state.get(name) is None:
            raise ValueError(f"a {name} was passed in but the checkpoint has no {name} state")
        if name == "scaler" and not state[name]:
            # A disabled GradScaler, as on a CPU, has an empty state, and an enabled one
            # refuses to load it. There is nothing to restore, so it starts afresh.
            continue
        target.load_state_dict(state[name])

    if restore_random:
        restore_rng(state["rng"])
    extra: dict[str, Any] = state.get("extra") or {}
    return extra
