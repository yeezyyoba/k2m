"""A data sampler that can resume part-way through an epoch.

Resuming at the right *step* is not enough: the data loader must also continue
at the right *sample*, or a resumed run repeats some samples and never sees
others in that epoch. :class:`ResumableSampler` makes the shuffle order a pure
function of ``(seed, epoch)``, so after a restart it can rebuild exactly the
same order and skip the samples already used.

**Why the training script reports the position, not the sampler.** A
``DataLoader`` with workers pulls indices from the sampler ahead of time
(prefetching), so the number of indices the sampler has handed out is larger
than the number of samples actually trained on. Only the training loop knows
how many samples it really consumed, so it passes that number to
:meth:`k2m.ckpt.manager.Checkpointer.save` as ``samples_in_epoch``.

**Give the DataLoader its own generator.** Starting to iterate a
``DataLoader`` draws a number from PyTorch's global random generator unless the
loader has a ``generator`` of its own. A resumed run starts iterating mid-epoch,
so it would draw one extra number and change every random number used after
it. Always create the loader with ``generator=torch.Generator()``; see
:func:`k2m.ckpt.manager.check_loader`.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    """Sampler with a reproducible per-epoch order that can start mid-epoch.

    Args:
        data_len: Number of samples in the dataset.
        shuffle: Shuffle each epoch (``True``) or keep dataset order.
        seed: Base seed. Epoch ``e`` uses ``seed + e``, so every epoch has a
            different but reproducible order.

    Example:
        >>> sampler = ResumableSampler(len(dataset), seed=42)  # doctest: +SKIP
        >>> loader = DataLoader(  # doctest: +SKIP
        ...     dataset, batch_size=32, sampler=sampler, generator=torch.Generator()
        ... )
        >>> for epoch in range(start_epoch, epochs):  # doctest: +SKIP
        ...     sampler.set_epoch(epoch)
        ...     for batch in loader:
        ...         ...
    """

    def __init__(self, data_len: int, *, shuffle: bool = True, seed: int = 0) -> None:
        """Create the sampler at epoch 0, sample 0."""
        if data_len < 0:
            raise ValueError(f"data_len must not be negative, got {data_len}")
        self.data_len = data_len
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose order to produce next.

        Calling it with the epoch already set (as a training loop does right
        after resuming) keeps the mid-epoch start position; moving to another
        epoch starts that epoch from its first sample.

        Args:
            epoch: 0-based epoch number.
        """
        if epoch != self.epoch:
            self.start = 0
        self.epoch = epoch

    def resume(self, epoch: int, samples_in_epoch: int) -> None:
        """Continue epoch ``epoch`` after its first ``samples_in_epoch`` samples.

        Args:
            epoch: The epoch that was in progress.
            samples_in_epoch: Samples of that epoch already trained on.

        Raises:
            ValueError: If ``samples_in_epoch`` is negative or larger than the
                dataset.
        """
        if not 0 <= samples_in_epoch <= self.data_len:
            raise ValueError(
                f"samples_in_epoch must be between 0 and {self.data_len}, got {samples_in_epoch}"
            )
        self.epoch = epoch
        self.start = samples_in_epoch

    def order(self) -> list[int]:
        """Return the full index order of the current epoch.

        Returns:
            A permutation of ``range(data_len)`` (or the range itself without
            shuffling), identical for the same ``seed`` and ``epoch``.
        """
        if not self.shuffle:
            return list(range(self.data_len))
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        perm: list[int] = torch.randperm(self.data_len, generator=generator).tolist()
        return perm

    def __iter__(self) -> Iterator[int]:
        """Yield the remaining indices of the current epoch.

        After one full pass, the start position resets so the next pass over
        the same epoch (or the next epoch) begins at its first sample.
        """
        start, self.start = self.start, 0
        yield from self.order()[start:]

    def __len__(self) -> int:
        """Number of indices the next iteration will yield."""
        return self.data_len - self.start
