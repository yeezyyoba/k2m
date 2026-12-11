"""Decide which checkpoint folders to delete.

Kept apart from the manager so the rules can be tested without touching disk:

* keep the ``keep_last`` most recent **complete** checkpoints;
* delete older complete checkpoints;
* delete **incomplete** folders (no valid manifest), which are leftovers from a
  save that was interrupted, except the one currently being written.
"""

from __future__ import annotations

from collections.abc import Iterable


def plan_deletions(
    complete: Iterable[int],
    incomplete: Iterable[int],
    *,
    keep_last: int,
    in_progress: int | None = None,
) -> list[int]:
    """Return the steps whose checkpoint folders should be deleted.

    Args:
        complete: Steps of checkpoints with a valid manifest.
        incomplete: Steps of folders without a valid manifest.
        keep_last: How many of the newest complete checkpoints to keep.
            Must be at least 1, so the newest complete checkpoint is never
            deleted.
        in_progress: Step of a checkpoint being written right now, if any; it
            is never deleted.

    Returns:
        Steps to delete, oldest first.

    Raises:
        ValueError: If ``keep_last`` is less than 1.

    Example:
        >>> plan_deletions([100, 200, 300, 400], [250], keep_last=2)
        [100, 200, 250]
    """
    if keep_last < 1:
        raise ValueError(f"keep_last must be at least 1, got {keep_last}")
    newest_first = sorted(set(complete), reverse=True)
    doomed = set(newest_first[keep_last:])
    doomed.update(incomplete)
    if in_progress is not None:
        doomed.discard(in_progress)
    return sorted(doomed)
