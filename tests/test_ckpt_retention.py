"""Tests for k2m.ckpt.retention.plan_deletions."""

from __future__ import annotations

import pytest

from k2m.ckpt.retention import plan_deletions


def test_keeps_the_newest_complete_checkpoints() -> None:
    assert plan_deletions([100, 200, 300, 400], [], keep_last=2) == [100, 200]


def test_nothing_to_delete_when_under_the_limit() -> None:
    assert plan_deletions([100, 200], [], keep_last=3) == []


def test_incomplete_leftovers_are_deleted() -> None:
    assert plan_deletions([100, 200], [150, 250], keep_last=5) == [150, 250]


def test_checkpoint_being_written_is_never_deleted() -> None:
    assert plan_deletions([100], [200], keep_last=1, in_progress=200) == []


def test_keep_last_must_be_positive() -> None:
    with pytest.raises(ValueError, match="keep_last"):
        plan_deletions([100], [], keep_last=0)


def test_input_order_and_duplicates_do_not_matter() -> None:
    assert plan_deletions([300, 100, 200, 100], [], keep_last=1) == [100, 200]
