"""Tests for k2m.ckpt.sampler.ResumableSampler."""

from __future__ import annotations

import pytest

from k2m.ckpt.sampler import ResumableSampler


def test_order_is_a_permutation_and_reproducible() -> None:
    a = ResumableSampler(10, seed=3)
    b = ResumableSampler(10, seed=3)
    assert sorted(a.order()) == list(range(10))
    assert list(a) == list(b)


def test_each_epoch_has_a_different_order() -> None:
    sampler = ResumableSampler(50, seed=0)
    first = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != first


def test_no_shuffle_keeps_dataset_order() -> None:
    assert list(ResumableSampler(5, shuffle=False)) == [0, 1, 2, 3, 4]


def test_resume_continues_exactly_where_the_epoch_stopped() -> None:
    full = ResumableSampler(20, seed=7)
    full.set_epoch(2)
    expected = list(full)

    resumed = ResumableSampler(20, seed=7)
    resumed.resume(epoch=2, samples_in_epoch=8)
    assert len(resumed) == 12
    assert list(resumed) == expected[8:]


def test_start_position_is_used_once_then_resets() -> None:
    sampler = ResumableSampler(6, shuffle=False)
    sampler.resume(epoch=0, samples_in_epoch=4)
    assert list(sampler) == [4, 5]
    assert list(sampler) == [0, 1, 2, 3, 4, 5]


def test_set_epoch_keeps_resume_position_for_the_same_epoch() -> None:
    sampler = ResumableSampler(6, shuffle=False)
    sampler.resume(epoch=3, samples_in_epoch=2)
    sampler.set_epoch(3)  # what a training loop does right after resuming
    assert list(sampler) == [2, 3, 4, 5]


def test_moving_to_another_epoch_starts_it_from_the_beginning() -> None:
    sampler = ResumableSampler(6, shuffle=False)
    sampler.resume(epoch=3, samples_in_epoch=2)
    sampler.set_epoch(4)
    assert len(sampler) == 6


@pytest.mark.parametrize("position", [-1, 11])
def test_resume_position_must_be_inside_the_dataset(position: int) -> None:
    with pytest.raises(ValueError, match="samples_in_epoch"):
        ResumableSampler(10).resume(epoch=0, samples_in_epoch=position)


def test_negative_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="data_len"):
        ResumableSampler(-1)
