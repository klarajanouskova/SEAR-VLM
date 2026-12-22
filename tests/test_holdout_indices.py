"""Unit tests for the crop-val holdout split (_holdout_indices).

Covers the generalized signature that accepts EITHER an absolute ``num_images``
OR a ``fraction`` (exactly one required; anything else fails fast).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.tasks.crop_contrastive import _holdout_indices


def _is_partition(val_idx, train_idx, n):
    assert set(val_idx).isdisjoint(train_idx)
    assert sorted(val_idx + train_idx) == list(range(n))


class TestFractionPath:
    def test_fraction_basic(self):
        val_idx, train_idx = _holdout_indices(100, fraction=0.3, seed=0)
        assert len(val_idx) == 30
        assert len(train_idx) == 70
        _is_partition(val_idx, train_idx, 100)

    def test_fraction_floored_at_one(self):
        # int(0.001 * 100) == 0 -> floored up to 1
        val_idx, _ = _holdout_indices(100, fraction=0.001, seed=0)
        assert len(val_idx) == 1

    def test_fraction_deterministic(self):
        a = _holdout_indices(50, fraction=0.2, seed=7)
        b = _holdout_indices(50, fraction=0.2, seed=7)
        assert a == b


class TestNumImagesPath:
    def test_num_images_exact(self):
        val_idx, train_idx = _holdout_indices(100, num_images=10, seed=0)
        assert len(val_idx) == 10
        assert len(train_idx) == 90
        _is_partition(val_idx, train_idx, 100)

    def test_num_images_clamped_to_n(self):
        # Asking for more than available holds out everything, train empty.
        val_idx, train_idx = _holdout_indices(8, num_images=10000, seed=0)
        assert len(val_idx) == 8
        assert train_idx == []

    def test_num_images_deterministic(self):
        a = _holdout_indices(50, num_images=12, seed=3)
        b = _holdout_indices(50, num_images=12, seed=3)
        assert a == b


class TestFailFast:
    def test_both_given_raises(self):
        with pytest.raises(ValueError, match="exactly one"):
            _holdout_indices(100, num_images=10, fraction=0.3, seed=0)

    def test_neither_given_raises(self):
        with pytest.raises(ValueError, match="exactly one"):
            _holdout_indices(100, seed=0)


class TestEmpty:
    def test_zero_n_returns_empty(self):
        assert _holdout_indices(0, num_images=10, seed=0) == ([], [])
        assert _holdout_indices(0, fraction=0.3, seed=0) == ([], [])
