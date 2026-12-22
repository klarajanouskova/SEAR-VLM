"""Unit tests for ``resolve_split_seed`` — the train/val holdout seed.

The region finetune's deterministic 5 % val hold-out is seeded (see
``finetune.tasks.common.holdout_indices``). By default that seed is the run
seed (``cfg.seed``), so two runs that differ only by seed get *different*
train/val partitions. ``resolve_split_seed`` lets a run PIN the split
independently via ``val.split_seed`` so a seed-only variance sweep keeps the
data subset fixed across all seeds. These tests lock in that contract.
"""
from __future__ import annotations

import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.tasks.common import holdout_indices, resolve_split_seed


class TestResolveSplitSeed:
    def test_falls_back_to_run_seed_when_absent(self):
        cfg = OmegaConf.create({"seed": 7})
        assert resolve_split_seed(cfg) == 7

    def test_falls_back_to_run_seed_when_val_has_no_split_seed(self):
        cfg = OmegaConf.create({"seed": 7, "val": {"fraction": 0.05}})
        assert resolve_split_seed(cfg) == 7

    def test_falls_back_to_run_seed_when_split_seed_null(self):
        cfg = OmegaConf.create({"seed": 7, "val": {"split_seed": None}})
        assert resolve_split_seed(cfg) == 7

    def test_split_seed_overrides_run_seed(self):
        cfg = OmegaConf.create({"seed": 2026, "val": {"split_seed": 0}})
        assert resolve_split_seed(cfg) == 0

    def test_split_seed_zero_is_honored_not_treated_as_falsey(self):
        # 0 is a valid pin; must NOT fall through to cfg.seed.
        cfg = OmegaConf.create({"seed": 1234, "val": {"split_seed": 0}})
        assert resolve_split_seed(cfg) == 0

    def test_missing_run_seed_defaults_to_zero(self):
        cfg = OmegaConf.create({"val": {"split_seed": None}})
        assert resolve_split_seed(cfg) == 0


class TestFreezeContract:
    """The whole point: pinning split_seed freezes the partition across seeds."""

    def test_pinned_split_seed_gives_identical_partition_across_run_seeds(self):
        n, frac = 76_619, 0.05
        cfgs = [
            OmegaConf.create({"seed": s, "val": {"fraction": frac, "split_seed": 0}})
            for s in (42, 1234, 2026)
        ]
        splits = [
            holdout_indices(n, fraction=frac, seed=resolve_split_seed(c)) for c in cfgs
        ]
        # All three runs carve the SAME val and train index sets.
        assert splits[0] == splits[1] == splits[2]

    def test_without_pin_run_seeds_diverge(self):
        # Sanity: this is the failure mode the pin prevents.
        n, frac = 76_619, 0.05
        cfgs = [OmegaConf.create({"seed": s, "val": {"fraction": frac}}) for s in (42, 1234)]
        splits = [
            holdout_indices(n, fraction=frac, seed=resolve_split_seed(c)) for c in cfgs
        ]
        assert splits[0] != splits[1]
