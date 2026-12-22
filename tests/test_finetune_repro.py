"""Unit tests for the reproducibility surface.

Verifies the seeding scheme:

- Same ``cfg.seed`` → same first-batch random draws on each rank.
- ``worker_init_fn`` reseeds Python random / numpy / torch
  deterministically from ``(base_seed, worker_id)`` so two DataLoader
  runs with the same base seed and ``num_workers=0`` see identical
  per-batch image tensors when the transform uses any of the three RNGs.
- ``device_specific=True`` produces different effective seeds across
  RANK env-var settings (the rank-correlation guard).
- ``make_generator`` returns a deterministic generator usable as
  ``DataLoader(generator=...)``.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestSeedEverything:
    def test_same_seed_same_random_draws(self):
        from finetune.repro import seed_everything

        seed_everything(42, workers=False, device_specific=False)
        a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        seed_everything(42, workers=False, device_specific=False)
        b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        assert a == b

    def test_different_seed_different_draws(self):
        from finetune.repro import seed_everything

        seed_everything(7, workers=False, device_specific=False)
        a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        seed_everything(8, workers=False, device_specific=False)
        b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        assert a != b

    def test_device_specific_offsets_per_rank(self, monkeypatch):
        """rank=0 and rank=1 should produce different effective seeds when
        device_specific=True. The two effective seeds become the base for
        every subsequent draw."""
        from finetune import repro

        monkeypatch.setenv("RANK", "0")
        s0 = repro.seed_everything(42, workers=False, device_specific=True)
        monkeypatch.setenv("RANK", "1")
        s1 = repro.seed_everything(42, workers=False, device_specific=True)
        assert s0 != s1
        assert s1 == (s0 + 1) % (2**32) or s1 == (42 + 1) % (2**32)

    def test_device_specific_false_same_across_ranks(self, monkeypatch):
        from finetune import repro

        monkeypatch.setenv("RANK", "0")
        s0 = repro.seed_everything(42, workers=False, device_specific=False)
        monkeypatch.setenv("RANK", "3")
        s3 = repro.seed_everything(42, workers=False, device_specific=False)
        assert s0 == s3 == 42

    def test_get_base_seed_records_effective_seed(self, monkeypatch):
        from finetune import repro

        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        repro.seed_everything(123, workers=False, device_specific=True)
        assert repro.get_base_seed() == 123


class TestWorkerInitFn:
    def test_same_base_seed_same_worker_draws(self, monkeypatch):
        """Two calls to worker_init_fn(0) with the same base_seed must seed
        identically, so per-worker randomized augmentations are
        reproducible.
        """
        from finetune import repro

        monkeypatch.delenv("RANK", raising=False)
        repro.seed_everything(99, workers=True, device_specific=False)
        repro.worker_init_fn(0)
        a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        repro.seed_everything(99, workers=True, device_specific=False)
        repro.worker_init_fn(0)
        b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        assert a == b

    def test_different_worker_ids_different_draws(self, monkeypatch):
        from finetune import repro

        monkeypatch.delenv("RANK", raising=False)
        repro.seed_everything(99, workers=True, device_specific=False)
        repro.worker_init_fn(0)
        a = float(torch.rand(1))
        repro.seed_everything(99, workers=True, device_specific=False)
        repro.worker_init_fn(1)
        b = float(torch.rand(1))
        assert a != b

    def test_no_base_seed_falls_back_to_torch_initial_seed(self, monkeypatch):
        """When seed_everything was never called, worker_init_fn must still
        leave the RNG in a usable state (doesn't crash) by deferring to
        torch.initial_seed().
        """
        from finetune import repro
        # Clear the module-level state by re-importing it.
        repro._SEED_STATE["base_seed"] = None
        # No exception should fire.
        repro.worker_init_fn(0)
        # Subsequent torch.rand calls should work.
        _ = torch.rand(1)


class TestMakeGenerator:
    def test_generator_deterministic_with_explicit_seed(self):
        from finetune.repro import make_generator

        g1 = make_generator(seed=42)
        g2 = make_generator(seed=42)
        a = torch.randn(5, generator=g1)
        b = torch.randn(5, generator=g2)
        assert torch.equal(a, b)

    def test_generator_uses_base_seed_when_none(self, monkeypatch):
        from finetune import repro

        monkeypatch.delenv("RANK", raising=False)
        repro.seed_everything(7, workers=False, device_specific=False)
        g1 = repro.make_generator()
        repro.seed_everything(7, workers=False, device_specific=False)
        g2 = repro.make_generator()
        assert torch.equal(torch.randn(5, generator=g1), torch.randn(5, generator=g2))


class TestDeterministicToggle:
    def test_deterministic_off_by_default(self, monkeypatch):
        from finetune import repro

        monkeypatch.delenv("RANK", raising=False)
        # Capture initial state.
        before = (
            torch.backends.cudnn.deterministic if torch.backends.cudnn.is_available() else None,
            torch.backends.cudnn.benchmark if torch.backends.cudnn.is_available() else None,
        )
        repro.seed_everything(0, deterministic=False)
        if torch.backends.cudnn.is_available():
            # Off-mode shouldn't change cudnn flags.
            assert torch.backends.cudnn.deterministic == before[0]
            assert torch.backends.cudnn.benchmark == before[1]

    def test_deterministic_on_sets_cudnn_flags(self):
        from finetune import repro

        if not torch.backends.cudnn.is_available():
            pytest.skip("cuDNN unavailable")
        try:
            repro.seed_everything(0, deterministic=True)
            assert torch.backends.cudnn.deterministic is True
            assert torch.backends.cudnn.benchmark is False
        finally:
            # Reset so we don't poison subsequent tests in the session.
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)
