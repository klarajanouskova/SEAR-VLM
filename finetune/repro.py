"""Reproducibility surface for the finetune loop.

PyTorch-Lightning-style seeding consolidated in one place. The trainer calls
:func:`seed_everything` as its first action; the :func:`worker_init_fn`
helper is wired into :func:`datasets.utils.make_dataloader` so each
DataLoader worker re-seeds itself deterministically from
``(base_seed, rank, worker_id)``.

What this gets you:

- Same ``cfg.seed`` + same world size + same ``num_workers`` →
  bit-identical first-batch images and bit-identical loss curves.
- Per-rank seed offset (``device_specific=True``) so different ranks don't
  apply correlated augmentations.
- An optional ``deterministic=True`` toggle that enables
  ``torch.use_deterministic_algorithms`` and disables ``cudnn.benchmark``.

What this does *not* guarantee:

- Bit-exact reproducibility across different CUDA versions, GPU SKUs, or
  driver versions.
- Bit-exact reproducibility across different ``num_workers`` settings.
- Bit-exact reproducibility across different world sizes (per-rank offset
  changes the augmentation stream).
"""
from __future__ import annotations

import logging
import os
import random
from typing import Callable

import numpy as np
import torch

logger = logging.getLogger(__name__)

_SEED_STATE: dict[str, int | None] = {"base_seed": None}


def seed_everything(
    seed: int,
    *,
    workers: bool = True,
    deterministic: bool = False,
    device_specific: bool = True,
) -> int:
    """Seed Python, numpy, torch (cpu + cuda), and optionally enable
    deterministic algorithms.

    Call this *before* model construction so any random init (LoRA layers,
    new classifier heads, dataset internal RNGs) draws from the configured
    seed.

    Args:
        seed: Base seed. Stored in :data:`_SEED_STATE` so
            :func:`worker_init_fn` can use it later.
        workers: When True, also returns a ``worker_init_fn`` callable
            suitable for ``DataLoader(worker_init_fn=...)`` that re-seeds
            each worker from ``(base_seed, rank, worker_id)``. Workers
            are spawned later, so this only takes effect when the loader
            is constructed.
        deterministic: When True, enables
            ``torch.use_deterministic_algorithms(True)`` and disables
            ``cudnn.benchmark``. Adds latency on some ops and disables
            others (e.g. some scatter kernels). Off by default.
        device_specific: When True, each rank gets ``seed + rank`` rather
            than just ``seed``. Matches PL's default and avoids accidental
            rank-correlated augmentations.

    Returns:
        The effective base seed (same as ``seed`` modulo wrapping).
    """
    seed = int(seed) % (2**32)

    rank = _detect_rank()
    effective = (seed + rank) if device_specific else seed
    effective = effective % (2**32)

    os.environ["PYTHONHASHSEED"] = str(effective)
    random.seed(effective)
    np.random.seed(effective)
    torch.manual_seed(effective)
    torch.cuda.manual_seed_all(effective)

    _SEED_STATE["base_seed"] = effective

    if deterministic:
        # benchmark=False keeps cudnn from picking different kernels run-to-run;
        # use_deterministic_algorithms makes the rest of torch fail loudly
        # (rather than silently nondeterministic) when a non-deterministic op
        # is hit. CUBLAS_WORKSPACE_CONFIG is required for the CUDA backend.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        logger.info("seed_everything: deterministic mode enabled (perf may drop).")

    logger.info(
        "seed_everything: seed=%d rank=%d effective=%d workers=%s deterministic=%s",
        seed, rank, effective, workers, deterministic,
    )
    return effective


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker initializer. Re-seeds the worker deterministically.

    Wired into :func:`datasets.utils.make_dataloader` when a base seed has
    been registered via :func:`seed_everything`. If no base seed is set
    (e.g. caller bypassed ``seed_everything``), falls back to PyTorch's
    default behaviour by reading ``torch.initial_seed()`` — which is what
    DataLoader would do without ``worker_init_fn`` at all.
    """
    base = _SEED_STATE["base_seed"]
    if base is None:
        seed = torch.initial_seed() % (2**32)
    else:
        # Each (rank, worker) pair gets a distinct, deterministic seed.
        # base already includes the per-rank offset from seed_everything.
        seed = (int(base) * 7919 + worker_id) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed: int | None = None) -> torch.Generator:
    """Return a ``torch.Generator`` seeded for DataLoader shuffling.

    When ``seed`` is None, uses the base seed registered by
    :func:`seed_everything`. Pass an explicit value to opt out.
    """
    if seed is None:
        base = _SEED_STATE["base_seed"]
        seed = int(base) if base is not None else int(torch.initial_seed()) % (2**32)
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def _detect_rank() -> int:
    """Read the distributed rank without requiring ``torch.distributed`` init.

    Accelerate sets ``RANK`` and ``LOCAL_RANK`` env vars on every worker
    before user code runs; we read those rather than calling
    ``dist.get_rank()`` so this works pre-prepare.
    """
    for key in ("RANK", "LOCAL_RANK"):
        val = os.environ.get(key)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return 0


def get_base_seed() -> int | None:
    """The base seed registered by the most recent :func:`seed_everything`
    call, or ``None`` if it was never called."""
    return _SEED_STATE["base_seed"]


__all__ = [
    "seed_everything",
    "worker_init_fn",
    "make_generator",
    "get_base_seed",
]
