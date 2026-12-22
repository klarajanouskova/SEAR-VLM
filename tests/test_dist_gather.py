"""Cross-rank gather helpers (finetune.dist_utils) + replicated-eval plumbing.

Single-process behaviour is asserted directly (the helpers must be exact
no-ops). The DDP semantics — size-aware variable-length gather, gradient
flow through ``torch.distributed.nn.all_gather``, presence AND-ing, key
concatenation — run in two spawned gloo processes (CPU-only, hermetic).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.dist_utils import (
    gather_features,
    gather_group_presence,
    gather_keys,
    world_size,
)


# ===========================================================================
# Single-process: every helper is an exact no-op
# ===========================================================================

def test_world_size_one_without_init():
    assert world_size() == 1


def test_gather_features_identity_single_process():
    t = torch.randn(5, 3, requires_grad=True)
    assert gather_features(t) is t


def test_gather_keys_copies_single_process():
    keys = ["a", "b"]
    out = gather_keys(keys)
    assert out == keys and out is not keys


def test_presence_passthrough_single_process():
    assert gather_group_presence(True, False, "cpu") == (True, False)


# ===========================================================================
# Two-process gloo: gather semantics + gradient flow
# ===========================================================================

def _dist_worker(rank: int, world: int, init_file: str, results: dict):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        # --- variable-size differentiable gather -------------------------
        # rank 0 contributes 2 rows, rank 1 contributes 3 — sizes differ on
        # purpose (crop/global group sizes vary per rank in the real task).
        n_local = 2 + rank
        local = torch.full((n_local, 4), float(rank), requires_grad=True)
        gathered = gather_features(local)
        assert gathered.shape == (5, 4), gathered.shape
        # Rank order preserved: first 2 rows are rank 0's zeros, next 3 ones.
        assert torch.all(gathered[:2] == 0.0) and torch.all(gathered[2:] == 1.0)
        # Gradient flows back to the local slice. Each rank's loss counts every
        # gathered element once, and dist_nn.all_gather's backward all-reduces
        # (sums) across ranks -> d(sum)/d(local) == world per element. (DDP's
        # grad averaging divides this back out in real training.)
        gathered.sum().backward()
        assert local.grad is not None
        assert torch.allclose(local.grad, torch.full_like(local, float(world)))

        # --- presence AND -------------------------------------------------
        # crop present everywhere; global missing on rank 1 -> AND is False.
        has_crop, has_global = gather_group_presence(True, rank == 0, "cpu")
        assert has_crop is True and has_global is False

        # --- key concatenation in rank order -------------------------------
        keys = gather_keys([f"r{rank}a", f"r{rank}b"])
        assert keys == ["r0a", "r0b", "r1a", "r1b"]

        results[rank] = "ok"
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
def test_gather_two_process_gloo(tmp_path):
    world = 2
    init_file = str(tmp_path / "dist_init")
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(_dist_worker, args=(world, init_file, results), nprocs=world, join=True)
        assert dict(results) == {0: "ok", 1: "ok"}


# ===========================================================================
# Replicated-eval plumbing (single process, hermetic)
# ===========================================================================

def test_inbatch_retrieval_replicated_matches_gathered_on_one_process():
    """At world_size 1 the replicated path must be numerically identical to
    the default path — gather/reduce are identity there, so this pins the
    flag's plumbing (skipped collectives change nothing else)."""
    from accelerate import Accelerator

    from finetune.evaluator import inbatch_retrieval

    torch.manual_seed(0)
    batches = [
        {"img": torch.randn(4, 8), "txt": torch.randn(4, 8)},
        {"img": torch.randn(3, 8), "txt": torch.randn(3, 8)},  # variable size
    ]

    class _Scaler(torch.nn.Module):
        def forward(self, img, txt):
            return img @ txt.T

    loss_fn = lambda logits: logits.mean()  # noqa: E731
    accelerator = Accelerator(cpu=True)
    kwargs = dict(
        encode_image=lambda b: b["img"],
        encode_text=lambda b: b["txt"],
        scaler=_Scaler(),
        loss_fn=loss_fn,
        accelerator=accelerator,
    )
    base = inbatch_retrieval(dataloader=iter(batches), **kwargs)
    repl = inbatch_retrieval(dataloader=iter(batches), replicated=True, **kwargs)
    assert base == repl
    assert repl["val/n"] == 7.0


def test_replicated_loader_moves_nested_tensors_and_keeps_len():
    from finetune.trainer import _ReplicatedLoader

    batches = [
        {
            "crop": {"pixel_values": torch.zeros(2, 3), "text_labels": ["a", "b"]},
            "global": None,
            "diag": {"images": 1},
        }
    ]
    loader = _ReplicatedLoader(batches, torch.device("cpu"))
    assert len(loader) == 1
    out = next(iter(loader))
    assert out["crop"]["pixel_values"].device.type == "cpu"
    assert out["crop"]["text_labels"] == ["a", "b"]
    assert out["diag"] == {"images": 1}


# ===========================================================================
# Two-process gloo: the real task forward (presence sync + gathered pool)
# ===========================================================================

class _StubAdapter(torch.nn.Module):
    """Deterministic image/text encoders; text frozen (the default path)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.eye_(self.proj.weight)

    def forward(self, pixel_values):
        return self.proj(pixel_values)

    @property
    def text_tower_trainable(self) -> bool:
        return False

    def frozen_text_features(self, texts):
        return torch.stack([torch.full((4,), float(len(t))) for t in texts])


class _DotScaler(torch.nn.Module):
    def forward(self, img, txt):
        return img @ txt.T


def _crop_group(n: int, fill: float):
    return {
        "pixel_values": torch.full((n, 4), fill),
        "text_labels": ["x" * (i + 1) for i in range(n)],
    }


def _make_task():
    from finetune.losses.in_batch_siglip import InBatchSigLIPLoss
    from finetune.tasks.crop_contrastive import CropContrastiveTask

    task = CropContrastiveTask(_StubAdapter(), _DotScaler(), InBatchSigLIPLoss())
    task._include_global = True
    task._global_loss_weight = 0.5
    return task


def _task_forward_worker(rank: int, world: int, init_file: str, results: dict):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        torch.manual_seed(0)
        task = _make_task()
        # rank 0 carries crop+global, rank 1 crop only -> the presence AND
        # must drop the global group on BOTH ranks (else rank 1 would skip the
        # gather collective rank 0 enters, deadlocking real NCCL runs).
        batch = {"crop": _crop_group(2 + rank, float(rank))}
        if rank == 0:
            batch["global"] = _crop_group(1, 9.0)
        loss = task(batch)
        loss.backward()
        grad = task.adapter.proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        results[rank] = float(loss.detach())
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
def test_task_forward_two_process_gathered_pool(tmp_path):
    """task.forward under 2 ranks == single-process forward over the
    concatenated crop pool (global dropped by the presence AND), and the
    loss is identical on every rank."""
    world = 2
    init_file = str(tmp_path / "dist_init_task")
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            _task_forward_worker, args=(world, init_file, results), nprocs=world, join=True
        )
        losses = dict(results)
    assert losses[0] == pytest.approx(losses[1])

    # Single-process reference: the gathered pool is rank 0's 2 crops followed
    # by rank 1's 3 crops; no global group.
    task = _make_task()
    ref = task({
        "crop": {
            "pixel_values": torch.cat(
                [torch.full((2, 4), 0.0), torch.full((3, 4), 1.0)]
            ),
            "text_labels": ["x", "xx", "x", "xx", "xxx"],
        }
    })
    assert losses[0] == pytest.approx(float(ref.detach()), rel=1e-5)
