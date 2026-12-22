"""Differentiable cross-rank feature gathering for in-batch contrastive losses.

Under DDP each rank sees only its own ``batch_size`` items, so the SigLIP
in-batch loss would use a per-rank negative pool — N GPUs multiply throughput
but not the contrastive batch. These helpers gather features across ranks
(CLIP-style) so every rank builds the full ``(N_total, N_total)`` logit
matrix and the pool genuinely scales with the number of GPUs.

Why this is correct with DDP gradient averaging: every rank computes the
identical full-pool loss, and ``torch.distributed.nn.all_gather``'s backward
all-reduces (sums) the feature gradients — so each rank's local-feature grad
arrives ``world_size``-fold, and DDP's grad averaging divides it back out.
The net parameter gradient equals the single-process gradient of the full
``(N_total, N_total)`` loss.

Crop/global group sizes vary per rank (the shuffled crop stream splits each
batch into crop vs whole-image items by type), so the gather is size-aware:
ranks exchange counts, pad to the max, gather, then slice the padding away
(gradients flow only through the kept rows). A rank may contribute zero rows.

:func:`reduce_num_boxes` covers the other cross-rank quantity the losses need —
the set-prediction ``num_boxes`` normalizer, which must be world-mean rather
than local or a rank's box count changes how hard its boxes push.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def world_size() -> int:
    """Process-group size; 1 when torch.distributed is not initialized."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def gather_group_presence(has_crop: bool, has_global: bool, device) -> tuple[bool, bool]:
    """AND each group's presence across ranks (no-op outside DDP).

    The task computes a group's loss only when **every** rank has that group
    in its batch this step: a rank entering the gather collective while
    another skips it would deadlock NCCL. With shuffle-buffer batches of
    hundreds of items a missing group is vanishingly rare, so the occasional
    all-rank skip is harmless.
    """
    if world_size() == 1:
        return has_crop, has_global
    flags = torch.tensor([int(has_crop), int(has_global)], device=device)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    return bool(flags[0].item()), bool(flags[1].item())


def reduce_num_boxes(num_boxes: int, device) -> float:
    """World-mean box count — the DDP-safe normalizer for set-prediction losses.

    The detection/grounding losses are SUMS over an image's matched pairs, divided
    by a batch-level box count; DDP then averages the resulting gradients across
    ranks. Dividing by the *local* count makes that divisor differ per rank, so a
    rank that happened to draw few boxes contributes a larger per-box gradient
    than a rank that drew many — a box's weight in the update would depend on who
    it was batched with. DETR's fix, mirrored here: every rank divides by the same
    quantity, the mean box count across ranks (all-reduced sum / world_size).

    Clamped to ``>= 1`` so an all-empty step cannot divide by zero. Identity
    (``max(1, num_boxes)``) outside DDP.

    Collective: every rank must call this the same number of times per step, or
    NCCL deadlocks. Both call sites sit on the unconditional path of a
    mode-selected forward (``owl.mode`` is a config, identical on every rank).
    """
    if world_size() == 1:
        return float(max(1, num_boxes))
    t = torch.tensor([float(num_boxes)], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return max(1.0, float(t.item()) / world_size())


def gather_features(t: torch.Tensor) -> torch.Tensor:
    """All-gather ``(N_local, D)`` features into ``(N_total, D)``, differentiably.

    Rank order is preserved (rank 0's rows first), padding rows are sliced
    away, and gradients flow back to the local slice via
    ``torch.distributed.nn.all_gather``. Identity outside DDP.
    """
    ws = world_size()
    if ws == 1:
        return t
    import torch.distributed.nn as dist_nn

    n_local = torch.tensor([t.shape[0]], device=t.device)
    sizes = [torch.zeros_like(n_local) for _ in range(ws)]
    dist.all_gather(sizes, n_local)
    counts = [int(s.item()) for s in sizes]
    n_max = max(counts)
    if t.shape[0] < n_max:
        pad = t.new_zeros((n_max - t.shape[0], *t.shape[1:]))
        t = torch.cat([t, pad], dim=0)
    gathered = dist_nn.all_gather(t)
    return torch.cat([g[:c] for g, c in zip(gathered, counts)], dim=0)


def gather_keys(keys: list) -> list:
    """All-gather a per-rank list of hashable keys, concatenated in rank order.

    Used for the loss's ``soft_match`` mode, whose duplicate-positive targets
    must cover the *gathered* batch. Plain object gather (not differentiable —
    keys carry no gradient). Identity outside DDP.
    """
    ws = world_size()
    if ws == 1:
        return list(keys)
    buckets: list = [None] * ws
    dist.all_gather_object(buckets, list(keys))
    return [k for bucket in buckets for k in bucket]
