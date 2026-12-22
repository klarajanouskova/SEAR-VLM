"""Geometry helpers shared by the dense-benchmark tasks.

Box convention used throughout the OWL eval machinery is ``cxcywh`` normalised
to ``[0, 1]`` (image frame). GT instances arrive as normalised ``xywh`` (see
:mod:`evaluation.dense.samples`); these helpers convert and map boxes / masks to the
patch-token "bags" the attention-pool head consumes.
"""

from __future__ import annotations

import numpy as np
import torch

from regions.patch_mapping import bbox_to_patch_indices_fractional, mask_to_patch_indices
from util.boxes import xywh_norm_to_cxcywh  # noqa: F401 — re-export for task runners
from util.mask_ops import mask_iou  # noqa: F401 — re-export for task runners


def box_cxcywh_to_patch_indices(
    box_cxcywh: tuple[float, float, float, float],
    *,
    image_size: int,
    patch_size: int,
    grid_size: int,
    min_overlap: float = 0.25,
) -> list[int]:
    """Flat patch indices a normalised cxcywh box overlaps (≥ ``min_overlap``).

    Falls back to the single patch under the box centre when no patch clears the
    overlap threshold (tiny boxes), mirroring ``OwlDetectionTask._boxes_to_patch_bags``.
    """
    cx, cy, w, h = box_cxcywh
    x0 = (cx - 0.5 * w) * image_size
    y0 = (cy - 0.5 * h) * image_size
    x1 = (cx + 0.5 * w) * image_size
    y1 = (cy + 0.5 * h) * image_size
    idx, _ = bbox_to_patch_indices_fractional(
        (x0, y0, x1, y1), image_size=image_size, patch_size=patch_size, min_overlap=min_overlap
    )
    if not idx:
        col = min(max(int(cx * grid_size), 0), grid_size - 1)
        row = min(max(int(cy * grid_size), 0), grid_size - 1)
        idx = [row * grid_size + col]
    return idx


def mask_to_patch_indices_safe(
    mask: np.ndarray,
    *,
    image_size: int,
    patch_size: int,
    grid_size: int,
    threshold: float = 0.25,
    fallback_box_cxcywh: tuple[float, float, float, float] | None = None,
) -> list[int]:
    """Patch indices a mask covers (≥ ``threshold`` patch coverage), never empty.

    Falls back to the box patches (then the centre patch) when the mask is too
    thin to cover any patch at the model resolution.
    """
    idx = mask_to_patch_indices(mask, image_size, patch_size, threshold=threshold)
    if idx:
        return idx
    if fallback_box_cxcywh is not None:
        return box_cxcywh_to_patch_indices(
            fallback_box_cxcywh,
            image_size=image_size,
            patch_size=patch_size,
            grid_size=grid_size,
            min_overlap=0.0,
        )
    return [0]


def indices_to_bags(
    per_region_idx: list[list[int]],
    image_slots: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a list of per-region patch-index lists into attention-pool bags.

    Returns ``(pad, mask, image_idx)``:
    - ``pad``      ``(M, K_max)`` long, ``-1`` at padding positions.
    - ``mask``     ``(M, K_max)`` bool, ``True`` at valid patches.
    - ``image_idx````(M,)`` long, source-image slot of each region.

    Empty regions are replaced by patch ``0`` so the pool head never sees an
    all-masked key set (which produces NaNs in MultiheadAttention).
    """
    cleaned = [idx if idx else [0] for idx in per_region_idx]
    k_max = max(len(idx) for idx in cleaned)
    m = len(cleaned)
    pad = torch.full((m, k_max), -1, dtype=torch.long)
    mask = torch.zeros(m, k_max, dtype=torch.bool)
    for i, idx in enumerate(cleaned):
        pad[i, : len(idx)] = torch.tensor(idx, dtype=torch.long)
        mask[i, : len(idx)] = True
    return (
        pad.to(device),
        mask.to(device),
        torch.tensor(image_slots, dtype=torch.long, device=device),
    )
