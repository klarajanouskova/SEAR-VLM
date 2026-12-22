"""Map full-resolution proposal masks to SigLIP patch-token bags."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.dense.ovseg.proposals import Proposal


def mask_to_patch_indices(
    mask: np.ndarray, grid_height: int, grid_width: int, threshold: float
) -> list[int]:
    """Return patches whose area-resized mask coverage exceeds ``threshold``.

    The model square-warps the whole image, so directly area-resizing the mask
    to the patch grid preserves the same correspondence. With threshold zero,
    every patch with any foreground coverage is retained.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {mask.shape}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if not mask.any():
        return []
    tensor = torch.from_numpy(np.ascontiguousarray(mask)).float()[None, None]
    coverage = F.interpolate(
        tensor, size=(grid_height, grid_width), mode="area"
    )[0, 0]
    keep = coverage > threshold if threshold > 0 else coverage > 0
    indices = keep.flatten().nonzero(as_tuple=True)[0].tolist()
    if not indices:
        indices = [int(coverage.flatten().argmax())]
    return indices


def proposal_patch_bags(
    proposals: list[Proposal], grid_size: int, mask_threshold: float
) -> tuple[list[list[int]], list[Proposal]]:
    """Build one patch-index bag per proposal, dropping empty masks."""
    bags: list[list[int]] = []
    kept: list[Proposal] = []
    for proposal in proposals:
        indices = mask_to_patch_indices(
            proposal.mask, grid_size, grid_size, mask_threshold
        )
        if indices:
            bags.append(indices)
            kept.append(proposal)
    return bags, kept
