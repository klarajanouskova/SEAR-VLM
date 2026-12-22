"""Bounding-box pooling: mean-pool patches that overlap with a box."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from typing import Tuple

from regions.patch_mapping import bbox_to_patch_indices


def bbox_pool(
    patch_tokens: torch.Tensor,
    bbox: Tuple[int, int, int, int],
    image_size: int,
    patch_size: int,
    normalise: bool = True,
) -> torch.Tensor:
    """
    Pool patch tokens whose receptive field overlaps with *bbox*.

    Args:
        patch_tokens: (num_patches, hidden_dim).
        bbox: (x1, y1, x2, y2) in pixel coordinates.
        image_size: Square input image size in pixels.
        patch_size: Patch side length in pixels.
        normalise: L2-normalise output.

    Returns:
        Region embedding of shape (hidden_dim,).
    """
    indices = bbox_to_patch_indices(bbox, image_size, patch_size)
    if not indices:
        raise ValueError(f"Bounding box {bbox} maps to no patches.")

    idx = torch.tensor(indices, dtype=torch.long, device=patch_tokens.device)
    embedding = patch_tokens[idx].mean(dim=0)

    if normalise:
        embedding = F.normalize(embedding, dim=-1)

    return embedding
