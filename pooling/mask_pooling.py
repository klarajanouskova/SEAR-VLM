"""Mask pooling: mean-pool patch tokens at region positions."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from typing import List


def mask_pool(
    patch_tokens: torch.Tensor,
    region_indices: List[int],
    normalise: bool = True,
) -> torch.Tensor:
    """
    Mean-pool patch tokens at *region_indices*.

    Args:
        patch_tokens: Tensor of shape (num_patches, hidden_dim).
        region_indices: Indices of patches inside the region.
        normalise: If True, L2-normalise the output embedding.

    Returns:
        Region embedding of shape (hidden_dim,).

    Raises:
        ValueError: If region_indices is empty.
    """
    if not region_indices:
        raise ValueError("region_indices must be non-empty.")

    idx = torch.tensor(region_indices, dtype=torch.long, device=patch_tokens.device)
    region_tokens = patch_tokens[idx]          # (K, hidden_dim)
    embedding = region_tokens.mean(dim=0)       # (hidden_dim,)

    if normalise:
        embedding = F.normalize(embedding, dim=-1)

    return embedding


def weighted_mask_pool(
    patch_tokens: torch.Tensor,
    region_indices: List[int],
    weights: torch.Tensor,
    normalise: bool = True,
) -> torch.Tensor:
    """
    Weighted mean-pool patch tokens using per-patch scalar weights.

    Args:
        patch_tokens: (num_patches, hidden_dim).
        region_indices: Indices of region patches.
        weights: 1-D tensor of shape (len(region_indices),) with non-negative weights.
        normalise: L2-normalise output.

    Returns:
        Embedding of shape (hidden_dim,).
    """
    if not region_indices:
        raise ValueError("region_indices must be non-empty.")

    idx = torch.tensor(region_indices, dtype=torch.long, device=patch_tokens.device)
    region_tokens = patch_tokens[idx]  # (K, hidden_dim)
    w = weights.to(patch_tokens.device).float()
    w = w / (w.sum() + 1e-8)
    embedding = (region_tokens * w.unsqueeze(-1)).sum(dim=0)

    if normalise:
        embedding = F.normalize(embedding, dim=-1)

    return embedding
