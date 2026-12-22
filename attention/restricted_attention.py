"""Attention restriction: limit patch tokens to attend only within a region."""

from __future__ import annotations
import torch
from contextlib import contextmanager
from typing import List, Optional


def build_region_attention_mask(
    region_indices: List[int],
    num_patches: int,
    device: torch.device,
    mode: str = "region_queries_only",
) -> torch.Tensor:
    """
    Build a 4-D additive attention mask (0 = attend, -inf = block).

    Shape: (1, 1, num_patches, num_patches).

    Args:
        region_indices: Flat patch indices inside the region.
        num_patches: Total number of patch tokens.
        device: Target device.
        mode:
            ``"region_queries_only"`` — only region-token queries are restricted
            to attend only to other region tokens; non-region queries are
            unrestricted.

            ``"all_queries"`` — every query (region and non-region) can only
            attend to region-token keys.  Non-region tokens receive context
            purely from the region.
    """
    mask = torch.zeros(1, 1, num_patches, num_patches, device=device)
    region_set = set(region_indices)
    non_region = [i for i in range(num_patches) if i not in region_set]

    if mode == "region_queries_only":
        # Block region queries from attending to non-region keys
        if region_indices and non_region:
            r_idx = torch.tensor(region_indices, device=device)
            nr_idx = torch.tensor(non_region, device=device)
            mask[:, :, r_idx[:, None], nr_idx[None, :]] = float("-inf")

    elif mode == "all_queries":
        # Block all queries from attending to non-region keys
        if non_region:
            nr_idx = torch.tensor(non_region, device=device)
            mask[:, :, :, nr_idx] = float("-inf")

    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    return mask


@contextmanager
def restricted_attention(
    model,
    region_indices: List[int],
    mode: str = "region_queries_only",
):
    """
    Context manager that temporarily hooks every self-attention layer in the
    vision encoder to apply a region-restricted attention mask.

    Usage::

        with restricted_attention(siglip2_model, region_indices):
            tokens = siglip2_model.get_patch_tokens(image)

    Hooks are removed when the context exits, leaving the model unmodified.

    Args:
        model: A SigLIP2 (or compatible BaseVLM) instance.
        region_indices: Patch indices that belong to the region.
        mode: See ``build_region_attention_mask``.
    """
    num_patches = model.num_patches
    device = model.device
    attn_mask = build_region_attention_mask(region_indices, num_patches, device, mode)

    handles = []

    def _pre_hook(module, args, kwargs):
        kwargs["attention_mask"] = attn_mask
        return args, kwargs

    # Find the self-attention modules in the vision encoder.
    # Match only the attention module itself (name ends with "self_attn"),
    # not its children (q_proj, k_proj, etc.) which are Linear layers and
    # would raise if they receive an unexpected 'attention_mask' kwarg.
    vision_encoder = model.get_vision_encoder()
    for name, submodule in vision_encoder.named_modules():
        if name.split(".")[-1] == "self_attn":
            h = submodule.register_forward_pre_hook(_pre_hook, with_kwargs=True)
            handles.append(h)

    try:
        yield
    finally:
        for h in handles:
            h.remove()


def get_restricted_patch_tokens(
    model,
    image,
    region_indices: List[int],
    mode: str = "region_queries_only",
) -> torch.Tensor:
    """
    Convenience wrapper: run the vision encoder with restricted attention and
    return the resulting patch tokens.

    Returns:
        Tensor of shape (num_patches, hidden_dim).
    """
    with restricted_attention(model, region_indices, mode=mode):
        tokens = model.get_patch_tokens(image)
    return tokens
