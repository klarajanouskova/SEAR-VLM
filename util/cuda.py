"""CUDA probing helpers shared across scripts."""

from __future__ import annotations

import torch


def cuda_usable(min_mb: int = 128) -> bool:
    """Return True only if CUDA can actually allocate memory, not just initialize.

    On unified-memory GPUs (e.g. GB10) the CUDA context initialises fine but
    the available virtual-address space is much smaller than the reported
    total, so an fp32 model load OOMs on the very first allocation. Probing
    with a small tensor lets callers decide whether to pre-cast to bf16
    before moving to CUDA — or fall back to CPU entirely.
    """
    if not torch.cuda.is_available():
        return False
    try:
        probe = torch.empty(min_mb * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
        del probe
        torch.cuda.empty_cache()
        return True
    except Exception:
        return False
