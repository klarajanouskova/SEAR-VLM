"""GPU-architecture workarounds applied once at process start.

Currently one: PyTorch's memory-efficient SDPA kernels are BROKEN on the
Blackwell (sm_12x) GPUs and corrupt results *silently*.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_configured = False


def configure_sdpa_backends() -> None:
    """Disable the memory-efficient SDPA backend on Blackwell (sm_12x).

    torch 2.10's fused-attention (cutlass ``fmha_cutlassF_*``) kernels are built
    for sm80-sm100. On sm_121 Blackwell GPUs (e.g. NVIDIA GB10)
    the SDPA dispatcher nevertheless SELECTS them; each call prints

        FATAL: kernel `fmha_cutlassF_bf16_aligned_64x64_rf_sm80` is for
        sm80-sm100, but was built for sm121

    and then returns WRONG OUTPUT instead of raising. Not degraded output —
    UNCORRELATED output. Forcing the kernel and comparing against the math
    reference on a GB10 (sm_121, torch 2.10) gives cosine
    ~0.00 in every dtype, masked and unmasked (max|delta| up to 512).

    WHICH CALLS ACTUALLY HIT IT is the subtle part, and the reason this went
    unnoticed: the dispatcher only falls back to mem-efficient when FLASH is
    ineligible. Measured end-to-end through the real dispatcher:

        attention                            no guard      with guard
        bf16, no mask  (SigLIP2 vision)      cos  0.999997   0.999997   <- flash, safe
        bf16, MASKED   (any text tower)      cos -0.000021   1.000000   <- GARBAGE
        fp32, no mask  (fp32 OWLv2 loaders)  cos  0.001407   1.000000   <- GARBAGE
        fp32, MASKED                         cos -0.000000   1.000000   <- GARBAGE

    So the vision towers are accidentally fine (flash takes them), while every
    TEXT tower (padding mask -> flash ineligible) and every FP32 attention
    (flash has no fp32 kernel at all) silently returns noise. That covers every
    zero-shot text-image score this repo computes. Any number produced on a
    Blackwell GPU without this guard is meaningless.

    Flash and math are both correct on sm_121 AND faster than the broken
    fallback (SAM3 box prompt: 387 ms on flash vs 4667 ms), so we simply turn
    the memory-efficient backend off there and let the dispatcher pick flash,
    falling back to math where flash cannot serve (fp32 / masked).

    No-op on sm80/sm90 (A100/H100-class GPUs), whose kernels are fine, and
    on CPU-only processes. Idempotent — safe to call from every entry point.
    """
    global _configured
    if _configured:
        return

    try:
        import torch
    except ImportError:  # CPU-only tooling without torch installed
        return
    if not torch.cuda.is_available():
        return

    major, minor = torch.cuda.get_device_capability(0)
    if major >= 12:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        logger.warning(
            "sm_%d%d (%s): disabled the memory-efficient SDPA backend — its cutlass "
            "kernels are built for sm80-sm100 and return WRONG attention output here "
            "(not just slow). Using flash+math.",
            major, minor, torch.cuda.get_device_name(0),
        )
    _configured = True


def configure_cudnn(enabled: bool = True) -> None:
    """Optionally turn cuDNN OFF for this process (a V100 workaround).

    On V100 GPUs SigLIP's patch-embed ``conv2d`` aborts with
    "GET was unable to find an engine to execute this computation" — cuDNN has no
    kernel for that conv/dtype combination on sm_70. Disabling cuDNN makes torch
    fall back to its native conv, which is FREE for a ViT: the patch embedding is
    the only convolution in the model, everything else is matmuls/attention.

    Default ``True`` is a no-op, so nothing changes on A100/H200/Blackwell — this
    only fires when a config sets ``cudnn_enabled=false`` (set it yourself on a
    V100; nothing detects the card automatically).
    """
    if enabled:
        return
    import torch

    if not torch.backends.cudnn.is_available():
        return
    torch.backends.cudnn.enabled = False
    logger.info("cuDNN DISABLED for this process (V100 patch-embed conv workaround).")


def cap_gpu_memory(limit_gb: float | None) -> None:
    """Cap this process's share of the GPU (courtesy on shared GPUs).

    On a machine where one GPU is shared by several users, a job that
    grabs the whole card starves everyone else. This bounds the caching
    allocator: exceeding ``limit_gb`` raises a normal CUDA OOM in THIS process
    instead of evicting someone else's work.

    ``None``/0 disables the cap (e.g. when the GPU is allocated exclusively).
    """
    if not limit_gb:
        return
    import torch

    if not torch.cuda.is_available():
        return
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    fraction = min(1.0, float(limit_gb) / total_gb)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    logger.info(
        "GPU memory capped at %.0f GiB of %.0f GiB (fraction %.2f) — shared box.",
        limit_gb, total_gb, fraction,
    )
