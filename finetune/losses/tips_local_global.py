"""TIPS-style local-to-global patch alignment loss.

Motivation
----------
Region-pool finetuning (``owl_siglip2_dense_regionpool`` /
``region_api_align_datacomp``) trains the SigLIP2 attention-pooling MAP head to
pool *multi-patch* object regions. Nothing in that objective keeps the
*per-patch* readout discriminative, so the head is free to lean entirely on its
probe-attention aggregation and let the single-patch value pathway collapse into
a narrow cone (every patch ends up near-equally similar to every text → dense
zero-shot segmentation collapses; see ``reports/dense_bench_global``). The
global-caption term only anchors the *full-image* pool, not the per-patch space,
so it does not fix this.

This loss is a lightweight adaptation of the local→global alignment idea from
**TIPS** (*Text-Image Pretraining with Spatial awareness*, Maninis et al.,
2024/2025). TIPS proper uses DINO/iBOT self-distillation with an EMA teacher;
here we use a teacher-free, in-batch contrastive form that fits SigLIP2's
sigmoid objective and the repo's existing in-batch machinery:

    each LOCAL (per-patch) feature is pulled toward the GLOBAL embedding of its
    OWN image and pushed away from the global embeddings of the OTHER images in
    the batch.

Because the contrastive is *across images* (not "every patch → the one global
vector"), patches within an image stay free to differ — they only have to keep
their image identity recoverable. That regularises the per-patch features back
into the text-aligned, discriminative space the global embedding occupies,
directly countering the dense collapse.

The module is pure: it consumes a ``(N_local, B_global)`` logit matrix (produced
by :class:`~finetune.heads.contrastive_scaler.ContrastiveScaler` from
already-pooled local/global features) plus a ``(N_local,)`` owner index, so it is
backbone-agnostic and unit-testable without a model. The task is responsible for
producing the local/global features through the trained MAP head (see
``SigLIP2FinetuneAdapter.per_patch_features_grad`` /
``global_features_from_tokens``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_MODES = ("sigmoid", "softmax")


class TipsLocalGlobalLoss(nn.Module):
    """In-batch local→global alignment loss.

    Args:
        mode: ``"sigmoid"`` (default, SigLIP-consistent) — pairwise sigmoid BCE
            over the ``(N_local, B_global)`` logit matrix, with a 1 at each
            local's own image column and 0 elsewhere. ``"softmax"`` — cross
            entropy treating "which image does this patch belong to?" as a
            ``B_global``-way classification (InfoNCE/DINO-style).
    """

    def __init__(self, mode: str = "sigmoid"):
        super().__init__()
        mode = str(mode).lower()
        if mode not in _MODES:
            raise ValueError(f"TipsLocalGlobalLoss mode={mode!r} invalid; choose {_MODES}.")
        self.mode = mode

    def forward(self, logits: torch.Tensor, owner_index: torch.Tensor) -> torch.Tensor:
        """Compute the local→global alignment loss.

        Args:
            logits: ``(N_local, B_global)`` scaled similarity logits — each row
                is one local (patch) feature scored against every image's global
                embedding. Typically ``scaler(local_feats, global_feats)``.
            owner_index: ``(N_local,)`` long; ``owner_index[n]`` is the column
                (image index in ``[0, B_global)``) that local ``n`` belongs to.

        Returns:
            Scalar loss.
        """
        if logits.dim() != 2:
            raise ValueError(f"logits must be 2-D (N_local, B_global); got {tuple(logits.shape)}.")
        n_local, b_global = logits.shape
        if owner_index.shape != (n_local,):
            raise ValueError(
                f"owner_index must be ({n_local},); got {tuple(owner_index.shape)}."
            )
        owner_index = owner_index.to(logits.device).long()
        if self.mode == "softmax":
            return F.cross_entropy(logits, owner_index)
        # sigmoid: block target — 1 at the owning image's column, 0 elsewhere.
        targets = torch.zeros_like(logits)
        targets[torch.arange(n_local, device=logits.device), owner_index] = 1.0
        return F.binary_cross_entropy_with_logits(logits, targets)


def owner_index_for_grid(batch_size: int, patches_per_image: int, device) -> torch.Tensor:
    """``(batch_size * patches_per_image,)`` owner index for a flattened patch grid.

    Row-major flatten of ``(B, P)`` local features → ``[0]*P, [1]*P, ...`` so it
    lines up with ``local_feats.reshape(B * P, D)``.
    """
    return torch.arange(batch_size, device=device).repeat_interleave(patches_per_image)


def parse_tips_config(cfg) -> tuple[bool, float, "TipsLocalGlobalLoss | None", int]:
    """Read + validate the optional TIPS block from ``cfg.data``.

    Returns ``(include_tips, weight, loss_fn, chunk_size)``. Fail-fast: a
    missing ``tips_loss_weight`` when ``include_tips`` is set is an error (it
    materially changes the objective). ``tips_chunk_size`` (default 8192) is a
    memory knob only — it never changes the loss value (row-count-weighted
    chunk means recombine exactly).
    """
    data = cfg.get("data", {}) or {}
    include = bool(data.get("include_tips", False))
    if not include:
        return False, 0.0, None, 0
    wt = data.get("tips_loss_weight")
    if wt is None:
        raise ValueError(
            "data.include_tips=true requires data.tips_loss_weight (>= 0)."
        )
    wt = float(wt)
    if wt < 0.0:
        raise ValueError(f"data.tips_loss_weight={wt} invalid; expected >= 0.")
    loss_fn = TipsLocalGlobalLoss(mode=str(data.get("tips_mode", "sigmoid")))
    chunk = int(data.get("tips_chunk_size", 8192))
    return True, wt, loss_fn, chunk


def tips_loss_for_batch(
    adapter,
    scaler,
    loss_fn: TipsLocalGlobalLoss,
    pixel_values: torch.Tensor | None = None,
    *,
    chunk_size: int,
    tokens: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """TIPS local→global alignment over one image batch (chunked, checkpointed).

    Pools every patch through the MAP head (the per-patch dense readout — the
    region head when the dual-pool-head strategy installed one, else the global
    head) and the whole grid through the same-family global head, then pulls
    each patch toward its own image's global and away from the others'
    (in-batch). Touches only params the tasks already train (pool head +
    scaler + vision LoRA), so it is DDP-safe. Returns ``None`` for a
    single-image batch (no in-batch negatives).

    ``tokens`` — optional precomputed ``adapter.patch_tokens(pixel_values)``
    ``(B, P, D)`` from the calling task's own forward over the SAME pixel
    batch; skips the second ViT forward here. TIPS trains the encoder, so the
    tokens must carry grad — never pass a detached tensor (a detach-mode region
    branch hands over its pre-detach tokens); this is fail-fast enforced below.
    When ``tokens`` is given, ``pixel_values`` is unused and may be ``None`` —
    callers should not move it to device just to satisfy this signature.

    **Memory**: the naive readout pools all ``B*P`` single-token bags through
    the head at once — the MLP intermediate (``B*P*4D``) is retained for
    backward and OOMs at large batch (294,912 bags at bs=512). Instead the
    patches stream in ``chunk_size`` chunks with each chunk's pool
    gradient-checkpointed, so the big activation is freed after each chunk
    (recomputed in backward). The loss is a row-mean, so the chunk losses
    recombine exactly (row-count-weighted sum / total).
    """
    from torch.utils.checkpoint import checkpoint

    if tokens is None:
        if pixel_values is None:
            raise ValueError(
                "tips_loss_for_batch: pass tokens or pixel_values (both None)."
            )
        b = pixel_values.shape[0]
        if b < 2:
            return None
        device = pixel_values.device
        tokens = adapter.patch_tokens(pixel_values)        # (B, P, D)
    else:
        b, device = tokens.shape[0], tokens.device
        if b < 2:
            return None
        if pixel_values is not None and pixel_values.shape[0] != b:
            raise ValueError(
                f"tips_loss_for_batch: tokens batch dim {b} != pixel_values "
                f"batch dim {pixel_values.shape[0]}; pass the tokens computed "
                "from this exact pixel batch."
            )
        if not tokens.requires_grad and torch.is_grad_enabled():
            raise ValueError(
                "tips_loss_for_batch: tokens must carry grad (TIPS trains the "
                "encoder); got a detached tensor."
            )
    glob = adapter.global_features_from_tokens(tokens)     # (B, D)
    p, d = tokens.shape[1], tokens.shape[2]
    flat = tokens.reshape(b * p, d)                        # (B*P, D)
    owner = owner_index_for_grid(b, p, device)
    region_head = getattr(adapter, "region_head", None)

    def _pool(bags):  # (c, 1, D) -> (c, D); checkpointed per chunk
        return adapter.vlm.pool_with_attention_head_grad(bags, head=region_head)

    n = b * p
    chunk = max(1, int(chunk_size))
    loss_sum = torch.zeros((), device=device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        bags = flat[s:e].unsqueeze(1)                          # (c, 1, D)
        pooled = checkpoint(_pool, bags, use_reentrant=False)  # (c, D)
        logits = scaler(pooled, glob)                          # (c, B)
        loss_c = loss_fn(logits, owner[s:e])                   # row-mean
        loss_sum = loss_sum + loss_c * float(e - s)
    return loss_sum / float(n)
