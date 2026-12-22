"""Shared zero-shot scoring helpers.

The one home for the "template class names → encode → normalize → calibrated
scores" pipeline that used to be re-implemented per eval (multilabel runner,
ReImageNet runner, in1k zero-shot validation, in1k per-class script). Pure
tensor/string helpers — no Hydra, no model loading.

Score spaces: with a ``logit_scale`` the score is the calibrated probability
``sigmoid(scale * cos + bias)`` (SigLIP; ``bias=None`` covers CLIP-style
backbones) and thresholds are probabilities; without a scale the score is the
raw cosine similarity.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

PROMPT_PLACEHOLDER = "{c}"


def format_prompts(classnames: list[str], template: str) -> list[str]:
    """Substitute each class name into ``template`` (``{c}`` placeholder)."""
    if PROMPT_PLACEHOLDER not in template:
        raise ValueError(
            f"prompt template {template!r} has no {PROMPT_PLACEHOLDER!r} placeholder"
        )
    return [template.format(c=c) for c in classnames]


@torch.no_grad()
def contrastive_scores(
    img_features: Tensor,
    txt_features: Tensor,
    *,
    logit_scale: float | Tensor | None,
    logit_bias: float | Tensor | None,
) -> tuple[Tensor, str]:
    """Score images against texts: ``(N, D) x (C, D) -> (N, C)``.

    Features may arrive raw (un-normalized) and in any float dtype (bf16
    autocast included); both sides are L2-normalized in fp32 here. Returns
    ``(scores, score_space)`` with ``score_space`` ``"prob"`` (calibrated
    sigmoid probability) when ``logit_scale`` is given, else ``"cosine"``.
    """
    img_n = torch.nn.functional.normalize(img_features.float(), dim=-1)
    txt_n = torch.nn.functional.normalize(txt_features.float(), dim=-1)
    cos = img_n @ txt_n.T
    if logit_scale is None:
        return cos, "cosine"
    logits = logit_scale * cos
    if logit_bias is not None:
        logits = logits + logit_bias
    return torch.sigmoid(logits), "prob"


def effective_calibration(
    logit_scale: float | None, logit_bias: float | None
) -> tuple[float | None, float | None]:
    """Score-space policy: calibrated probabilities only with a full
    ``(scale, bias)`` calibration (SigLIP); backbones without a learned bias
    (CLIP) are scored in raw cosine space — ``sigmoid(scale*cos)`` alone
    saturates and makes thresholds meaningless. Ranking metrics are unaffected
    either way."""
    if logit_scale is None or logit_bias is None:
        return None, None
    return logit_scale, logit_bias


def subset_indices(n_total: int, num_images: int, seed: int) -> list[int]:
    """Deterministic sorted subset of ``num_images`` indices in ``[0, n_total)``.

    Returns all indices when ``num_images`` is non-positive or >= ``n_total``.
    Seeded so every DDP rank selects the same subset before any sampler shards
    it. Shared by ``finetune/in1k_zeroshot.py`` and the dense-benchmark loaders,
    which import it from here instead of keeping their own copies.
    """
    if num_images <= 0 or num_images >= n_total:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=num_images, replace=False))
