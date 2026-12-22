"""Rectangular multi-positive SigLIP sigmoid-BCE loss.

For a batch of R region embeddings and V (deduplicated) part-text embeddings,
the (R, V) similarity logits are matched against an explicit multi-positive
target matrix T where ``T[r, v] = 1`` iff part-text v is one of region r's
parts. Every non-target column of a row is a negative for that region, so a
region's own parts are never among its negatives (the vocabulary is
deduplicated upstream by the collator).

Unlike ``InBatchSigLIPLoss`` (square; diagonal or key-based positives), the
matrix is rectangular and each row may carry several positives.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiPositiveSigLIPLoss(nn.Module):
    """Sigmoid BCE on an ``(R, V)`` logit matrix against an explicit ``(R, V)`` target."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                f"MultiPositiveSigLIPLoss needs matching shapes; got logits "
                f"{tuple(logits.shape)} and targets {tuple(targets.shape)}."
            )
        return F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype))
