"""SigLIP-style sigmoid BCE — matches SigLIP's pretraining objective.

For ImageNet classification with a fixed prompt classifier (Path B), SigLIP's
loss reduces to: each (image, class-prompt) pair gets a binary "match / not
match" label, scored independently with a sigmoid. The positive label is the
ground-truth class; all other 999 classes are negatives.

Concretely::

    logits = logit_scale * (img_norm @ txt_norm.T) + logit_bias    # (B, C)
    targets = one_hot(labels, num_classes) * 2 - 1                  # ±1
    loss = -log(sigmoid(logits * targets)).mean()

That's algebraically equivalent to ``F.binary_cross_entropy_with_logits``
on logits with one-hot {0, 1} targets — we use the standard form because
PyTorch's BCE-with-logits is numerically stable and better-tuned.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigLIPBCELoss(nn.Module):
    """Per-class sigmoid BCE with one-hot targets.

    Args:
        positive_weight: Optional ``pos_weight`` for BCE — useful when the
            extreme class imbalance (1 positive vs 999 negatives per sample)
            causes the loss to be dominated by negatives. Default None
            (matches SigLIP's pretraining setup, which simply averages).
    """

    def __init__(self, positive_weight: float | None = None):
        super().__init__()
        self.positive_weight = positive_weight

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        targets = F.one_hot(labels, num_classes=logits.shape[-1]).to(logits.dtype)
        pos_weight = (
            torch.tensor(self.positive_weight, device=logits.device, dtype=logits.dtype)
            if self.positive_weight is not None
            else None
        )
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
