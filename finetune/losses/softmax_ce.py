"""Softmax cross-entropy — CLIP-style classification loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftmaxCELoss(nn.Module):
    """Standard multi-class cross-entropy with optional label smoothing.

    Compatible with both ``LinearHead`` (raw classifier logits) and
    ``PromptContrastiveHead`` on a CLIP backbone (similarity logits scaled
    by ``logit_scale``).
    """

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
