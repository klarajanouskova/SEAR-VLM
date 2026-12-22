"""Learnable logit_scale and logit_bias for in-batch contrastive losses.

Kept separate from the backbone so a frozen `BaseVLM` is not touched by the
optimizer. Initialized from the backbone's own calibration (``logit_scale``
and ``logit_bias`` on SigLIP) so the starting point matches zero-shot.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveScaler(nn.Module):
    """Compute ``logit_scale * (img_norm @ txt_norm.T) + logit_bias``.

    Args:
        init_scale: Initial value of ``logit_scale`` (already exponentiated;
            i.e. pass ``backbone.logit_scale.exp().item()``).
        init_bias:  Initial value of ``logit_bias``. Pass ``None`` for CLIP-style
            backbones with no bias term.
    """

    def __init__(self, init_scale: float, init_bias: float | None = None):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.logit_bias: nn.Parameter | None = (
            nn.Parameter(torch.tensor(float(init_bias))) if init_bias is not None else None
        )

    def forward(
        self, img_features: torch.Tensor, txt_features: torch.Tensor
    ) -> torch.Tensor:
        """Return the (N, M) logit matrix from possibly-unnormalized features."""
        img = F.normalize(img_features, dim=-1)
        txt = F.normalize(txt_features, dim=-1)
        logits = self.logit_scale * (img @ txt.T)
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits
