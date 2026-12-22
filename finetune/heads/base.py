"""Head protocol — every classification head subclasses this.

Heads are plain ``nn.Module`` so they participate in
``accelerator.prepare(model)`` together with the backbone, and so their
parameters land in the optimizer with the rest.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Maps ``(B, embed_dim)`` features to ``(B, num_classes)`` logits.

    Subclasses set :attr:`num_classes` so the trainer/evaluator can introspect
    it without having to look at the config.
    """

    num_classes: int

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError
