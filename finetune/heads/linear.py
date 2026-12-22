"""Linear classifier head — a single ``nn.Linear`` over backbone features."""

from __future__ import annotations

import torch
import torch.nn as nn

from finetune.heads.base import ClassificationHead


class LinearHead(ClassificationHead):
    """``nn.Linear(embed_dim, num_classes)``.

    Path A in the design: simplest classification head, used both for the
    bare linear-probe (frozen backbone) and as the LoRA-adapter target.
    """

    def __init__(self, embed_dim: int, num_classes: int, bias: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Linear(embed_dim, num_classes, bias=bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)
