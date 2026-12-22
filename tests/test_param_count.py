"""Hermetic test for the parameter-count helper."""
from __future__ import annotations

import torch.nn as nn

from finetune.optim import count_parameters


def test_count_parameters_trainable_vs_total():
    m = nn.Linear(4, 2)  # weight 4*2=8 + bias 2 = 10 params
    for p in m.parameters():
        p.requires_grad = True
    assert count_parameters(m) == (10, 10)

    m.bias.requires_grad = False  # freeze 2
    assert count_parameters(m) == (8, 10)
