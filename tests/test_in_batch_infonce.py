"""In-batch InfoNCE — the objective CLIP/DINOv3.txt were pretrained with.

Guards the property that made it necessary: it is shift-invariant, so a
backbone with no ``logit_bias`` is fine under it (whereas sigmoid BCE
saturates every negative — see ``test_sigmoid_bce_is_NOT_shift_invariant``).
"""
from __future__ import annotations

import pytest
import torch

from finetune.losses import build_loss
from finetune.losses.in_batch_infonce import InBatchInfoNCELoss
from finetune.losses.in_batch_siglip import InBatchSigLIPLoss


def test_registry_builds_it():
    assert isinstance(build_loss("in_batch_infonce"), InBatchInfoNCELoss)
    assert isinstance(build_loss("in_batch_siglip"), InBatchSigLIPLoss)


def test_shift_invariance():
    """The whole point: no logit_bias means an arbitrary shift, which must not matter."""
    torch.manual_seed(0)
    loss_fn = InBatchInfoNCELoss()
    logits = torch.randn(6, 9)
    base = loss_fn(logits)
    for shift in (-12.9, -10.0, 0.0, 7.5):
        torch.testing.assert_close(loss_fn(logits + shift), base)


def test_sigmoid_bce_is_NOT_shift_invariant():
    """Contrast: this is exactly why CLIP under the SigLIP loss was broken."""
    torch.manual_seed(0)
    loss_fn = InBatchSigLIPLoss()
    logits = torch.randn(6, 9) * 20  # scale=100-ish cosines
    assert not torch.isclose(loss_fn(logits), loss_fn(logits - 10.0))


def test_perfect_alignment_gives_near_zero_loss():
    logits = torch.full((4, 6), -20.0)
    logits[torch.arange(4), torch.arange(4)] = 20.0
    assert InBatchInfoNCELoss()(logits).item() < 1e-6


def test_duplicate_positive_masking():
    """Two 'dog' regions must not be trained as each other's negatives."""
    torch.manual_seed(0)
    logits = torch.randn(3, 3, requires_grad=True)
    loss = InBatchInfoNCELoss(symmetric=False, soft_match=True)
    loss(logits, text_keys=["dog", "dog", "cat"]).backward()
    # cell (0,1): region 0's row, region 1's ("dog") caption — same class, masked.
    assert logits.grad[0, 1].abs().item() == 0.0
    assert logits.grad[0, 2].abs().item() > 0.0  # "cat" is a real negative


def test_symmetric_averages_both_directions():
    torch.manual_seed(0)
    logits = torch.randn(5, 5)
    sym = InBatchInfoNCELoss(symmetric=True)(logits)
    i2t = InBatchInfoNCELoss(symmetric=False)(logits)
    t2i = InBatchInfoNCELoss(symmetric=False)(logits.t())
    torch.testing.assert_close(sym, 0.5 * (i2t + t2i))


def test_more_columns_than_rows_required():
    with pytest.raises(ValueError, match="at least as many columns"):
        InBatchInfoNCELoss()(torch.randn(5, 3))
