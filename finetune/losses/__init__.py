"""Loss functions for VLM finetuning.

Classification losses take ``(logits, labels)`` with integer class indices:

- ``softmax_ce``  — CLIP-style softmax cross-entropy. Standard for both the
  ``LinearHead`` and the ``PromptContrastiveHead`` with a CLIP backbone.
- ``siglip_bce``  — SigLIP-style per-class sigmoid BCE with one-hot targets.
  Matches SigLIP's pretraining objective; pair with the
  ``PromptContrastiveHead`` on a SigLIP backbone.

In-batch image-text pairing (the crop/region/global contrastive tasks) uses
either:

- ``in_batch_siglip.InBatchSigLIPLoss`` — pairwise sigmoid BCE over the batch's
  similarity matrix, with optional ``soft_match`` multi-positive targets for
  duplicate captions. Requires a backbone with a learned ``logit_bias``
  (SigLIP/SigLIP2).
- ``in_batch_infonce.InBatchInfoNCELoss`` — symmetric softmax cross-entropy,
  for backbones with no ``logit_bias`` (CLIP, DINOv3.txt).
"""

from finetune.losses.in_batch_siglip import InBatchSigLIPLoss
from finetune.losses.in_batch_infonce import InBatchInfoNCELoss
from finetune.losses.softmax_ce import SoftmaxCELoss
from finetune.losses.siglip_bce import SigLIPBCELoss
from finetune.losses.tips_local_global import TipsLocalGlobalLoss
from finetune.losses.multi_positive_siglip import MultiPositiveSigLIPLoss

__all__ = [
    "InBatchSigLIPLoss",
    "InBatchInfoNCELoss",
    "SoftmaxCELoss",
    "SigLIPBCELoss",
    "TipsLocalGlobalLoss",
    "MultiPositiveSigLIPLoss",
    "build_loss",
]


def build_loss(name: str, **kwargs):
    name = name.lower()
    if name in ("ce", "softmax_ce", "cross_entropy"):
        return SoftmaxCELoss(**kwargs)
    if name in ("siglip_bce", "siglip"):
        return SigLIPBCELoss(**kwargs)
    if name in ("in_batch_siglip", "in_batch_sigmoid"):
        return InBatchSigLIPLoss(**kwargs)
    if name in ("in_batch_infonce", "in_batch_softmax"):
        return InBatchInfoNCELoss(**kwargs)
    if name in ("tips", "tips_local_global"):
        return TipsLocalGlobalLoss(**kwargs)
    if name in ("multi_positive_siglip", "multi_positive"):
        return MultiPositiveSigLIPLoss(**kwargs)
    raise ValueError(
        f"Unknown loss '{name}'. Choose from: ce, siglip_bce, in_batch_siglip, "
        "in_batch_infonce, multi_positive_siglip, tips."
    )
