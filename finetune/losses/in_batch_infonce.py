"""In-batch InfoNCE — the softmax contrastive loss CLIP/DINOv3.txt were trained with.

The counterpart of :class:`~finetune.losses.in_batch_siglip.InBatchSigLIPLoss`,
for backbones that were *not* pretrained with SigLIP's sigmoid objective.

WHY THIS EXISTS. SigLIP's loss is a sigmoid BCE over every pair independently,
and it only works because SigLIP also learns a large negative ``logit_bias``:
with one positive against R+H-1 negatives, a bias of 0 makes
``sigmoid(scale * cos) ~ 1`` for *every* pair and every negative starts
maximally wrong. CLIP and DINOv3.txt were trained with softmax cross-entropy and
expose **no bias at all**, so running them under the sigmoid loss is a
misconfiguration, not a design choice. Softmax CE is shift-invariant, so the
missing bias is a non-issue here — the objective simply matches how these
backbones were pretrained.

Shape contract matches the SigLIP loss so the two are drop-in alternatives:
``logits`` is ``(R, R+H)`` — R region positives on the diagonal, followed by H
hard-negative distractor columns that belong to no region.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InBatchInfoNCELoss(nn.Module):
    """Symmetric softmax cross-entropy on an ``(R, R+H)`` logit matrix.

    Args:
        symmetric: Average the image→text and text→image directions, as CLIP
            does. The text→image direction runs over the square ``(R, R)`` block
            only — the H distractor columns have no image to retrieve.
        soft_match: If True, ``forward`` accepts a ``text_keys`` list and blanks
            out (``-inf``) the off-diagonal cells where two regions in the batch
            carry the *same* caption, so they are not trained as each other's
            negatives — the softmax analogue of
            :class:`~finetune.losses.in_batch_siglip.InBatchSigLIPLoss`'s
            ``soft_match`` (which instead marks them as extra positive targets;
            plain softmax cross-entropy only supports one positive per row, so
            here duplicates are excluded rather than added).
    """

    def __init__(self, symmetric: bool = True, soft_match: bool = False):
        super().__init__()
        self.symmetric = symmetric
        self.soft_match = soft_match

    def forward(
        self,
        logits: torch.Tensor,
        text_keys: list | None = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: ``(R, R+H)``.
            text_keys: ``(R,)`` normalised key per region positive; used only
                when ``soft_match`` is set.
        """
        n_rows, n_cols = logits.shape
        n_hard = n_cols - n_rows
        if n_hard < 0:
            raise ValueError(
                f"logits must have at least as many columns as rows (R positives "
                f"+ H hard negatives); got {tuple(logits.shape)}."
            )

        masked = logits
        if self.soft_match and text_keys is not None:
            if len(text_keys) != n_rows:
                raise ValueError(
                    f"text_keys must have one entry per row; got "
                    f"{len(text_keys)} for {n_rows} rows."
                )
            unique: dict = {}
            ids = torch.tensor(
                [unique.setdefault(k, len(unique)) for k in text_keys],
                device=logits.device,
            )
            dup = ids.unsqueeze(0) == ids.unsqueeze(1)
            dup.fill_diagonal_(False)  # the diagonal is the positive, keep it
            if dup.any():
                masked = masked.clone()
                neg_inf = torch.finfo(masked.dtype).min
                masked[:, :n_rows] = masked[:, :n_rows].masked_fill(dup, neg_inf)

        target = torch.arange(n_rows, device=logits.device)
        i2t = F.cross_entropy(masked, target)
        if not self.symmetric:
            return i2t
        # text->image: only the square block has images to retrieve.
        t2i = F.cross_entropy(masked[:, :n_rows].t(), target)
        return 0.5 * (i2t + t2i)
