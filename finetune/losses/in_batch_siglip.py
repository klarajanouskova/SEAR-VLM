"""In-batch SigLIP-style sigmoid BCE loss.

Given an (N, N) logit matrix produced by
``ContrastiveScaler(img_features, txt_features)``, the target is the identity
matrix: sample ``i``'s image is the unique positive for sample ``i``'s text
and a negative for every other text in the batch.

This matches SigLIP's pretraining objective for the open-world setting where
the text vocabulary varies per batch.

Optional ``soft_match`` mode: when ``text_keys`` are passed to ``forward``,
any two rows/columns with the same key are treated as positives (target=1),
so semantically duplicated negatives are not punished. Useful for region
batches where ``basic_label`` may repeat across images.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InBatchSigLIPLoss(nn.Module):
    """Sigmoid BCE on an (N, N) cosine-similarity logit matrix.

    Args:
        soft_match: If True, ``forward`` accepts a ``text_keys`` list and
            constructs the target as ``T[i, j] = 1`` whenever
            ``text_keys[i] == text_keys[j]`` (identity is included). When
            False, the target is always the identity matrix.
    """

    def __init__(self, soft_match: bool = False):
        super().__init__()
        self.soft_match = soft_match

    def forward(
        self,
        logits: torch.Tensor,
        text_keys: list | None = None,
    ) -> torch.Tensor:
        n_rows, n_cols = logits.shape
        if self.soft_match and text_keys is not None:
            if len(text_keys) != n_rows or n_rows != n_cols:
                raise ValueError(
                    f"soft_match requires square logits and matching text_keys; "
                    f"got logits {tuple(logits.shape)} and {len(text_keys)} keys."
                )
            # Hash keys to indices, then compare pairwise — O(N²) tensor op
            # instead of O(N²) Python loop. Identity is included automatically.
            unique: dict = {}
            ids = torch.tensor(
                [unique.setdefault(k, len(unique)) for k in text_keys],
                device=logits.device,
            )
            targets = (ids.unsqueeze(0) == ids.unsqueeze(1)).to(logits.dtype)
        else:
            if n_rows != n_cols:
                # Non-square (rare): still match diagonal positives only.
                size = min(n_rows, n_cols)
                targets = torch.zeros_like(logits)
                idx = torch.arange(size, device=logits.device)
                targets[idx, idx] = 1.0
            else:
                targets = torch.eye(n_rows, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, targets)
