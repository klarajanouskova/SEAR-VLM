"""The one binary-mask module (NumPy bool masks).

``mask_iou`` used to exist twice (``dense_eval/geom.py`` and
``localization/refine.py``); this is the single implementation. It stays a
six-line NumPy function rather than torchmetrics' ``binary_jaccard_index``:
the callers run it inside per-threshold sweeps on bool arrays (a tensor
round-trip per call buys nothing), and the empty∧empty → 0.0 convention below
must hold exactly (an absent-concept probe with an empty prediction is a
*correct rejection*, not IoU 1).
"""
from __future__ import annotations

import numpy as np


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """IoU between two boolean masks. Returns 0.0 when both are empty."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(union) if union else 0.0
