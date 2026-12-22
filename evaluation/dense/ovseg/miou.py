"""Semantic-segmentation scoring + shared geometry for the ovseg protocols.

Standard confusion-matrix mIoU (mmseg ``IoUMetric`` semantics): per-class
``IoU = TP / (TP + FP + FN)`` accumulated over the whole split, mean over the
classes that occur (union > 0). Predictions may be ``-1`` ("no prediction" —
e.g. pixels no SAM region covered on a benchmark without a background class);
those pixels count as FN for their GT class and FP for none.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IGNORE = 255


class ConfusionAccumulator:
    """Streaming (C+1)×C confusion matrix over ``(pred, gt)`` label maps."""

    def __init__(self, num_classes: int):
        self.c = int(num_classes)
        # rows: predicted class 0..C-1 plus the "no prediction" row C.
        self.cm = np.zeros((self.c + 1, self.c), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        """Add one image. ``pred`` int (H, W) in ``-1..C-1``; ``gt`` in
        ``0..C-1`` + 255 ignore. Shapes must match (both at GT resolution)."""
        if pred.shape != gt.shape:
            raise ValueError(f"pred {pred.shape} vs gt {gt.shape} shape mismatch")
        valid = gt != IGNORE
        g = gt[valid].astype(np.int64)
        p = pred[valid].astype(np.int64)
        if g.size and (g.min() < 0 or g.max() >= self.c):
            raise ValueError(f"GT labels outside [0, {self.c}) (got {g.min()}..{g.max()})")
        p = np.where(p < 0, self.c, p)  # "no prediction" row
        np.add.at(self.cm, (p, g), 1)

    def compute(self) -> dict[str, float]:
        cm = self.cm
        tp = np.diag(cm[: self.c])
        gt_per_class = cm.sum(axis=0)               # TP + FN
        pred_per_class = cm[: self.c].sum(axis=1)   # TP + FP
        union = gt_per_class + pred_per_class - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
            acc = np.where(gt_per_class > 0, tp / np.maximum(gt_per_class, 1), np.nan)
        total = gt_per_class.sum()
        return {
            "mIoU": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else 0.0,
            "mAcc": float(np.nanmean(acc)) if np.any(~np.isnan(acc)) else 0.0,
            "aAcc": float(tp.sum() / total) if total else 0.0,
            "n_classes_seen": float(np.sum(gt_per_class > 0)),
        }

    def per_class_iou(self) -> np.ndarray:
        """(C,) per-class IoU with NaN for classes never seen (for reports)."""
        cm = self.cm
        tp = np.diag(cm[: self.c])
        union = cm.sum(axis=0) + cm[: self.c].sum(axis=1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, tp / np.maximum(union, 1), np.nan)


def mask_to_grid_indices(
    mask: np.ndarray, grid_h: int, grid_w: int, threshold: float
) -> list[int]:
    """Flat patch indices a full-image-frame mask covers on a ``gh×gw`` grid.

    Warp semantics: the mask is area-resized to the grid ignoring aspect ratio
    — exactly how the square model transform warps the image, so mask and
    pixels stay aligned. ``threshold`` is the minimum coverage fraction; with
    ``threshold == 0`` any positive coverage keeps the patch (TextRegion's
    hard-mask convention). Returns ``[]`` for an empty mask.
    """
    if not mask.any():
        return []
    t = torch.from_numpy(np.ascontiguousarray(mask)).float()[None, None]
    cov = F.interpolate(t, size=(grid_h, grid_w), mode="area")[0, 0]
    keep = cov > threshold if threshold > 0 else cov > 0
    idx = keep.flatten().nonzero(as_tuple=True)[0].tolist()
    if not idx:  # thin mask that vanished at grid resolution -> best patch
        idx = [int(cov.flatten().argmax())]
    return idx


def paste_region_scores(
    region_scores: torch.Tensor,
    region_masks: list[np.ndarray],
    out_hw: tuple[int, int],
    *,
    logit_scale: float,
    prob_thd: float,
    has_background: bool,
    fallback_scores: torch.Tensor | None = None,
    query_idx: tuple[int, ...] | None = None,
    num_classes: int | None = None,
) -> np.ndarray:
    """TextRegion-style pasting: sum of ``score ⊗ mask``, softmax, argmax.

    Two optional released-code-parity knobs (used by the paper protocols):

    - ``fallback_scores`` — dense per-pixel scores ``(H, W, Q)`` used where no
      region covers (TextRegion's dense uncovered-pixel fallback). Without it,
      uncovered pixels get background / ``-1`` as before.
    - ``query_idx`` — per-query class index for synonym vocabularies. The
      released code softmaxes over *queries* first and collapses synonyms to
      classes by max **after** the softmax; the ordinary local path instead
      collapses cosine scores before calling this function.

    Args:
        region_scores: ``(R, Q)`` per-region query scores (cosine similarities);
            ``Q == C`` when ``query_idx`` is None.
        region_masks: R boolean masks in the GT frame (may overlap).
        out_hw: GT resolution.
        logit_scale: softmax sharpening (TextRegion ``region_logit_scale``).
        prob_thd: pixels whose max class probability falls below this become
            background (class 0) — only meaningful with ``has_background``.
        has_background: benchmark has a background class 0.
        fallback_scores: optional ``(H, W, Q)`` dense scores for uncovered pixels.
        query_idx: optional class index of each query column (length Q).
        num_classes: required with ``query_idx`` (fail-fast; never inferred).

    Returns:
        ``(H, W) int32`` predicted labels; ``-1`` where no region covers (only
        without ``fallback_scores``).
    """
    h, w = out_hw
    r, q = region_scores.shape
    if r != len(region_masks):
        raise ValueError(f"{r} score rows vs {len(region_masks)} masks")
    if (query_idx is None) != (num_classes is None):
        raise ValueError("query_idx and num_classes must be passed together")
    if query_idx is not None and (len(query_idx) != q or max(query_idx) >= num_classes):
        raise ValueError(f"query_idx (len {len(query_idx)}) vs {q} queries / {num_classes} classes")
    covered = np.zeros((h, w), dtype=bool)
    mask_tensors = []
    for m in region_masks:
        if m.shape != (h, w):
            raise ValueError(f"mask {m.shape} vs out {out_hw}")
        covered |= m
        mask_tensors.append(torch.from_numpy(m))
    if fallback_scores is not None:
        if tuple(fallback_scores.shape) != (h, w, q):
            raise ValueError(f"fallback {tuple(fallback_scores.shape)} vs {(h, w, q)}")
        logits = fallback_scores.detach().float().cpu().clone()
        logits[torch.from_numpy(covered)] = 0  # regions replace, not top up, the fallback
    else:
        logits = torch.zeros(h, w, q, dtype=torch.float32)
    for scores, mask_tensor in zip(region_scores.float().cpu(), mask_tensors):
        logits[mask_tensor] += scores
    probs = torch.softmax(logits * float(logit_scale), dim=-1)
    if query_idx is not None:
        idx = torch.tensor(query_idx)
        class_probs = probs.new_zeros((h, w, num_classes))
        for class_index in range(num_classes):
            columns = (idx == class_index).nonzero(as_tuple=True)[0]
            class_probs[..., class_index] = probs[..., columns].max(dim=-1).values
        probs = class_probs
    confidence, prediction = probs.max(dim=-1)
    pred = prediction.numpy().astype(np.int32)
    if has_background and prob_thd > 0:
        pred[confidence.numpy() < prob_thd] = 0
    if fallback_scores is None:
        pred[~covered] = 0 if has_background else -1
    return pred
