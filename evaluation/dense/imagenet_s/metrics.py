"""Macro (per-class-mean) top-1 accuracy for ImageNet-S masked classification.

Alpha-CLIP's ImageNet-S protocol reports the **mean of per-class top-1
accuracies** (macro), not plain top-1 — with 919 classes of unequal validation
counts (5–104 images) the two differ, so the harness computes both and reports
macro as the headline. Pure numpy, CPU-testable.
"""

from __future__ import annotations

import numpy as np


def macro_top1(correct: np.ndarray, total: np.ndarray) -> float:
    """Mean of per-class accuracies over the classes that have samples.

    Classes with ``total == 0`` (possible under a stratified subset smaller
    than the class count) are excluded from the mean rather than counted as 0.
    """
    seen = total > 0
    if not seen.any():
        raise ValueError("macro_top1: no class has any samples")
    return float((correct[seen] / total[seen]).mean())


class PerClassAccuracyMeter:
    """Accumulate per-class top-1 counts; expose macro/micro + the raw dump."""

    def __init__(self, num_classes: int):
        self.correct = np.zeros(num_classes, dtype=np.int64)
        self.total = np.zeros(num_classes, dtype=np.int64)

    def update(self, gt_idx: np.ndarray, pred_idx: np.ndarray) -> None:
        """Add one batch of ground-truth / argmax-prediction class indices."""
        gt = np.asarray(gt_idx, dtype=np.int64)
        pred = np.asarray(pred_idx, dtype=np.int64)
        if gt.shape != pred.shape:
            raise ValueError(f"shape mismatch: gt {gt.shape} vs pred {pred.shape}")
        np.add.at(self.total, gt, 1)
        np.add.at(self.correct, gt[gt == pred], 1)

    @property
    def n_images(self) -> int:
        return int(self.total.sum())

    def compute(self) -> dict[str, float]:
        """``{top1_macro, top1_micro, n_images, n_classes_seen}``."""
        return {
            "top1_macro": macro_top1(self.correct, self.total),
            "top1_micro": float(self.correct.sum() / max(self.total.sum(), 1)),
            "n_images": float(self.n_images),
            "n_classes_seen": float(int((self.total > 0).sum())),
        }

    def per_class(self) -> dict[str, list[int]]:
        """Raw per-class counts for the JSON dump (granularity-split fodder)."""
        return {
            "correct": self.correct.tolist(),
            "total": self.total.tolist(),
        }
