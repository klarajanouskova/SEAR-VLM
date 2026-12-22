"""Zero-shot segmentation scoring — pure metric math (threshold sweep + mIoU).

Separated from ``runner.py`` (which owns the encoder forwards, upsampling, and
viz) so the sweep is a small testable unit, matching the package's
``<task>/metrics.py`` + ``<task>/runner.py`` split.

Inputs are already-scored, upsampled similarity maps the runner built: ``pos`` =
per positive ``(sim_map, gt_mask, …)``, ``neg`` = per hard negative
``(sim_map, …)``. The threshold is swept on raw cosine (absolute scale
preserved), so an absent concept's low activations stay below a positive-tuned
cut — a property library mIoU implementations that expect normalized per-class
scores do not model, which is why the sweep is in-repo.
"""
from __future__ import annotations

import numpy as np

from evaluation.dense.geometry import mask_iou


def sweep_best(pos, thresholds) -> tuple[float, float]:
    """``(best mean-IoU, threshold)`` over the sweep for ``(sim, gt, …)`` items."""
    best_miou, best_t = 0.0, float(thresholds[0])
    for t in thresholds:
        ious = [mask_iou(su > t, gt) for su, gt, *_ in pos]
        if ious:
            mean_iou = float(np.mean(ious))
            if mean_iou > best_miou:
                best_miou, best_t = mean_iou, float(t)
    return best_miou, best_t


def segmentation_metrics(pos, pos_sel, pos_held, neg, thresholds) -> dict[str, float]:
    """Oracle + held-out mIoU and hard-negative false-positive rates.

    - ``mIoU_oracle`` — threshold tuned on the SAME positives it scores (an upper
      bound; per-encoder thresholds, so compare across encoders with care).
      ``seg_threshold_oracle`` is the chosen cut.
    - ``mIoU_heldout`` — threshold picked on ``pos_sel`` (the first-fraction
      images) and scored on ``pos_held`` (the rest) — the honest,
      cross-encoder-comparable number. Emitted only when both sides are non-empty.
    - ``neg_fp_area`` / ``neg_fp_rate`` — mean image fraction fired / fraction of
      probes firing >1% area for ABSENT concepts, at the oracle threshold (both
      lower = better).
    """
    oracle_miou, oracle_t = sweep_best(pos, thresholds)
    mm: dict[str, float] = {
        "mIoU_oracle": oracle_miou, "seg_threshold_oracle": oracle_t,
        "n_pos": float(len(pos)),
    }
    if pos_sel and pos_held:
        _, t_sel = sweep_best(pos_sel, thresholds)
        mm["mIoU_heldout"] = float(np.mean(
            [mask_iou(su > t_sel, gt) for su, gt, *_ in pos_held]))
        mm["n_heldout"] = float(len(pos_held))
    if neg:
        fracs = [float((su > oracle_t).mean()) for su, *_ in neg]
        mm["neg_fp_area"] = float(np.mean(fracs))
        mm["neg_fp_rate"] = float(np.mean([f > 0.01 for f in fracs]))
        mm["n_neg"] = float(len(neg))
    return mm
