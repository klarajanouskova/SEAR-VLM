"""Referring-expression scoring — pure metric math (no encoder / no I/O).

Matches the ``<task>/metrics.py`` + ``<task>/runner.py`` split used across
``evaluation/dense``: runners own the forwards and candidate construction,
meters own the arithmetic, so parity-critical scoring is a small testable unit.

Provenance:

- :class:`RecMeter` follows the ReCLIP evaluation loop (``allenai/reclip``
  ``main.py``): per *sentence*, the selected box is correct iff its IoU with a
  gold box clears the threshold. ReCLIP tests ``iou > 0.5`` strictly; the
  ordinary dense task defaults to ``>= iou_thr``, while
  paper profiles can request strict comparison with ``inclusive=False``.
  These are identical in practice with GT candidates: the selected box is
  either the gold box (IoU = 1) or a different annotated box, so exact 0.5
  ties are measure-zero float events.
- :class:`MaskClsMeter` implements the MaskInversion referring-expression
  classification metrics: top-1/5/10 accuracy of ranking the image's candidate
  masks against the expression, plus mIoU / oIoU computed from the *selected*
  (top-1) mask. MaskInversion's official evaluation code is NOT public (the
  ``WalBouss/MaskInversion`` repo ships only the method — checked 2026-07-07),
  so the definitions are vendored from the paper and the standard referring-
  segmentation conventions it cites: ``mIoU`` = per-expression mean of
  IoU(selected mask, GT mask); ``oIoU`` = Σ intersections / Σ unions across
  all expressions. Top-k counts every expression regardless of candidate-set
  size (their protocol); ``avg_candidates`` is reported so small-set inflation
  stays visible.
"""

from __future__ import annotations

import numpy as np

from util.mask_ops import mask_iou  # noqa: F401 — re-exported for the runners


def box_iou_xywh(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float],
) -> float:
    """IoU of two ``xywh`` boxes (any consistent frame; we pass normalised)."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class RecMeter:
    """Protocol A (REC) tallies for ONE encoder-readout column across images."""

    def __init__(self, iou_thr: float = 0.5, *, inclusive: bool = True) -> None:
        self.iou_thr = float(iou_thr)
        self.inclusive = bool(inclusive)
        self.n = 0
        self.hits = 0
        self.hits_ann = 0
        self.n_ann = 0
        self.cand_sizes: list[int] = []

    def note_candidates(self, n_cand: int) -> None:
        self.cand_sizes.append(int(n_cand))

    def update(
        self,
        selected_box: tuple[float, float, float, float],
        gold_boxes: list[tuple[float, float, float, float]],
        *,
        selected_is_gold_ann: bool | None = None,
    ) -> bool:
        """Score one sentence trial.

        Args:
            selected_box: the argmax candidate's box (normalised xywh).
            gold_boxes: the gold annotation box(es) of the reference.
            selected_is_gold_ann: for GT candidates only — whether the selected
                candidate *is* the gold annotation (identity, stricter than
                IoU); ``None`` for detection proposals (no identity exists).

        Returns:
            Whether the trial counted as correct (IoU criterion).
        """
        if self.inclusive:
            correct = any(box_iou_xywh(selected_box, g) >= self.iou_thr for g in gold_boxes)
        else:
            correct = any(box_iou_xywh(selected_box, g) > self.iou_thr for g in gold_boxes)
        self.n += 1
        self.hits += int(correct)
        if selected_is_gold_ann is not None:
            self.n_ann += 1
            self.hits_ann += int(selected_is_gold_ann)
        return correct

    def compute(self) -> dict[str, float]:
        m: dict[str, float] = {
            "acc": self.hits / max(1, self.n),
            "n_expressions": float(self.n),
            "avg_candidates": float(np.mean(self.cand_sizes)) if self.cand_sizes else 0.0,
        }
        if self.n_ann:
            m["acc_ann"] = self.hits_ann / self.n_ann
        return m


class MaskClsMeter:
    """Protocol B (MaskInversion referring-expression classification) tallies.

    One meter per encoder-readout column. ``update`` consumes one expression's
    candidate ranking plus the selected/GT masks; ``compute`` emits
    ``top1/top5/top10`` accuracy, ``mIoU``, ``oIoU``.
    """

    TOP_KS = (1, 5, 10)

    def __init__(self) -> None:
        self.n = 0
        self.topk_hits = {k: 0 for k in self.TOP_KS}
        self.iou_sum = 0.0
        self.inter_sum = 0
        self.union_sum = 0
        self.cand_sizes: list[int] = []

    def note_candidates(self, n_cand: int) -> None:
        self.cand_sizes.append(int(n_cand))

    def update(
        self,
        ranked_region_ids: list,
        gt_region_ids: tuple,
        selected_mask: np.ndarray | None,
        gt_mask: np.ndarray | None,
    ) -> None:
        """Score one expression.

        Args:
            ranked_region_ids: candidate region ids, best-first.
            gt_region_ids: the expression's gold region id(s).
            selected_mask: boolean mask of the top-1 candidate (original frame).
            gt_mask: boolean mask of the gold region.
        """
        if not ranked_region_ids:
            raise ValueError("empty candidate ranking")
        gt = set(gt_region_ids)
        self.n += 1
        for k in self.TOP_KS:
            if gt & set(ranked_region_ids[:k]):
                self.topk_hits[k] += 1
        if selected_mask is None or gt_mask is None:
            raise ValueError(
                "MaskClsMeter needs both the selected and the GT mask — "
                "run the task with load_masks=True (consumes_masks in the registry)."
            )
        sel = selected_mask.astype(bool)
        gtm = gt_mask.astype(bool)
        inter = int(np.logical_and(sel, gtm).sum())
        union = int(np.logical_or(sel, gtm).sum())
        self.iou_sum += (inter / union) if union else 0.0
        self.inter_sum += inter
        self.union_sum += union

    def compute(self) -> dict[str, float]:
        n = max(1, self.n)
        return {
            "top1": self.topk_hits[1] / n,
            "top5": self.topk_hits[5] / n,
            "top10": self.topk_hits[10] / n,
            "mIoU": self.iou_sum / n,
            "oIoU": (self.inter_sum / self.union_sum) if self.union_sum else 0.0,
            "n_expressions": float(self.n),
            "avg_candidates": float(np.mean(self.cand_sizes)) if self.cand_sizes else 0.0,
        }
