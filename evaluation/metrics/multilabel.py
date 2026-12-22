"""Multilabel classification metrics (torchmetrics ``Metric`` interface).

All metrics share one update signature::

    metric.update(scores, target)

where ``scores`` is a float ``(B, C)`` tensor of per-(image, candidate) scores
and ``target`` a bool ``(B, C)`` multi-hot of the ground truth. ``C`` may vary
between calls (ragged per-image candidate sets are fed one row at a time), so
every state is either a scalar count or a 1-D concatenation — never shaped by
``C``.

Rows with **no positive candidate** are skipped by every metric here (they
carry no supervision for ranking/threshold metrics); ``RealAccuracy`` in
``classification.py`` is the one metric that scores such rows. This matches
the earlier multilabel and ReImageNet metric implementations, whose numerics these classes are pinned to by
``tests/test_eval_metrics.py``.

Score space is whatever the caller provides (calibrated probability or raw
cosine — see ``evaluation.scoring``); thresholds are interpreted in that space.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat


def _f64(*shape: int) -> Tensor:
    return torch.zeros(shape, dtype=torch.float64)


def _validate(scores: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    if scores.ndim != 2 or target.shape != scores.shape:
        raise ValueError(
            f"expected matching (B, C) scores/target; got {tuple(scores.shape)} "
            f"and {tuple(target.shape)}"
        )
    # Keep fp32/fp64 as given; upcast half precision (bf16 autocast outputs)
    # so pooled sums/comparisons don't run at half precision.
    if not scores.is_floating_point() or scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    return scores, target.bool()


def threshold_tag(t: float) -> str:
    return f"{t:g}"


class Counts(Metric):
    """``n_images`` (rows with ≥1 positive) + ``avg_candidates`` over them."""

    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("n_images", default=_f64(), dist_reduce_fx="sum")
        self.add_state("cand_total", default=_f64(), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        n = valid.sum()
        self.n_images += n
        self.cand_total += n * scores.shape[1]

    def compute(self) -> dict[str, Tensor]:
        n = self.n_images
        avg = self.cand_total / n if n > 0 else torch.zeros_like(self.cand_total)
        return {"n_images": n, "avg_candidates": avg}


class ThresholdPRF1(Metric):
    """Micro P/R/F1 + mean fired-per-image at fixed score thresholds.

    Pools every (image, candidate) decision of the valid rows:
    ``prec@t{t}``, ``rec@t{t}``, ``f1@t{t}``, ``npred@t{t}``.
    """

    full_state_update = False

    def __init__(self, thresholds: Sequence[float], **kwargs) -> None:
        super().__init__(**kwargs)
        self.thresholds = sorted({float(t) for t in thresholds})
        if not self.thresholds:
            raise ValueError("ThresholdPRF1: thresholds is empty")
        self.add_state(
            "tp", default=_f64(len(self.thresholds)), dist_reduce_fx="sum"
        )
        self.add_state(
            "fired", default=_f64(len(self.thresholds)), dist_reduce_fx="sum"
        )
        self.add_state("pos_total", default=_f64(), dist_reduce_fx="sum")
        self.add_state("n_images", default=_f64(), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        if not bool(valid.any()):
            return
        scores, target = scores[valid], target[valid]
        self.n_images += target.shape[0]
        self.pos_total += target.sum()
        for i, t in enumerate(self.thresholds):
            pred = scores >= t
            self.fired[i] += pred.sum()
            self.tp[i] += (pred & target).sum()

    def compute(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for i, t in enumerate(self.thresholds):
            tag = threshold_tag(t)
            fired, tp = self.fired[i], self.tp[i]
            prec = tp / fired if fired > 0 else torch.zeros(())
            rec = tp / self.pos_total if self.pos_total > 0 else torch.zeros(())
            denom = prec + rec
            f1 = 2 * prec * rec / denom if denom > 0 else torch.zeros(())
            npred = fired / self.n_images if self.n_images > 0 else torch.zeros(())
            out |= {
                f"prec@t{tag}": prec,
                f"rec@t{tag}": rec,
                f"f1@t{tag}": f1,
                f"npred@t{tag}": npred,
            }
        return out


class BestF1(Metric):
    """Best micro-F1 operating point over the exact pooled PR curve.

    Keeps every (score, gt) decision of the valid rows (cat states) and sweeps
    all distinct cutoffs at ``compute``: ``best_threshold``, ``best_f1``,
    ``best_prec``, ``best_rec``, ``best_npred``.
    """

    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("scores", default=[], dist_reduce_fx="cat")
        self.add_state("gts", default=[], dist_reduce_fx="cat")
        self.add_state("n_images", default=_f64(), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        if not bool(valid.any()):
            return
        self.n_images += valid.sum()
        self.scores.append(scores[valid].reshape(-1))
        self.gts.append(target[valid].reshape(-1))

    def compute(self) -> dict[str, Tensor]:
        keys = ("best_threshold", "best_f1", "best_prec", "best_rec", "best_npred")
        if self.n_images == 0:
            return {k: torch.zeros(()) for k in keys}
        all_scores = dim_zero_cat(self.scores)
        all_gt = dim_zero_cat(self.gts)
        pos_total = all_gt.sum()
        order = torch.argsort(all_scores, descending=True, stable=True)
        g = all_gt[order].double()
        tp_cum = torch.cumsum(g, dim=0)
        i = torch.arange(1, g.numel() + 1, dtype=torch.float64, device=g.device)
        prec_c = tp_cum / i
        rec_c = (
            tp_cum / pos_total if pos_total > 0 else torch.zeros_like(tp_cum)
        )
        denom = prec_c + rec_c
        f1_c = torch.zeros_like(denom)
        nz = denom > 0
        f1_c[nz] = 2 * prec_c[nz] * rec_c[nz] / denom[nz]
        bi = int(torch.argmax(f1_c))
        return {
            "best_threshold": all_scores[order][bi],
            "best_f1": f1_c[bi],
            "best_prec": prec_c[bi],
            "best_rec": rec_c[bi],
            "best_npred": (bi + 1) / self.n_images,
        }


class TopKPrecisionRecall(Metric):
    """Mean per-image top-k precision/recall: ``prec@k{k}`` = hits/k (k is the
    denominator even when an image has fewer than k candidates, matching the
    historical metric), ``rec@k{k}`` = hits/#present."""

    full_state_update = False

    def __init__(self, ks: Sequence[int], **kwargs) -> None:
        super().__init__(**kwargs)
        self.ks = sorted({int(k) for k in ks})
        if not self.ks:
            raise ValueError("TopKPrecisionRecall: ks is empty")
        self.add_state("prec_sum", default=_f64(len(self.ks)), dist_reduce_fx="sum")
        self.add_state("rec_sum", default=_f64(len(self.ks)), dist_reduce_fx="sum")
        self.add_state("n_images", default=_f64(), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        if not bool(valid.any()):
            return
        scores, target = scores[valid], target[valid]
        n_pos = target.sum(dim=1).double()
        self.n_images += target.shape[0]
        c = scores.shape[1]
        for i, k in enumerate(self.ks):
            top = torch.topk(scores, min(k, c), dim=1).indices
            hits = target.gather(1, top).sum(dim=1).double()
            self.prec_sum[i] += (hits / k).sum()
            self.rec_sum[i] += (hits / n_pos).sum()

    def compute(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for i, k in enumerate(self.ks):
            if self.n_images > 0:
                out[f"prec@k{k}"] = self.prec_sum[i] / self.n_images
                out[f"rec@k{k}"] = self.rec_sum[i] / self.n_images
            else:
                out[f"prec@k{k}"] = torch.zeros(())
                out[f"rec@k{k}"] = torch.zeros(())
        return out


class ImageMAP(Metric):
    """Mean per-image average precision (``image_mAP``), threshold-free.

    AP is computed in float64 (standard rank-based AP; equivalent to
    torchmetrics' ``binary_average_precision``, done manually to stay
    bit-compatible with the historical float64 numpy implementation).
    """

    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("ap_sum", default=_f64(), dist_reduce_fx="sum")
        self.add_state("n_images", default=_f64(), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        if not bool(valid.any()):
            return
        scores, target = scores[valid], target[valid]
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        lab = target.gather(1, order).double()          # (B, C) hits in rank order
        tp_cum = torch.cumsum(lab, dim=1)
        ranks = torch.arange(1, lab.shape[1] + 1, dtype=torch.float64, device=lab.device)
        ap = ((tp_cum / ranks) * lab).sum(dim=1) / lab.sum(dim=1)
        self.ap_sum += ap.sum()
        self.n_images += lab.shape[0]

    def compute(self) -> dict[str, Tensor]:
        if self.n_images == 0:
            return {"image_mAP": torch.zeros(())}
        return {"image_mAP": self.ap_sum / self.n_images}


class TopScoreStats(Metric):
    """Distribution of the per-image top score: percentiles p10..p90 +
    mean/min/max (diagnoses why threshold firing is low)."""

    _QUANTILES = ((0.10, "p10"), (0.25, "p25"), (0.50, "p50"), (0.75, "p75"), (0.90, "p90"))
    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("top_scores", default=[], dist_reduce_fx="cat")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        valid = target.any(dim=1)
        if not bool(valid.any()):
            return
        self.top_scores.append(scores[valid].max(dim=1).values)

    def compute(self) -> dict[str, Tensor]:
        names = [f"top_score_{n}" for _, n in self._QUANTILES]
        names += ["top_score_mean", "top_score_min", "top_score_max"]
        if isinstance(self.top_scores, list) and not self.top_scores:
            return {k: torch.zeros(()) for k in names}
        ts = dim_zero_cat(self.top_scores).double()
        out = {
            f"top_score_{name}": torch.quantile(ts, q) for q, name in self._QUANTILES
        }
        out |= {
            "top_score_mean": ts.mean(),
            "top_score_min": ts.min(),
            "top_score_max": ts.max(),
        }
        return out
