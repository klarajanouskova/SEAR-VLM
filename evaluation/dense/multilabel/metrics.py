"""Whole-image multilabel classification metrics.

Each image yields a candidate set (COCO: the 80 categories; SACo-Gold: the
image's present + hard-negative phrases) and a multi-hot ground truth over it.
A per-(image, label) score ranks/decides the labels. The reported families:

* **Above-threshold** — predict every label with ``score >= t``. Micro-averaged
  over all (image, label) decisions: ``prec@t{t}`` / ``rec@t{t}`` / ``f1@t{t}``
  (+ ``npred@t{t}`` = mean predicted labels per image).
* **Best operating point** — the threshold that maximizes micro-F1 over the full
  score range (exact PR-curve sweep, not the reporting grid): ``best_threshold``,
  ``best_f1``, ``best_prec``, ``best_rec``, ``best_npred``.
* **Top-k** — predict the ``k`` highest-scoring labels: ``prec@k{k}`` = hits/``k``,
  ``rec@k{k}`` = hits/#present.
* **Top-score distribution** — per image, the single highest score; its
  percentiles ``top_score_p{10,25,50,75,90}`` + mean/min/max. Diagnoses *why*
  firing is low: if the median top score sits well below a threshold, almost
  nothing fires there.
* ``image_mAP`` — mean per-image average precision (threshold-free summary).

The score is whatever the caller provides (see ``runner.py``): the calibrated
SigLIP probability ``sigmoid(logit_scale*cos + logit_bias)`` when available
(thresholds are probabilities), else raw cosine.

Implementation policy (repo rule: official metric implementations where they
fit): the rank metrics (per-image AP, top-k precision/recall) are torchmetrics
retrieval functionals — each image is one retrieval query over its candidate
set. The micro above-threshold counts and the best-F1 operating point stay
in-repo: torchmetrics' PR curve auto-applies sigmoid to scores outside
``[0, 1]``, which would silently remap raw-cosine thresholds (the CLIP path)
into probability space — the reported ``best_threshold`` must stay in the
caller's score space.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torchmetrics.functional.retrieval import (
    retrieval_average_precision,
    retrieval_precision,
    retrieval_recall,
)


def _as_positive_ranks(scores) -> torch.Tensor:
    """Rank-preserving shift of scores into ``(0, ∞)`` for torchmetrics.

    The torchmetrics retrieval functionals treat ``preds <= 0`` as "not
    retrieved" and silently drop those targets — with raw-cosine scores (the
    CLIP path, often negative) that would discard positives and inflate every
    rank metric. All three metrics used here are rank-based, so a monotonic
    shift changes nothing except sidestepping that mask.
    """
    t = torch.as_tensor(np.asarray(scores), dtype=torch.float64)
    return t - t.min() + 1.0


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Per-image average precision: positives ranked against everything else.

    torchmetrics ``retrieval_average_precision`` (the image is one retrieval
    query over its candidate set). Returns ``None`` when the image has no
    positive (nothing to average). Tie-breaking among equal scores follows
    torch's sort (the previous NumPy implementation broke ties arbitrarily
    too — only tied-score orderings can differ); values are float32-precise.
    """
    labels = np.asarray(labels)
    if int(labels.sum()) == 0:
        return None
    return float(retrieval_average_precision(
        _as_positive_ranks(scores), torch.as_tensor(labels).bool(),
    ))


def _empty(thr: list[float], ks: list[int]) -> dict[str, float]:
    out: dict[str, float] = {"image_mAP": 0.0, "n_images": 0.0, "avg_candidates": 0.0}
    for t in thr:
        tag = f"{t:g}"
        out |= {f"prec@t{tag}": 0.0, f"rec@t{tag}": 0.0, f"f1@t{tag}": 0.0, f"npred@t{tag}": 0.0}
    out |= {"best_threshold": 0.0, "best_f1": 0.0, "best_prec": 0.0, "best_rec": 0.0, "best_npred": 0.0}
    for k in ks:
        out |= {f"prec@k{k}": 0.0, f"rec@k{k}": 0.0}
    for name in ("p10", "p25", "p50", "p75", "p90", "mean", "min", "max"):
        out[f"top_score_{name}"] = 0.0
    return out


def multilabel_metrics(
    per_image: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    thresholds: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    top_ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Above-threshold + best-operating-point + top-k metrics over images.

    Args:
        per_image: one ``(scores, gt)`` pair per image — ``scores`` the
            per-candidate score, ``gt`` the aligned multi-hot (1 = present).
            Images with no positive are skipped.
        thresholds: score cutoffs for the above-threshold metrics.
        top_ks: k values for the top-k metrics.

    Returns:
        Flat ``{metric: float}`` dict (see module docstring).
    """
    thr = sorted({float(t) for t in thresholds})
    ks = sorted({int(k) for k in top_ks})

    valid: list[tuple[np.ndarray, np.ndarray]] = []
    for scores, gt in per_image:
        scores = np.asarray(scores, dtype=np.float64).ravel()
        gt = np.asarray(gt).ravel().astype(bool)
        if int(gt.sum()) == 0:
            continue
        valid.append((scores, gt))
    n = len(valid)
    if n == 0:
        return _empty(thr, ks)

    aps: list[float] = []
    cand_sizes: list[int] = []
    top_scores: list[float] = []
    prec_k = {k: [] for k in ks}
    rec_k = {k: [] for k in ks}
    for scores, gt in valid:
        cand_sizes.append(int(scores.shape[0]))
        top_scores.append(float(scores.max()))
        ap = average_precision(scores, gt.astype(np.float64))
        if ap is not None:
            aps.append(ap)
        scores_t = _as_positive_ranks(scores)
        gt_t = torch.as_tensor(gt)
        for k in ks:
            prec_k[k].append(float(retrieval_precision(scores_t, gt_t, top_k=k)))
            rec_k[k].append(float(retrieval_recall(scores_t, gt_t, top_k=k)))

    # Micro pools across all (image, label) decisions.
    all_scores = np.concatenate([s for s, _ in valid])
    all_gt = np.concatenate([g for _, g in valid])
    pos_total = int(all_gt.sum())

    out: dict[str, float] = {
        "image_mAP": float(np.mean(aps)) if aps else 0.0,
        "n_images": float(n),
        "avg_candidates": float(np.mean(cand_sizes)),
    }
    for t in thr:
        tag = f"{t:g}"
        pred = all_scores >= t
        fired = int(pred.sum())
        tp = int((pred & all_gt).sum())
        prec = tp / fired if fired else 0.0
        rec = tp / pos_total if pos_total else 0.0
        out[f"prec@t{tag}"] = prec
        out[f"rec@t{tag}"] = rec
        out[f"f1@t{tag}"] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[f"npred@t{tag}"] = fired / n

    # Best operating point: exact micro-F1 over the PR curve (each distinct score
    # is a candidate cutoff; predicting the top-i highest-scoring pairs).
    order = np.argsort(-all_scores)
    g = all_gt[order]
    tp_cum = np.cumsum(g)
    i = np.arange(1, g.size + 1)
    prec_c = tp_cum / i
    rec_c = tp_cum / pos_total if pos_total else np.zeros_like(tp_cum, dtype=float)
    denom = prec_c + rec_c
    f1_c = np.zeros_like(denom, dtype=float)
    nz = denom > 0
    f1_c[nz] = 2 * prec_c[nz] * rec_c[nz] / denom[nz]
    bi = int(np.argmax(f1_c))
    out["best_threshold"] = float(all_scores[order][bi])
    out["best_f1"] = float(f1_c[bi])
    out["best_prec"] = float(prec_c[bi])
    out["best_rec"] = float(rec_c[bi])
    out["best_npred"] = (bi + 1) / n

    for k in ks:
        out[f"prec@k{k}"] = float(np.mean(prec_k[k]))
        out[f"rec@k{k}"] = float(np.mean(rec_k[k]))

    ts = np.asarray(top_scores)
    for q, name in [(10, "p10"), (25, "p25"), (50, "p50"), (75, "p75"), (90, "p90")]:
        out[f"top_score_{name}"] = float(np.percentile(ts, q))
    out["top_score_mean"] = float(ts.mean())
    out["top_score_min"] = float(ts.min())
    out["top_score_max"] = float(ts.max())
    return out
