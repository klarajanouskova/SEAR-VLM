"""Sigmoid-threshold multilabel classification metric (the ``val/mlc`` family).

Shared by finetune-side validation (the OWL task scores it over
already-encoded crop features — no second ViT pass; imported via the
:mod:`finetune.val_metrics` shim) and by the dense benchmark's region-level
multilabel task (:mod:`evaluation.dense.multilabel.region_runner`), which
reuses THIS exact function so its numbers are byte-identical to training
(same trained scaler, same calibration).

Lives task-locally under ``evaluation/dense/multilabel``: the neutral
``evaluation/metrics`` package is the config-driven torchmetrics registry
(score-matrix in, metrics out), whereas this helper also owns the scoring —
vocab building, chunked text encoding, and scaler calibration. It migrates
into the registry opportunistically (the metric-accumulation tail is the same
math as ``evaluation.metrics.multilabel.ThresholdPRF1``).

Single-process only: like the crop retrieval that produces the inputs, this
operates on the rank-local feature stack and does not gather across ranks.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import torch

logger = logging.getLogger(__name__)


@torch.no_grad()
def multilabel_classification(
    img_features: torch.Tensor,
    labels: Sequence[str],
    scaler: torch.nn.Module,
    encode_text: Callable[[Sequence[str]], torch.Tensor],
    *,
    thresholds: Sequence[float] = (0.5,),
    row_chunk: int = 1024,
    text_chunk: int = 512,
) -> dict[str, float]:
    """Multilabel classification over the in-batch label vocabulary.

    Treats every distinct crop caption in the val set as one candidate class and
    asks: for each crop, which classes does SigLIP2 fire on? A class fires when
    its calibrated confidence ``sigmoid(logit_scale * cos + logit_bias)`` clears
    the threshold — independently per class, so a crop may predict zero, one, or
    many labels (unlike top-1 retrieval, which always picks exactly one). Each
    crop's single ground-truth positive is the column of its own caption; crops
    that share a caption string share that column.

    Reported per threshold ``t`` (``@{t}`` suffix), micro-averaged over all
    (crop, class) pairs:

    * ``val/mlc_precision@t`` — fraction of fired (crop, class) pairs that are correct
    * ``val/mlc_recall@t``    — fraction of crops whose true class fired
    * ``val/mlc_f1@t``        — harmonic mean of the two
    * ``val/mlc_preds_per_img@t`` — mean number of classes fired per crop (diagnostic)

    Plus threshold-free diagnostics: ``val/mlc_pos_prob`` (mean confidence on the
    true-positive pairs), ``val/mlc_n`` (crops scored), ``val/mlc_n_labels``
    (vocabulary size).

    Args:
        img_features: ``(N, D)`` raw (pre-normalization) crop image features, as
            captured by ``inbatch_retrieval(..., return_features=True)``. The
            scaler L2-normalizes them, so passing raw features is correct.
        labels: length-``N`` per-crop caption strings, aligned with ``img_features``.
        scaler: ``ContrastiveScaler`` — supplies ``logit_scale`` / ``logit_bias``
            and the ``(rows, cols)`` logit matmul, matching train-time calibration.
        encode_text: ``list[str] -> (M, D)`` text features for a label list
            (typically the task's frozen/text-tower encoder). Called in chunks.
        thresholds: confidence cutoffs to report. Multiple are cheap (one extra
            comparison over the shared probability matrix each).
        row_chunk: crop rows scored per block, to bound the ``(rows, M)`` matrix.
        text_chunk: labels encoded per ``encode_text`` call, to bound text-tower memory.

    Returns:
        Flat ``{key: float}`` metrics dict, or ``{}`` when there is nothing to score.
    """
    n = int(img_features.shape[0]) if img_features is not None else 0
    if n == 0 or len(labels) == 0:
        logger.warning("multilabel_classification: no crop features/labels; skipping")
        return {}
    if len(labels) != n:
        raise ValueError(
            f"multilabel_classification: {len(labels)} labels for {n} crop features."
        )
    thr = sorted({float(t) for t in thresholds})
    if not thr:
        raise ValueError("multilabel_classification: thresholds is empty.")

    device = img_features.device

    # Label vocabulary: distinct captions, insertion-ordered for stability. Each
    # crop's ground-truth class is the column of its own caption string.
    label_to_col: dict[str, int] = {}
    for lab in labels:
        if lab not in label_to_col:
            label_to_col[lab] = len(label_to_col)
    vocab = list(label_to_col)
    m = len(vocab)
    gt_col = torch.tensor([label_to_col[lab] for lab in labels], device=device)

    # Text features for the whole vocabulary, encoded in chunks then normalized
    # once. The scaler re-normalizes per call, but pre-normalizing here lets us
    # reuse one txt bank across every row chunk.
    txt_parts = [encode_text(vocab[i:i + text_chunk]) for i in range(0, m, text_chunk)]
    # Force fp32 for the metric matmul: the region features may be pooled under a
    # bf16 autocast (→ bf16) while the text features are encoded outside autocast
    # (→ fp32). A mixed-dtype matmul raises; fp32 is also the right precision for
    # a numerical metric. Robust regardless of where the caller invokes this.
    txt = torch.cat(txt_parts, dim=0).to(device).float()
    txt_n = torch.nn.functional.normalize(txt, dim=-1)

    logit_scale = scaler.logit_scale
    logit_bias = scaler.logit_bias  # may be None (CLIP-style backbones)

    # Per-threshold tallies (micro): true positives and total fired pairs.
    tp = {t: 0 for t in thr}
    fired = {t: 0 for t in thr}
    pos_prob_sum = torch.zeros((), device=device, dtype=torch.float32)

    for start in range(0, n, row_chunk):
        end = min(start + row_chunk, n)
        img_n = torch.nn.functional.normalize(img_features[start:end].float(), dim=-1)
        logits = logit_scale * (img_n @ txt_n.T)
        if logit_bias is not None:
            logits = logits + logit_bias
        probs = torch.sigmoid(logits.float())            # (chunk, M)

        cols = gt_col[start:end]                          # (chunk,)
        rows = torch.arange(end - start, device=device)
        pos_mask = torch.zeros_like(probs, dtype=torch.bool)
        pos_mask[rows, cols] = True
        pos_prob_sum += probs[rows, cols].sum()

        for t in thr:
            preds = probs >= t
            fired[t] += int(preds.sum().item())
            tp[t] += int((preds & pos_mask).sum().item())

    metrics: dict[str, float] = {
        "val/mlc_n": float(n),
        "val/mlc_n_labels": float(m),
        "val/mlc_pos_prob": (pos_prob_sum / n).item(),
    }
    for t in thr:
        tag = f"{t:g}"
        precision = tp[t] / fired[t] if fired[t] else 0.0
        recall = tp[t] / n                                # one true positive per crop
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        metrics[f"val/mlc_precision@{tag}"] = precision
        metrics[f"val/mlc_recall@{tag}"] = recall
        metrics[f"val/mlc_f1@{tag}"] = f1
        metrics[f"val/mlc_preds_per_img@{tag}"] = fired[t] / n
    return metrics
