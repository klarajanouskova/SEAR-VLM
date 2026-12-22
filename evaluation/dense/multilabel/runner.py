"""Encode → score → aggregate for whole-image multilabel classification.

Two image-level runners share this module and ``metrics.py``:

- :func:`evaluate_dataset` — backbone-agnostic: takes any object exposing the
  :class:`~models.base_vlm.BaseVLM` interface (``encode_image(PIL) -> (D,)``
  and ``encode_text(str) -> (D,)``) and reports above-threshold + top-k
  metrics. The ``multilabel_bench`` path.
- :func:`task_multilabel` — the dense-bench task: rank-based per-image metrics
  over the benchmark's :class:`~evaluation.dense.encoders.Encoder` columns.

Score space (``evaluate_dataset``): when the backbone exposes
``logit_calibration() -> (scale, bias)`` (SigLIP), the per-label score is the
calibrated probability ``sigmoid(scale*cos + bias)`` — so thresholds are genuine
probabilities and the above-threshold metrics mean "fired the label". Backbones
without a bias term (CLIP) fall back to raw cosine (thresholds are cosine);
top-k / mAP are rank-based and unaffected. Each result carries ``score_space``
so the table is honest about which applies.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
import torch

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, global_candidate_bank
from evaluation.dense.multilabel.metrics import average_precision, multilabel_metrics
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample

logger = logging.getLogger(__name__)


def _l2(x: torch.Tensor) -> torch.Tensor:
    """Flatten to ``(D,)``, cast fp32, L2-normalize."""
    return torch.nn.functional.normalize(x.reshape(-1).float(), dim=-1)


class _TextBank:
    """Cache L2-normalized text embeddings by label so each is encoded once.

    Each label is wrapped in ``prompt_template`` before encoding (e.g.
    ``"This is a photo of {}."``). The template matters: SigLIP/CLIP are
    calibrated for prompted text, so feeding bare nouns lowers cosines and — for
    SigLIP — pushes the calibrated probability far below the firing point, which
    is what made the above-threshold metrics collapse. Cache key is the raw
    label; the templated string is what gets encoded.
    """

    def __init__(self, encode_text: Callable[[str], torch.Tensor], prompt_template: str = "{}"):
        self._encode = encode_text
        self._template = prompt_template
        self._cache: dict[str, torch.Tensor] = {}

    def get(self, labels: Sequence[str]) -> torch.Tensor:
        for lab in labels:
            if lab not in self._cache:
                self._cache[lab] = _l2(self._encode(self._template.format(lab))).cpu()
        return torch.stack([self._cache[lab] for lab in labels], dim=0)  # (C, D)


def _calibration(model) -> tuple[float, float] | None:
    """``(scale, bias)`` if the backbone exposes a full sigmoid calibration
    (SigLIP), else ``None`` (CLIP / no bias) -> caller thresholds on cosine."""
    fn = getattr(model, "logit_calibration", None)
    if fn is None:
        return None
    try:
        scale, bias = fn()
    except NotImplementedError:
        return None
    if bias is None:
        return None
    return float(scale), float(bias)


@torch.no_grad()
def evaluate_dataset(
    model,
    samples: Sequence[EvalSample],
    global_vocab: Sequence[str],
    *,
    thresholds: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    top_ks: Sequence[int] = (1, 3, 5, 10),
    prompt_template: str = "This is a photo of {}.",
) -> dict[str, float | str]:
    """Whole-image multilabel metrics for one ``(model, dataset)``.

    For each image: encode it, score every candidate label (each wrapped in
    ``prompt_template``), and compare to the multi-hot ground truth. Images with
    no in-vocabulary positive are skipped. Returns the metrics dict (see
    :func:`~evaluation.dense.multilabel.metrics.multilabel_metrics`) plus
    ``score_space`` ("prob" or "cosine").
    """
    bank = _TextBank(model.encode_text, prompt_template)
    calib = _calibration(model)
    score_space = "prob" if calib is not None else "cosine"

    per_image: list[tuple[np.ndarray, np.ndarray]] = []
    for s in samples:
        # allow_positive_only: with neither negatives nor a global vocab
        # (e.g. saco_max_negatives=0), ranking positives-vs-positives is still
        # meaningful here — better than silently dropping the image.
        cand = s.candidate_labels(list(global_vocab), allow_positive_only=True)
        cidx = {c: i for i, c in enumerate(cand)}
        pos = [cidx[lab] for lab in s.positive_labels if lab in cidx]
        if not pos:
            continue
        img = _l2(model.encode_image(s.load_image())).cpu()   # (D,)
        txt = bank.get(cand)                                   # (C, D)
        cos = (txt @ img).numpy()                              # (C,) cosine
        if calib is not None:
            scale, bias = calib
            scores = 1.0 / (1.0 + np.exp(-(scale * cos + bias)))  # calibrated prob
        else:
            scores = cos
        gt = np.zeros(len(cand), dtype=np.float32)
        gt[pos] = 1.0
        per_image.append((scores, gt))

    if not per_image:
        # All-zero metrics from a silently empty eval read as a (plausibly bad)
        # model. The usual cause is a vocab/label mismatch — SigLIP text is
        # case-sensitive, so a differently-cased vocab scores nothing.
        raise ValueError(
            "evaluate_dataset: no scorable images — no sample had an "
            "in-vocabulary positive. Check the vocabulary casing/prompt "
            f"against the dataset labels (vocab size {len(global_vocab)}, "
            f"{len(samples)} samples)."
        )
    metrics: dict[str, float | str] = multilabel_metrics(
        per_image, thresholds=thresholds, top_ks=top_ks
    )
    metrics["score_space"] = score_space
    return metrics


def build_vlm(cfg, backbone: str, *, torch_dtype=None):
    """Build a :class:`~models.base_vlm.BaseVLM` from a backbone name via the
    model factory.

    ``torch_dtype`` (e.g. ``torch.bfloat16``) is forwarded so a bf16 preload
    actually materializes the weights in bf16 — important for larger backbones
    (e.g. siglip2-so400m) that would OOM in fp32.
    """
    from models import load_model

    return load_model(backbone, cfg=cfg, torch_dtype=torch_dtype)


# ---------------------------------------------------------------------------
# Dense-bench task: image-level multilabel over Encoder columns (rank-based)
# ---------------------------------------------------------------------------

def task_multilabel(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    viz_examples: int = 4,
) -> TaskResult:
    """True image-level multi-label: predict the SET of present concepts from the
    GLOBAL image embedding, scored against the per-image candidate set (COCO: the
    80 categories; SACo-Gold: present + hard-negative phrases, so the hard
    negatives become image-level false positives).

    Rank-based, calibration-free per-image metrics (averaged): per-image AP
    (positives ranked above the rest), R-precision (predict the top-k with
    k=#present — precision and recall coincide there, so it is one number, not
    three), and top-1-in-GT. Uses :meth:`Encoder.global_image_features`
    (resolution-safe, so hires encoders work).
    """
    metrics: dict[str, dict[str, float]] = {}
    preds: dict[str, dict] = {}

    # Scorability depends only on GT ∩ candidates, not on the encoder, so it is a
    # property of the dataset entry — check it once, up front. `evaluate_dataset`
    # raises on this (see its ValueError); the bench path must not, or one bad
    # dataset entry kills the whole encoder × dataset matrix. But an all-zero row
    # reads as "the model scores 0" rather than "nothing was scored", so say so
    # loudly and carry the flag into the report.
    n_scorable = sum(
        1 for s in samples
        if set(s.positive_labels) & set(s.candidate_labels(global_vocab))
    )
    if n_scorable == 0:
        logger.warning(
            "task_multilabel[%s]: NO SCORABLE IMAGES — no sample has an in-vocabulary "
            "positive, so every column reports 0.0 over 0 images. Usual cause is a "
            "vocab/label mismatch (SigLIP text is case-sensitive). vocab size %d, %d samples.",
            dataset_label, len(global_vocab), len(samples),
        )

    for enc in encoders:
        emb = cache.text_embedder(enc)
        emb.warm([c for s in samples for c in s.candidate_labels(global_vocab)])
        global_cand = global_candidate_bank(global_vocab, emb)
        aps, rprec, top1, cand_sizes = [], [], [], []
        preds[enc.name] = {}
        for s in samples:
            if s.negative_labels or global_cand is None:
                cand = s.candidate_labels(global_vocab)
                cidx = {c: i for i, c in enumerate(cand)}
                txt = emb(cand)
            else:
                cand, cidx, txt = global_cand
            pos = {cidx[l] for l in s.positive_labels if l in cidx}
            if not pos:
                continue
            feat = enc.global_from_tokens(cache.tokens(enc, s))  # (1, D), pooled from cached tokens
            scores = enc.score(feat, txt)[0].detach().cpu().numpy()  # (C,)
            gt = np.zeros(len(cand), dtype=np.float32)
            for i in pos:
                gt[i] = 1.0
            order = np.argsort(-scores)
            ap = average_precision(scores, gt)
            if ap is not None:
                aps.append(ap)
            # R-precision: predict the top-k highest-scoring labels with k=#present.
            # precision (tp/k) == recall (tp/#present) == F1 there, so report ONE
            # number rather than three identical columns.
            k = len(pos)
            tp = len(set(int(i) for i in order[:k]) & pos)
            rprec.append(tp / k)
            top1.append(1.0 if int(order[0]) in pos else 0.0)
            cand_sizes.append(len(cand))
            preds[enc.name][s.uid] = [cand[int(i)] for i in order[:5]]

        metrics[enc.name] = {
            "image_mAP": float(np.mean(aps)) if aps else 0.0,
            "r_precision": float(np.mean(rprec)) if rprec else 0.0,
            "top1_in_gt": float(np.mean(top1)) if top1 else 0.0,
            "avg_candidates": float(np.mean(cand_sizes)) if cand_sizes else 0.0,
            "n_images": float(len(rprec)),
        }

    viz_items: list[VizItem] = []
    for s in samples[:viz_examples]:
        lines = [f"<b>GT present</b>: {', '.join(s.positive_labels)}"]
        if s.negative_labels:
            lines.append(f"<i>hard negatives</i>: {', '.join(s.negative_labels[:8])}…")
        for enc in encoders:
            lines.append(f"<b>{enc.name}</b> top-5: {', '.join(preds[enc.name].get(s.uid, []))}")
        viz_items.append(VizItem(title=f"image {s.image_id}", caption="<br>".join(lines),
                                 panels=[("image", viz.plain(cache.image(s)))]))

    flag = (
        "⚠ NO SCORABLE IMAGES: no sample had an in-vocabulary positive, so every number below is "
        "0.0 over 0 images — this measures nothing, it is not a model result. Check the vocabulary "
        "casing/prompt against the dataset labels. "
        if n_scorable == 0 else ""
    )
    note = (
        flag +
        "TRUE image-level multi-label: the GLOBAL image embedding is scored against the per-image "
        "candidate set (COCO: 80 categories; SACo-Gold: present + hard-negative phrases). Per-image "
        "AP (positives ranked above the rest incl. hard negatives), R-precision (top-k with k=#present, "
        "where precision=recall), top-1-in-GT — all rank-based (SigLIP's negative bias makes fixed "
        "thresholds meaningless). "
        "This is where base's strong global embedding shows; the region-finetunes trade it for region skill."
    )
    return TaskResult("multilabel", dataset_label, metrics, note, viz_items)
