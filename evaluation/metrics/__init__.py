"""Single home for evaluation metric logic.

Every metric follows the torchmetrics ``Metric`` interface
(``update``/``compute``/``reset``; states registered via ``add_state`` so DDP
reduction works out of the box). torchmetrics library classes are used
directly where they fit; ragged-multilabel metrics are custom because
torchmetrics' multilabel classes need a fixed ``num_labels`` per instance.

Metrics are built from config specs::

    metrics = build_metrics(
        [{"name": "threshold_prf1", "thresholds": [0.3, 0.5]},
         {"name": "real_accuracy"}],
    )
    for batch in loader:
        for m in metrics.values():
            m.update(scores, target)
    results = compute_all(metrics)   # flat {key: float}

To add a metric: implement a ``Metric`` subclass whose ``compute`` returns a
``{key: Tensor}`` dict, then register a builder in ``METRICS``.

:mod:`evaluation.metrics.detection` additionally holds
:class:`~evaluation.metrics.detection.OwlEvalAccumulator` (open-vocab detection
grounding recall@k + pinned-pycocotools COCO mAP), shared by finetune-side OWL
validation and the dense detection benchmark. It is a plain accumulator with a
detection-specific update signature, so it is not registered in ``METRICS``
(whose builders return score-matrix ``Metric`` objects); import it from the
submodule directly — that also keeps ``pycocotools`` off this package's import
path.

Second tier (deliberate): the per-task meters under ``evaluation/dense/`` (e.g.
``region_recognition.metrics.RegionRecognitionMeter``,
``visual_genome.metrics.AttributeMeter`` / ``CaptionRetrievalMeter``) are plain
per-image classes, NOT ``Metric`` subclasses. That is by design, not drift: each
image carries a *variable* candidate set, which torchmetrics' fixed-``num``
top-k/accuracy classes cannot express, and the dense benchmark is single-process
(the probe replicates across ranks — see :mod:`finetune.dense_val`), so the
``add_state`` DDP reduction those classes buy is not needed. The rule: score-matrix
metrics with a fixed candidate axis live here as ``Metric`` subclasses; per-image
variable-candidate meters live beside their dense task.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torchmetrics import Metric

from evaluation.metrics.classification import RealAccuracy, topk_accuracy_collection
from evaluation.metrics.multilabel import (
    BestF1,
    Counts,
    ImageMAP,
    ThresholdPRF1,
    TopKPrecisionRecall,
    TopScoreStats,
)

__all__ = [
    "METRICS",
    "MULTILABEL_DEFAULT_SPECS",
    "BestF1",
    "Counts",
    "ImageMAP",
    "RealAccuracy",
    "ThresholdPRF1",
    "TopKPrecisionRecall",
    "TopScoreStats",
    "build_metrics",
    "compute_all",
    "topk_accuracy_collection",
    "update_all",
]


def _require(spec: Mapping, key: str) -> object:
    if key not in spec:
        raise ValueError(f"metric spec {dict(spec)!r} is missing required key {key!r}")
    return spec[key]


# Builders: (spec, context) -> Metric, or {name: Metric} when one spec fans
# out to several. ``context`` carries runtime values a metric needs but a
# config file can't know (num_classes).
METRICS: dict[str, object] = {
    "counts": lambda spec, ctx: Counts(),
    "threshold_prf1": lambda spec, ctx: ThresholdPRF1(_require(spec, "thresholds")),
    "best_f1": lambda spec, ctx: BestF1(),
    "topk_prf": lambda spec, ctx: TopKPrecisionRecall(_require(spec, "ks")),
    "image_map": lambda spec, ctx: ImageMAP(),
    "top_score_stats": lambda spec, ctx: TopScoreStats(),
    "real_accuracy": lambda spec, ctx: RealAccuracy(),
    "accuracy": lambda spec, ctx: topk_accuracy_collection(
        num_classes=ctx["num_classes"], ks=_require(spec, "ks")
    ),
}

# The standard whole-image multilabel bundle (key set matches the earlier
# multilabel-metrics output; training-side
# ``val/mlc_*`` keys depend on it).
MULTILABEL_DEFAULT_SPECS: tuple[dict, ...] = (
    {"name": "counts"},
    {"name": "threshold_prf1", "thresholds": (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)},
    {"name": "best_f1"},
    {"name": "topk_prf", "ks": (1, 3, 5, 10)},
    {"name": "image_map"},
    {"name": "top_score_stats"},
)


def build_metrics(
    specs: Sequence[Mapping], **context
) -> dict[str, Metric]:
    """Instantiate metrics from config specs (fail-fast on unknown names).

    A builder may return a single ``Metric`` (registered under the spec name)
    or a ``{name: Metric}`` dict when one spec fans out to several metrics.

    All metrics are made **rank-local** (``sync_on_compute=False``): both
    consumers score complete, unsharded data on every process — the offline
    runner is single-process and the training-validation contract is "every
    rank holds the full val carve" — so torchmetrics' compute-time cross-rank
    sync would double-count (and NCCL cannot gather the CPU states anyway).
    """
    out: dict[str, Metric] = {}
    for spec in specs:
        name = _require(spec, "name")
        if name not in METRICS:
            raise ValueError(
                f"unknown metric {name!r}; available: {sorted(METRICS)}"
            )
        built = METRICS[name](spec, context)
        if isinstance(built, Metric):
            built = {name: built}
        for key, metric in built.items():
            if key in out:
                raise ValueError(f"duplicate metric name {key!r} in specs")
            for sub in metric.modules():
                if isinstance(sub, Metric):
                    sub.sync_on_compute = False
            out[key] = metric
    return out


def update_all(metrics: Mapping[str, Metric], scores: torch.Tensor, target: torch.Tensor) -> None:
    """Update every metric with one batch, on CPU.

    Metric states live on CPU (float64 counts; ``BestF1``/``TopScoreStats``
    keep score dumps) — moving the batch here instead of the states keeps
    GPU memory flat and avoids device-mismatch errors, at the cost of one
    small (B, C) transfer per batch.
    """
    scores = scores.detach().cpu()
    target = target.detach().cpu()
    for metric in metrics.values():
        metric.update(scores, target)


def compute_all(metrics: Mapping[str, Metric]) -> dict[str, float]:
    """Compute every metric and merge into one flat ``{key: float}`` dict."""
    out: dict[str, float] = {}
    for name, metric in metrics.items():
        computed = metric.compute()
        if not isinstance(computed, Mapping):
            raise TypeError(
                f"metric {name!r} compute() must return a {{key: Tensor}} "
                f"mapping; got {type(computed).__name__}"
            )
        for key, value in computed.items():
            if key in out:
                raise ValueError(f"duplicate metric key {key!r} across metrics")
            out[key] = float(value)
    return out
