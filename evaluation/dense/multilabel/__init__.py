"""Multi-label classification eval — image-level and region-level.

Image-level comes in two flavours sharing :mod:`~evaluation.dense.multilabel.metrics`:

- :func:`~evaluation.dense.multilabel.runner.evaluate_dataset` — threshold +
  rank metrics over any ``BaseVLM``-like model.
- :func:`~evaluation.dense.multilabel.runner.task_multilabel` — rank-based
  metrics over the dense-bench :class:`~evaluation.dense.encoders.Encoder`
  columns (part of ``dense_bench``).

Region-level (:mod:`~evaluation.dense.multilabel.region_runner`) mirrors the
training ``val/mlc`` metric exactly — the shared function itself lives in
:mod:`~evaluation.dense.multilabel.mlc`. See ``README.md`` for the metric
design.
"""

from evaluation.dense.multilabel.metrics import average_precision, multilabel_metrics
from evaluation.dense.multilabel.mlc import multilabel_classification
from evaluation.dense.multilabel.region_runner import task_region_multilabel
from evaluation.dense.multilabel.runner import build_vlm, evaluate_dataset, task_multilabel

__all__ = [
    "average_precision",
    "multilabel_classification",
    "multilabel_metrics",
    "evaluate_dataset",
    "build_vlm",
    "task_multilabel",
    "task_region_multilabel",
]
