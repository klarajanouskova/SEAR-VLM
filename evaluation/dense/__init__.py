"""Dense / region / OWL evaluation of frozen SigLIP2 checkpoints.

The benchmark evaluates base and finetuned encoders side by side on
ground-truth annotations (SACo-Gold, COCO) across per-task subpackages, each
holding a ``runner.py`` (the eval loop) and a ``metrics.py`` (the scoring) —
except ``detection``, whose metric is the shared
:mod:`evaluation.metrics.detection` (reused by finetune validation too):

- ``region_recognition/``    — pool GT mask/box regions, rank the GT label
  against the per-image candidate set (present + hard negatives).
- ``detection/``             — OWL localization: grounding recall + COCO mAP
  via :class:`evaluation.metrics.detection.OwlEvalAccumulator` (torchmetrics).
- ``zeroshot_segmentation/`` — per-patch token↔text cosine → mask vs GT.
- ``multilabel/``            — image-level (rank- and threshold-based) and
  region-level (training ``val/mlc``-faithful) multi-label classification.
- ``detector_recognition/``  — SAM3/OWLv2 grounding used as a per-object
  recognizer, no SigLIP encoder — see :mod:`~evaluation.dense.localizers`.

Shared infrastructure at this level: :mod:`~evaluation.dense.samples` (the one
COCO/SACo-Gold GT loader), :mod:`~evaluation.dense.encoders` (the uniform
:class:`Encoder` inference surface), :mod:`~evaluation.dense.cache`,
:mod:`~evaluation.dense.results`, :mod:`~evaluation.dense.geometry`,
:mod:`~evaluation.dense.viz`, :mod:`~evaluation.dense.report`,
:mod:`~evaluation.dense.region_source` (the pluggable ``region_source`` for
GT-region tasks) and :mod:`~evaluation.dense.localizers` (the lazily-built
SAM3/OWLv2-grounding handles both of the above use).

See :mod:`evaluation.dense.config` for the dataset→task support matrix and the
benchmark config schema. Entry point: ``scripts/eval/dense_bench.py`` (Hydra).
"""
