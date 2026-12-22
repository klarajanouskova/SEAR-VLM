"""Task registry for the evaluation runner.

Adding a task kind = one ``EvalTask`` subclass + one entry here + one
``conf/eval/task/<name>.yaml`` (default metric specs). The dense region-level
tasks (``region_recognition``, ``detection``, ``zeroshot_segmentation``,
``region_multilabel``) are thin adapters over ``evaluation/dense/<task>/``
(see :mod:`evaluation.tasks.dense`) — one model per run; the multi-column
``dense_bench`` entry point remains for the interactive HTML report. Still
planned: ``retrieval`` (caption datasets → recall@k). Note: ``hierarchy``
here is the per-level zero-shot eval over hierarchical datasets (ImageNet-F /
WordNet levels / BREEDS); the crop-based WordNet *probe* stays a standalone
runner (``evaluation/hierarchy/``) — its crop-loader input doesn't fit this
mold.
"""
from __future__ import annotations

from evaluation.tasks.base import EvalTask
from evaluation.tasks.classification import ClassificationEval
from evaluation.tasks.dense import (
    DetectionEval,
    MaskedClassificationEval,
    RegionMultilabelEval,
    RegionRecognitionEval,
    ZeroshotSegmentationEval,
)
from evaluation.tasks.hierarchy import HierarchyEval
from evaluation.tasks.multilabel import MultilabelEval
from evaluation.tasks.retrieval import RetrievalEval

TASKS: dict[str, type[EvalTask]] = {
    ClassificationEval.name: ClassificationEval,
    MultilabelEval.name: MultilabelEval,
    HierarchyEval.name: HierarchyEval,
    RegionRecognitionEval.name: RegionRecognitionEval,
    DetectionEval.name: DetectionEval,
    ZeroshotSegmentationEval.name: ZeroshotSegmentationEval,
    RegionMultilabelEval.name: RegionMultilabelEval,
    MaskedClassificationEval.name: MaskedClassificationEval,
    RetrievalEval.name: RetrievalEval,
}

__all__ = [
    "TASKS",
    "EvalTask",
    "ClassificationEval",
    "DetectionEval",
    "HierarchyEval",
    "MaskedClassificationEval",
    "MultilabelEval",
    "RegionMultilabelEval",
    "RegionRecognitionEval",
    "RetrievalEval",
    "ZeroshotSegmentationEval",
]
