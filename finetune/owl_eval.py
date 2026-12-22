"""Backward-compat shim — the OWL detection metric moved to a shared home.

:class:`OwlEvalAccumulator` (grounding recall + COCO mAP) is a metric used by
both finetune validation and the frozen dense benchmark, so it now lives in the
neutral :mod:`evaluation.metrics.detection`. Re-exported here so existing
importers (finetune tasks, tests) keep working; new code should import from
``evaluation.metrics.detection``.
"""
from evaluation.metrics.detection import OwlEvalAccumulator  # noqa: F401

__all__ = ["OwlEvalAccumulator"]
