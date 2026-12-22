"""Finetune-side validation metrics.

The sigmoid-threshold multilabel ``val/mlc`` metric lives in
:mod:`evaluation.dense.multilabel.mlc` — the dense benchmark's region-level
task reuses it verbatim so its numbers stay byte-identical to training. It is
re-exported here so the existing task importers/tests keep working; add
finetune-only validation metrics in this module.
"""
from evaluation.dense.multilabel.mlc import multilabel_classification  # noqa: F401

__all__ = ["multilabel_classification"]
