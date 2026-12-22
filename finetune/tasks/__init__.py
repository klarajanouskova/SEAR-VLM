"""Training tasks — the paradigm-specific seam of the finetune loop.

A :class:`TrainingTask` is a single ``nn.Module`` that owns every trainable
submodule for one paradigm (classification, in-batch contrastive, region
contrastive, …) and exposes two methods to the loop:

- ``forward(batch) -> loss`` — one training step (forward pass + scalar loss).
- ``evaluate(loader, accelerator) -> dict`` — full validation pass, returning
  a flat ``{metric_name: value}`` dict.

The loop in :mod:`finetune.trainer` is paradigm-agnostic; adding a new
paradigm is a ~60-line task subclass plus a Hydra config block, not a new
training script.

Use :func:`build_task` to construct the task named by ``cfg.task.name``.
"""
from __future__ import annotations

from omegaconf import DictConfig

from finetune.tasks.base import TrainingTask


def build_task(cfg: DictConfig, adapter) -> TrainingTask:
    """Construct the task named by ``cfg.task.name``.

    Imports are deferred so that adding a task only adds one line here; the
    rest of the system never imports concrete task modules directly.
    """
    name = str(cfg.task.name).lower()
    if name == "classification":
        from finetune.tasks.classification import ClassificationTask
        return ClassificationTask.from_config(cfg, adapter)
    if name in ("in_batch_contrastive", "inbatch_contrastive"):
        from finetune.tasks.inbatch_contrastive import InBatchContrastiveTask
        return InBatchContrastiveTask.from_config(cfg, adapter)
    if name in ("region_contrastive", "region"):
        from finetune.tasks.region_contrastive import RegionContrastiveTask
        return RegionContrastiveTask.from_config(cfg, adapter)
    if name in ("crop_contrastive", "crop"):
        from finetune.tasks.crop_contrastive import CropContrastiveTask
        return CropContrastiveTask.from_config(cfg, adapter)
    if name in ("owl_detection", "owl", "dense_detection"):
        from finetune.tasks.owl_detection import OwlDetectionTask
        return OwlDetectionTask.from_config(cfg, adapter)
    if name in ("global_multilabel_contrastive", "global_multilabel"):
        from finetune.tasks.global_multilabel import GlobalMultilabelContrastiveTask
        return GlobalMultilabelContrastiveTask.from_config(cfg, adapter)
    raise ValueError(
        f"Unknown task '{name}'. Choose from: classification, in_batch_contrastive, "
        "region_contrastive, crop_contrastive, owl_detection, "
        "global_multilabel_contrastive."
    )


__all__ = ["TrainingTask", "build_task"]
