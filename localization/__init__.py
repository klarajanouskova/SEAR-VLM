"""SAM-based refinement of LLM-predicted boxes into instance masks.

Public surface:

* :mod:`localization.sam3`     — SAM3 backend (load + prompted inference).
* :mod:`localization.refine`   — backbone-agnostic scoring / selection, the
  per-image cache API (:func:`~localization.refine.localize_from_cache`) and the
  live demo wrappers (:func:`~localization.refine.localize_object`).
* :mod:`localization.schema`   — the typed, serializable artifact
  (:class:`~localization.schema.RefinedImage`).
* :mod:`localization.store`    — read/write the parallel refinement tree.
* :mod:`localization.mask_codec` — COCO-RLE mask (de)serialization.

Datasets load a batch-exported refinement tree via :class:`datasets.refinement.RefinementSource`.
"""
from localization.refine import (
    Candidate,
    LocalizationResult,
    RefineConfig,
    boxes_iou,
    build_prompts,
    localize,
    localize_from_cache,
    localize_object,
    localize_object_box,
    make_image_segment_provider,
    refine_image,
    mask_iou,
    prompts_for,
    union_box,
)
from localization.schema import RefinedImage, RefinedInstance, RefinedObject

__all__ = [
    "Candidate",
    "LocalizationResult",
    "RefineConfig",
    "RefinedImage",
    "RefinedInstance",
    "RefinedObject",
    "boxes_iou",
    "build_prompts",
    "localize",
    "localize_from_cache",
    "localize_object",
    "localize_object_box",
    "make_image_segment_provider",
    "mask_iou",
    "prompts_for",
    "refine_image",
    "union_box",
]
