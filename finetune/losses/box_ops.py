"""Re-export shim — the box math lives in :mod:`util.boxes` now.

Kept so the loss/eval modules (and their tests) importing
``finetune.losses.box_ops`` keep working; new code should import
``util.boxes`` directly.
"""
from util.boxes import (  # noqa: F401
    box_cxcywh_to_xyxy,
    box_iou_cxcywh,
    box_xyxy_to_cxcywh,
    generalized_box_iou_cxcywh,
)

__all__ = [
    "box_cxcywh_to_xyxy",
    "box_xyxy_to_cxcywh",
    "generalized_box_iou_cxcywh",
    "box_iou_cxcywh",
]
