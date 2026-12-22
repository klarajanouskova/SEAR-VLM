"""The one bounding-box module: conversions, IoU/GIoU, letterbox, normalizers.

All tensor functions operate on ``(..., 4)`` boxes; coordinates are
image-normalised ``[0, 1]`` unless a function says otherwise. ``cxcywh`` is the
centre-size form the OWL box head predicts and GT targets use; ``xyxy`` is the
corner form torchvision's IoU/GIoU ops expect.

Consolidates what used to be scattered as inline re-implementations across
``finetune/losses/box_ops.py`` (now a re-export shim), ``datasets/crop_aug.py``,
``datasets/det_mosaic.py``, ``datasets/collate_owl_detection.py``,
``datasets/hierarchy_crops/sample.py`` and ``evaluation/dense/geometry.py``.

Coordinate-convention map (who speaks what):

- OWL training/eval boxes: normalised **cxcywh** (this module's tensor ops).
- GT loaders (``evaluation/dense/samples.py``): normalised **xywh** →
  :func:`xywh_norm_to_cxcywh`.
- API annotations / SAM refinements: normalised / pixel **xyxy** →
  :func:`object_norm_box`.
- PIL crops (``hierarchy_crops``): pixel **xyxy**.

The scalar, stdlib-only :func:`boxes_iou` is the single IoU shared across the
caption-grounding pipeline (box refinement in ``localization/refine.py``, report
dedup/clustering, eval matching and the grounded training loader) — one
definition so a clamping or tie-break tweak cannot silently diverge between
pipeline stages.
"""
from __future__ import annotations

import torch
from torchvision.ops import box_area, generalized_box_iou

# --------------------------------------------------------------------------- #
# Conversions
# --------------------------------------------------------------------------- #


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """``(..., 4)`` centre-size -> corner ``(x0, y0, x1, y1)``."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1
    )


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """``(..., 4)`` corner -> centre-size ``(cx, cy, w, h)``."""
    x0, y0, x1, y1 = boxes.unbind(-1)
    return torch.stack(
        [0.5 * (x0 + x1), 0.5 * (y0 + y1), (x1 - x0), (y1 - y0)], dim=-1
    )


def xywh_norm_to_cxcywh(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """``(x, y, w, h)`` (top-left) → ``(cx, cy, w, h)`` (centre), both normalised."""
    x, y, w, h = box
    return (x + 0.5 * w, y + 0.5 * h, w, h)


# --------------------------------------------------------------------------- #
# Pairwise IoU / GIoU
# --------------------------------------------------------------------------- #


def generalized_box_iou_cxcywh(a_cxcywh: torch.Tensor, b_cxcywh: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU ``(N, M)`` between two sets of cxcywh boxes.

    Degenerate boxes (``w<=0`` or ``h<=0``) would make torchvision's GIoU
    assert; the box head's sigmoid output keeps ``w, h`` in ``(0, 1)`` and GT
    boxes are filtered for positive area in the collator, so inputs here are
    well-formed. Returns values in ``[-1, 1]``.
    """
    return generalized_box_iou(
        box_cxcywh_to_xyxy(a_cxcywh), box_cxcywh_to_xyxy(b_cxcywh)
    )


def box_iou_cxcywh(a_cxcywh: torch.Tensor, b_cxcywh: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU ``(N, M)`` between two sets of cxcywh boxes (eval/metrics)."""
    a = box_cxcywh_to_xyxy(a_cxcywh)
    b = box_cxcywh_to_xyxy(b_cxcywh)
    area_a = box_area(a).unsqueeze(1)        # (N, 1)
    area_b = box_area(b).unsqueeze(0)        # (1, M)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]          # (N, M)
    union = area_a + area_b - inter
    return inter / union.clamp(min=1e-6)


# --------------------------------------------------------------------------- #
# Affine remaps (letterbox, mosaic quadrants)
# --------------------------------------------------------------------------- #


def scale_offset_cxcywh(
    boxes: torch.Tensor, sx: float, sy: float, ox: float, oy: float,
) -> torch.Tensor:
    """Map normalised cxcywh boxes into the sub-rectangle ``(ox, oy, ox+sx, oy+sy)``
    of the output frame (the letterbox content area, a mosaic quadrant, ...)."""
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([ox + cx * sx, oy + cy * sy, w * sx, h * sy], dim=-1)


def letterbox_params(width: float, height: float) -> tuple[float, float, float, float]:
    """``(sx, sy, ox, oy)`` of the centred aspect-preserving letterbox.

    The single source of the letterbox geometry: an original ``W×H`` image
    squeezed onto a square canvas occupies a centred ``(W/M)×(H/M)`` normalised
    sub-rectangle (``M = max(W, H)``). The image side
    (:class:`datasets.transforms.LetterboxSquare`) rounds these floats to
    pixels as its final step; boxes stay in exact float space, so image and
    boxes agree to sub-pixel.
    """
    m = max(float(width), float(height))
    sx, sy = float(width) / m, float(height) / m
    return sx, sy, (1.0 - sx) / 2.0, (1.0 - sy) / 2.0


def letterbox_remap_cxcywh(boxes: torch.Tensor, image_size) -> torch.Tensor:
    """Re-map cxcywh boxes (normalised to the original ``image_size`` frame)
    into the aspect-preserving letterboxed square frame."""
    w, h = float(image_size[0]), float(image_size[1])
    if max(w, h) <= 0 or boxes.numel() == 0:
        return boxes
    return scale_offset_cxcywh(boxes, *letterbox_params(w, h))


# --------------------------------------------------------------------------- #
# Object-annotation box normaliser (refined-else-annotation)
# --------------------------------------------------------------------------- #


def object_norm_box(
    obj, refinement, box_source: str, *, clamp: bool = False,
    reject_degenerate: bool = False,
) -> tuple[float, float, float, float] | None:
    """Normalised xyxy box of an annotated object, optionally SAM-refined.

    ``box_source='refined'`` uses the refinement's pixel box (normalised by its
    recorded image size) when one exists for ``obj.id``, else the annotation's
    own (already-normalised) box; ``'annotation'`` always uses the latter.
    ``clamp`` clips into ``[0, 1]``; ``reject_degenerate`` returns ``None`` for
    non-positive-area boxes (callers that keep raw boxes do their own pixel
    validity check). Duck-typed inputs: ``obj`` needs ``.id``/``.bounding_box``,
    ``refinement`` (may be ``None``) needs ``.find()``/``.image_size`` —
    keeps this module free of dataset-schema imports.
    """
    box = None
    if box_source == "refined" and refinement is not None:
        refined = refinement.find(obj.id)
        if refined is not None:
            w, h = refinement.image_size
            if w > 0 and h > 0:
                x0, y0, x1, y1 = refined.box
                box = (x0 / w, y0 / h, x1 / w, y1 / h)
    if box is None:
        box = obj.bounding_box  # already normalised
    if clamp:
        box = tuple(min(max(v, 0.0), 1.0) for v in box)
    if reject_degenerate:
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            return None
    return box


# --------------------------------------------------------------------------- #
# Scalar xyxy IoU (caption-grounding pipeline, stdlib-only)
# --------------------------------------------------------------------------- #


def boxes_iou(a, b) -> float:
    """IoU between two axis-aligned ``(x1, y1, x2, y2)`` boxes (int or float).

    Degenerate (negative-extent) boxes clamp to zero area rather than
    producing negative areas. Used by box refinement
    (``localization/refine.py``), report dedup/clustering
    (``caption_grounding/grounding_report.py``), eval matching
    (``caption_grounding/grounding_eval.py``) and the grounded training loader
    (``datasets/cc3m_wds/cc3m_grounded.py``) — one definition, so a clamping or
    tie-break tweak cannot silently diverge between pipeline stages.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0
