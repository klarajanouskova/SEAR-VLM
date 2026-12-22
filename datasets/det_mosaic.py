"""Cross-image detection augmentations: mosaic tiling and copy-paste.

Both operate on already-resized ``(C, S, S)`` normalised image tensors with
image-normalised ``cxcywh`` boxes — the same frame the OWL detection collator
works in — so they slot in after per-image box assembly without touching the PIL
pipeline. Geometry is split into pure, unit-testable functions; the collator
(``OwlDetectionCollator``) drives them behind OFF-by-default config flags.

mosaic
------
Tile 4 images into one ``S×S`` frame (a 2×2 split at a jittered centre). Each
source image is shrunk into its quadrant, so every box survives (no clipping) —
it just lands smaller, which is exactly the small-object-recall signal mosaic is
prized for, plus 4× the context per sample.

copy-paste
----------
Paste a few source objects' rectangular regions onto a destination image at
random locations, appending their boxes/labels. Rectangular (mask-free) paste:
simple and label-preserving; it can occlude existing objects (the standard
copy-paste caveat), so keep the paste count modest.
"""
from __future__ import annotations

import random as _random

import torch
import torch.nn.functional as F

from util.boxes import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, scale_offset_cxcywh

_MIN = 1e-6


def _resize(img: torch.Tensor, h: int, w: int) -> torch.Tensor:
    out = F.interpolate(
        img.unsqueeze(0).float(), size=(max(h, 1), max(w, 1)),
        mode="bilinear", align_corners=False,
    ).squeeze(0)
    return out.to(img.dtype)


def mosaic_tile(
    tiles: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    rng=_random,
    center_jitter: float = 0.0,
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Combine 4 ``((C, S, S), (Ni, 4))`` samples into one ``(C, S, S)`` mosaic.

    The frame is split at ``(sx, sy)`` — ``0.5`` jittered by up to
    ``center_jitter`` each axis — into TL, TR, BL, BR quadrants; ``tiles[0..3]``
    fill them in that order. Each source image is resized into its quadrant and
    its boxes are mapped into the quadrant rectangle (all kept). Returns
    ``(mosaic, boxes_per_tile)`` with ``boxes_per_tile[i]`` the remapped cxcywh
    boxes of ``tiles[i]`` (same order/count), so the caller can concatenate the
    parallel label / query-id lists unchanged.

    Requires exactly 4 tiles, all sharing the same ``(C, S, S)`` shape.
    """
    if len(tiles) != 4:
        raise ValueError(f"mosaic_tile needs exactly 4 tiles, got {len(tiles)}")
    c, s, s2 = tiles[0][0].shape
    if s != s2:
        raise ValueError(f"mosaic_tile expects square tiles, got {(c, s, s2)}")

    j = float(center_jitter)
    sx = min(max(rng.uniform(0.5 - j, 0.5 + j), 0.1), 0.9)
    sy = min(max(rng.uniform(0.5 - j, 0.5 + j), 0.1), 0.9)
    # (rx0, ry0, rx1, ry1) per quadrant, in normalised output coords.
    rects = [
        (0.0, 0.0, sx, sy),   # TL
        (sx, 0.0, 1.0, sy),   # TR
        (0.0, sy, sx, 1.0),   # BL
        (sx, sy, 1.0, 1.0),   # BR
    ]

    out = tiles[0][0].new_full((c, s, s), float(pad_value))
    boxes_per_tile: list[torch.Tensor] = []
    for (img, boxes), (rx0, ry0, rx1, ry1) in zip(tiles, rects):
        px0, py0 = int(round(rx0 * s)), int(round(ry0 * s))
        px1, py1 = int(round(rx1 * s)), int(round(ry1 * s))
        px1, py1 = max(px1, px0 + 1), max(py1, py0 + 1)
        out[:, py0:py1, px0:px1] = _resize(img, py1 - py0, px1 - px0)
        if boxes.numel() == 0:
            boxes_per_tile.append(boxes.reshape(0, 4))
            continue
        gw, gh = (px1 - px0) / s, (py1 - py0) / s
        ox, oy = px0 / s, py0 / s
        boxes_per_tile.append(scale_offset_cxcywh(boxes, gw, gh, ox, oy))
    return out, boxes_per_tile


def copy_paste(
    dst_px: torch.Tensor,
    src_px: torch.Tensor,
    src_boxes: torch.Tensor,
    *,
    rng=_random,
    max_paste: int = 3,
    min_box_area: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Paste up to ``max_paste`` source objects onto ``dst_px`` at random spots.

    Each chosen source box's rectangular region is cut from ``src_px`` and pasted
    into a clone of ``dst_px`` at a uniformly random position (same pixel size),
    and a box at the paste location is emitted. Returns
    ``(new_px, pasted_boxes (M, 4) cxcywh, src_idx)`` where ``src_idx[k]`` is the
    source-box index of the k-th pasted box (so the caller appends the matching
    label / query id). ``M`` may be 0 (no eligible boxes).

    Mask-free (rectangular) paste: it can occlude existing destination content —
    intended, and why ``max_paste`` is small.
    """
    c, h, w = dst_px.shape
    n = int(src_boxes.shape[0])
    if n == 0:
        return dst_px, dst_px.new_zeros(0, 4), []

    areas = (src_boxes[:, 2] * src_boxes[:, 3]).tolist()
    cand = [i for i in range(n) if areas[i] >= min_box_area]
    if not cand:
        return dst_px, dst_px.new_zeros(0, 4), []
    rng.shuffle(cand)
    cand = cand[: max(0, int(max_paste))]

    out = dst_px.clone()
    src_xyxy = box_cxcywh_to_xyxy(src_boxes)
    pasted_xyxy: list[list[float]] = []
    src_idx: list[int] = []
    for i in cand:
        x0, y0, x1, y1 = src_xyxy[i].tolist()
        # Source pixel rect (clamped to the image).
        sx0 = max(int(round(x0 * w)), 0)
        sy0 = max(int(round(y0 * h)), 0)
        sx1 = min(max(int(round(x1 * w)), sx0 + 1), w)
        sy1 = min(max(int(round(y1 * h)), sy0 + 1), h)
        patch = src_px[:, sy0:sy1, sx0:sx1]
        ph, pw = patch.shape[1], patch.shape[2]
        if ph >= h or pw >= w:           # patch too large to relocate; skip
            continue
        # Random top-left so the patch fits inside the destination.
        dx0 = rng.randint(0, w - pw)
        dy0 = rng.randint(0, h - ph)
        out[:, dy0:dy0 + ph, dx0:dx0 + pw] = patch
        pasted_xyxy.append([dx0 / w, dy0 / h, (dx0 + pw) / w, (dy0 + ph) / h])
        src_idx.append(i)

    if not pasted_xyxy:
        return out, dst_px.new_zeros(0, 4), []
    return out, box_xyxy_to_cxcywh(dst_px.new_tensor(pasted_xyxy)), src_idx
