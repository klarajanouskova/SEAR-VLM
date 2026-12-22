"""Box geometry for hierarchy-crops sampling.

Pure normalised-xyxy ↔ pixel-xyxy helpers — no PIL, torch, or dataset deps.
Split out of :mod:`datasets.hierarchy_crops.sample` so the box math is testable
in isolation.
"""
from __future__ import annotations


def expand_box_norm(
    box: tuple[float, float, float, float], factor: float
) -> tuple[float, float, float, float]:
    """Grow a normalised xyxy box about its centre by ``factor``, clamp to [0,1]."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w = (x1 - x0) / 2.0 * factor
    half_h = (y1 - y0) / 2.0 * factor
    return (
        max(0.0, cx - half_w), max(0.0, cy - half_h),
        min(1.0, cx + half_w), min(1.0, cy + half_h),
    )


def box_to_pixels(
    box: tuple[float, float, float, float], w: int, h: int
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return (
        max(0, round(x0 * w)), max(0, round(y0 * h)),
        min(w, round(x1 * w)), min(h, round(y1 * h)),
    )
