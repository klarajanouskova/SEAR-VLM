"""Bounding box utilities."""

from __future__ import annotations
from typing import Tuple
from PIL import Image


def crop_to_bbox(image: Image.Image, bbox: Tuple[int, int, int, int]) -> Image.Image:
    """
    Crop a PIL image to the given bounding box.

    Args:
        image: Source PIL image.
        bbox: (x1, y1, x2, y2) in pixel coordinates.

    Returns:
        Cropped PIL image.
    """
    x1, y1, x2, y2 = bbox
    return image.crop((x1, y1, x2, y2))


def bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def scale_bbox(
    bbox: Tuple[int, int, int, int],
    src_size: int,
    dst_size: int,
) -> Tuple[int, int, int, int]:
    """Scale a bounding box from one square image size to another."""
    scale = dst_size / src_size
    x1, y1, x2, y2 = bbox
    return (
        int(x1 * scale),
        int(y1 * scale),
        int(x2 * scale),
        int(y2 * scale),
    )
