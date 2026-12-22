"""Segmentation mask utilities."""

from __future__ import annotations
import numpy as np
from PIL import Image
from typing import Tuple


def circular_mask(image_size: int, center: Tuple[int, int], radius: int) -> np.ndarray:
    """Create a circular boolean mask of shape (image_size, image_size)."""
    Y, X = np.ogrid[:image_size, :image_size]
    cy, cx = center
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    return dist <= radius


def rectangular_mask(
    image_size: int, bbox: Tuple[int, int, int, int]
) -> np.ndarray:
    """
    Create a rectangular boolean mask from a bounding box.

    Args:
        image_size: Square image side length.
        bbox: (x1, y1, x2, y2) pixel coordinates.
    """
    x1, y1, x2, y2 = bbox
    mask = np.zeros((image_size, image_size), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def mask_from_pil(pil_mask: Image.Image, threshold: int = 128) -> np.ndarray:
    """Convert a PIL greyscale image to a boolean numpy mask."""
    arr = np.array(pil_mask.convert("L"))
    return arr >= threshold


def visualise_mask(image: Image.Image, mask: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Overlay a boolean mask on an image with a coloured highlight."""
    import numpy as np

    img_arr = np.array(image.convert("RGB")).copy()
    overlay = img_arr.copy()
    overlay[mask] = np.clip(overlay[mask] * (1 - alpha) + np.array([255, 80, 80]) * alpha, 0, 255)
    return Image.fromarray(overlay.astype(np.uint8))
