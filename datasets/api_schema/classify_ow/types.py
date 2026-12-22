"""Typed annotation for the classify_ow prompt.

The API response is a single open-world label string describing the image
content, e.g. ``"cubed butternut squash"`` or ``"metal cooking pot"``.

On disk each annotation is stored as a bare JSON string::

    "cubed butternut squash"

``ClassifyOwAnnotation`` wraps that string so callers can use typed access
instead of raw dict keys.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassifyOwAnnotation:
    """Single open-world class label produced by the classify_ow prompt."""
    label: str

    def __str__(self) -> str:
        return self.label
