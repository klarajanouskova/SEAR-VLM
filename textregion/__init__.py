"""TextRegion (arXiv:2505.23769) — training-free region tokens, reimplemented
for this repo's HF-backed CLIP / SigLIP2 wrappers. See :mod:`textregion.engine`
for the method and its two config-flagged tricks."""

from textregion.engine import (
    ClipTextRegion,
    Siglip2TextRegion,
    TextRegionConfig,
    build_textregion,
)

__all__ = [
    "TextRegionConfig",
    "ClipTextRegion",
    "Siglip2TextRegion",
    "build_textregion",
]
