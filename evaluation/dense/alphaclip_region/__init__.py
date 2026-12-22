"""Mask-native GT-region recognition for Alpha-CLIP.

Alpha-CLIP consumes ``(RGB image, soft alpha mask) -> region embedding`` by
re-running its ViT with the region delivered through the alpha channel — a
contract the shared patch-pooling region runner cannot express (it pools cached,
mask-blind patch tokens). This package is the dedicated path: it reuses the
repo's GT-instance loaders, per-image candidate vocabularies, region-source
resolution and RegionRecognitionMeter, and swaps only the region-encode step.

The same holds for MaskInversion (``kind='mask_inversion'``), which optimises a
localized embedding per region at test time — also mask-native, also outside the
patch-pooling contract — so it lives here rather than in a parallel package that
would duplicate the loaders, meter and prediction-store plumbing.
"""
from evaluation.dense.alphaclip_region.runner import (
    KINDS,
    MaskInversionOptions,
    MethodResult,
    MethodSpec,
    RegionModel,
    run_alphaclip_region,
)

__all__ = [
    "KINDS", "MaskInversionOptions", "MethodResult", "MethodSpec", "RegionModel",
    "run_alphaclip_region",
]
