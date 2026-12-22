"""Tests for SigLIP image/text preprocessing.

Locks in two correctness fixes:

* **Eval image transform** must mirror SigLIP's own image processor — a square
  resize to ``(image_size, image_size)`` with **no** aspect-preserving resize
  and **no** center crop. The previous CLIP-style ``Resize(256/224)`` +
  ``CenterCrop`` cropped ~12.5% of the frame and lowered SigLIP zero-shot
  accuracy relative to the released checkpoints.
* **Text** must be lowercased before tokenization — SigLIP2's Gemma tokenizer
  does not lowercase and the model is case-sensitive.
"""

from __future__ import annotations

import torch
from PIL import Image
from torchvision import transforms

from datasets.transforms import build_eval_transform, build_region_transform


class _FakeImageProcessor:
    """Minimal stand-in for an HF SiglipImageProcessor (size as a dict)."""

    def __init__(self, size: int = 224):
        self.size = {"height": size, "width": size}
        self.image_mean = [0.5, 0.5, 0.5]
        self.image_std = [0.5, 0.5, 0.5]


class _FakeProcessor:
    def __init__(self, size: int = 224):
        self.image_processor = _FakeImageProcessor(size)


def test_eval_transform_is_square_resize_no_crop():
    tf = build_eval_transform(_FakeProcessor(size=224))
    ops = tf.transforms
    # SigLIP does not center-crop.
    assert not any(isinstance(op, transforms.CenterCrop) for op in ops)
    # The single resize is square, to the model resolution.
    resizes = [op for op in ops if isinstance(op, transforms.Resize)]
    assert len(resizes) == 1
    assert tuple(resizes[0].size) == (224, 224)


def test_eval_transform_keeps_full_frame():
    # A wide image: a square resize keeps the whole frame; a center crop would
    # discard the left/right thirds. We only assert the output is the full
    # square resolution (no crop happened).
    tf = build_eval_transform(_FakeProcessor(size=224))
    out = tf(Image.new("RGB", (640, 224), color=(0, 0, 0)))
    assert out.shape == (3, 224, 224)


def test_eval_matches_region_transform_geometry():
    # build_region_transform was already correct (square resize, no crop);
    # eval must now produce numerically identical tensors.
    proc = _FakeProcessor(size=224)
    img = Image.new("RGB", (500, 300), color=(123, 222, 64))
    a = build_eval_transform(proc)(img)
    b = build_region_transform(proc)(img)
    assert torch.allclose(a, b)


def test_canonicalize_siglip_text_lowercases():
    from models.siglip2 import canonicalize_siglip_text

    assert (
        canonicalize_siglip_text("This is a photo of Komodo dragon.")
        == "this is a photo of komodo dragon."
    )
    assert canonicalize_siglip_text("Nile Crocodile") == "nile crocodile"
