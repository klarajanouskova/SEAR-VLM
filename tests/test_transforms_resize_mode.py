"""Eval transform resize_mode: squash (default, full image) vs center_crop."""
from __future__ import annotations

import pytest
import torch
from PIL import Image

from datasets.transforms import build_eval_transform, build_transform


class _FakeImgProc:
    size = 224
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]


class _FakeProcessor:
    image_processor = _FakeImgProc()


def _has(t, cls):
    return any(op.__class__.__name__ == cls for op in t.transforms)


def test_squash_is_default():
    # SigLIP-native square geometry is the default eval transform.
    t = build_eval_transform(_FakeProcessor())
    assert not _has(t, "CenterCrop")
    assert not _has(build_transform(_FakeProcessor(), train=False), "CenterCrop")


def test_center_crop_mode_keeps_crop():
    t = build_eval_transform(_FakeProcessor(), resize_mode="center_crop")
    assert _has(t, "CenterCrop")
    assert build_transform(
        _FakeProcessor(), train=False, resize_mode="center_crop"
    ).transforms[1].__class__.__name__ == "CenterCrop"


def test_squash_has_no_crop_and_outputs_square():
    t = build_eval_transform(_FakeProcessor(), resize_mode="squash")
    assert not _has(t, "CenterCrop")
    out = t(Image.new("RGB", (640, 200)))  # very non-square input
    assert out.shape == (3, 224, 224)


def test_bad_resize_mode_raises():
    with pytest.raises(ValueError):
        build_eval_transform(_FakeProcessor(), resize_mode="nonsense")
