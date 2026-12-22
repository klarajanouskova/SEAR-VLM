"""SACo-Gold hard-negative cap: ``max_negatives`` semantics.

An image carries verified-absent phrases as hard negatives. ``max_negatives``
caps how many are kept: a positive value samples that many, ``0`` keeps none, and
``None`` or a negative value keeps all. A negative cap used to reach
``random.sample`` and raise on every image.
"""
from __future__ import annotations

import json

import pytest

from datasets.saco_gold.instances import load_saco_gold
from datasets.saco_gold.saco_gold import _annotation_filename

_NEGATIVES = [f"absent phrase {i}" for i in range(6)]


@pytest.fixture
def saco_root(tmp_path):
    """One image with one positive phrase and six verified-absent phrases."""
    root = tmp_path / "SACoGold"
    (root / "annotations").mkdir(parents=True)
    images = [{"id": 0, "file_name": "img.jpg", "width": 100, "height": 80,
               "text_input": "present phrase"}]
    images += [{"id": i + 1, "file_name": "img.jpg", "width": 100, "height": 80,
                "text_input": phrase} for i, phrase in enumerate(_NEGATIVES)]
    annotations = [{"id": 0, "image_id": 0, "bbox": [0.1, 0.1, 0.5, 0.5], "iscrowd": 0}]
    path = root / "annotations" / _annotation_filename("metaclip", "a")
    path.write_text(json.dumps({"images": images, "annotations": annotations}))
    return root


def _negatives(root, max_negatives):
    samples, _ = load_saco_gold(root, "metaclip_a", limit=-1, load_masks=False,
                                max_negatives=max_negatives)
    assert len(samples) == 1
    return samples[0].negative_labels


@pytest.mark.parametrize("keep_all", [None, -1])
def test_none_or_negative_cap_keeps_every_negative(saco_root, keep_all):
    assert sorted(_negatives(saco_root, keep_all)) == sorted(_NEGATIVES)


def test_positive_cap_samples_that_many(saco_root):
    kept = _negatives(saco_root, 3)
    assert len(kept) == 3
    assert set(kept) <= set(_NEGATIVES)
    assert kept == _negatives(saco_root, 3)      # deterministic for a fixed seed


def test_cap_above_the_available_negatives_keeps_all(saco_root):
    assert sorted(_negatives(saco_root, 20)) == sorted(_NEGATIVES)


def test_zero_cap_keeps_none(saco_root):
    assert _negatives(saco_root, 0) == []
