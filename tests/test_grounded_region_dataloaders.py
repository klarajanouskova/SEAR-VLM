"""Regression tests for the grounded-region training path.

Two interaction bugs between the caption-grounding data path and the
region-contrastive training code:

1. ``RegionContrastiveTask.build_dataloaders`` must detect a streaming
   ``CC3MGroundedWebDataset`` on the RAW factory result, before it is wrapped in
   ``_SkipBadAnnotation`` (a map-style ``Dataset``). Checking the wrapped object
   is always False and drops grounded training into the map-style
   ``Subset``/``base[idx]`` path, which crashes on the ``IterableDataset``.

2. ``GroundedRegionCollator`` must emit the ``global_pixel_values`` /
   ``global_texts`` contract that ``_global_loss`` reads (not just ``captions``),
   or ``data.include_global=true`` (the ``cc3m_grounded`` config default)
   silently drops the whole-image↔caption loss term.

Run:
    python -m pytest tests/test_grounded_region_dataloaders.py -v
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# GroundedRegionCollator emits the standard global-caption contract
# ---------------------------------------------------------------------------


def _item(caption, regions, size=16):
    return {
        "image": torch.zeros(3, size, size),
        "caption": caption,
        "key": "shard/xyz",
        "regions": regions,
    }


def _collator():
    from datasets.collate_region import GroundedRegionCollator

    return GroundedRegionCollator(
        image_size=16, patch_size=8, min_overlap=0.25, text_max_chars=200,
    )


def test_grounded_collator_emits_global_contract():
    """global_pixel_values/global_texts (the RegionCollator contract that
    _global_loss reads) are emitted, aligned 1:1 with the kept images."""
    out = _collator()([
        _item("a red car", [{"box": (0.0, 0.0, 1.0, 1.0), "text": "car", "score": 0.9}]),
        _item("a small dog", [{"box": (0.0, 0.0, 1.0, 1.0), "text": "dog", "score": 0.8}]),
    ])

    assert out["pixel_values"].shape[0] == 2               # one row per kept image
    assert out["global_pixel_values"] is not None
    assert out["global_pixel_values"].shape == out["pixel_values"].shape
    assert torch.equal(out["global_pixel_values"], out["pixel_values"])
    assert out["global_texts"] == ["a red car", "a small dog"]
    assert out["global_hard_negative_texts"] == []
    assert out["captions"] == ["a red car", "a small dog"]  # retained alias


def test_grounded_collator_empty_batch_has_global_keys():
    """An all-filtered batch still carries the global keys (None/[]), so
    _global_loss / _evaluate_global read them without a KeyError."""
    # A sub-patch box (0.1% of the image) overlaps no patch at min_overlap=0.25.
    out = _collator()([
        _item("cap", [{"box": (0.0, 0.0, 0.001, 0.001), "text": "x", "score": 0.5}]),
    ])

    assert out["pixel_values"] is None
    assert out["global_pixel_values"] is None
    assert out["global_texts"] == []
    assert out["global_hard_negative_texts"] == []


# ---------------------------------------------------------------------------
# build_dataloaders detects the grounded stream before wrapping
# ---------------------------------------------------------------------------


def test_build_dataloaders_detects_grounded_stream_before_wrapping(monkeypatch):
    """The grounded branch must fire on the raw dataset. If the check ran after
    _SkipBadAnnotation wrapping it would be False and the loader would be built
    over a Subset of the stream (crash), never reaching GroundedRegionCollator."""
    import datasets.factory as factory_mod
    import datasets.transforms as transforms_mod
    import datasets.utils as utils_mod
    import finetune.tasks.region_contrastive as rc
    from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset
    from datasets.collate_region import GroundedRegionCollator
    from omegaconf import OmegaConf

    # A CC3MGroundedWebDataset instance without running __init__ — isinstance
    # matches, and make_dataloader is stubbed so it is never iterated.
    stub = object.__new__(CC3MGroundedWebDataset)

    monkeypatch.setattr(
        transforms_mod, "vlm_norm_stats", lambda vlm: ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    )
    monkeypatch.setattr(
        transforms_mod, "build_region_transform_stats", lambda size, mean, std, **kw: None
    )
    monkeypatch.setattr(transforms_mod, "build_transform", lambda proc, train=False: None)
    monkeypatch.setattr(factory_mod, "get_dataset", lambda cfg, transform=None: stub)

    calls = []

    def fake_make_dataloader(ds, **kw):
        calls.append((ds, kw.get("collate_fn")))
        return f"loader-{len(calls)}"

    monkeypatch.setattr(utils_mod, "make_dataloader", fake_make_dataloader)

    adapter = SimpleNamespace(
        vlm=SimpleNamespace(processor=object()), image_size=16, patch_size=8,
    )
    cfg = OmegaConf.create({
        "data": {"batch_size": 2, "num_workers": 0},
        "region": {"min_overlap": 0.25},
        "text": {"max_chars": 200},
        "path": {},
    })

    train_loader, val_loader = rc.RegionContrastiveTask.build_dataloaders(cfg, adapter)

    assert (train_loader, val_loader) == ("loader-1", "loader-2")
    # Train loader built over the RAW stub (never wrapped in _SkipBadAnnotation)
    # with the grounded collator — i.e. the grounded branch was taken.
    assert calls[0][0] is stub
    assert isinstance(calls[0][1], GroundedRegionCollator)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
