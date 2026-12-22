"""Unit tests for the region-aware finetune pipeline.

Covers:

- ``bbox_to_patch_indices_fractional``: 25 %-overlap math vs. the existing
  ``mask_to_patch_indices`` (rectangular mask, same threshold).
- ``RegionCollator``: shapes, padding, text rendering, edge cases.
- ``SigLIP2.pool_with_attention_head_grad``: agreement with the unmasked HF
  pool-head forward when no padding is present.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from regions.patch_mapping import (
    bbox_to_patch_indices,
    bbox_to_patch_indices_fractional,
    mask_to_patch_indices,
)


# ---------------------------------------------------------------------------
# bbox_to_patch_indices_fractional
# ---------------------------------------------------------------------------

def test_fractional_full_image_is_all_patches():
    image_size, patch_size = 224, 16
    idx, frac = bbox_to_patch_indices_fractional(
        (0.0, 0.0, 224.0, 224.0), image_size, patch_size, min_overlap=0.25
    )
    grid = image_size // patch_size
    assert idx == list(range(grid * grid))
    assert all(abs(f - 1.0) < 1e-9 for f in frac)


def test_fractional_zero_overlap_box_is_empty():
    idx, _ = bbox_to_patch_indices_fractional((10.0, 10.0, 10.0, 20.0), 224, 16)
    assert idx == []
    idx, _ = bbox_to_patch_indices_fractional((50.0, 50.0, 10.0, 10.0), 224, 16)
    assert idx == []


def test_fractional_quarter_patch_box_below_threshold():
    """A 8x8 box (a quarter of a 16x16 patch in area) sitting at the
    top-left corner of patch (0,0): fraction = 64/256 = 0.25 — boundary case.
    With min_overlap > 0.25 it is dropped; with min_overlap == 0.25 it is kept.
    """
    idx, _ = bbox_to_patch_indices_fractional((0, 0, 8, 8), 224, 16, min_overlap=0.25)
    assert idx == [0]
    idx, _ = bbox_to_patch_indices_fractional((0, 0, 8, 8), 224, 16, min_overlap=0.26)
    assert idx == []


def test_fractional_matches_mask_for_axis_aligned_box():
    """Analytic fractional rule must agree with mask_to_patch_indices on a
    rectangular boolean mask away from boundary fractions.

    ``bbox_to_patch_indices_fractional`` uses ``>=`` (inclusive at the
    threshold), while ``mask_to_patch_indices`` uses ``>`` (strict). At a
    non-boundary threshold the two are equivalent.
    """
    image_size, patch_size = 224, 16
    box = (37, 41, 180, 196)
    idx_analytic, _ = bbox_to_patch_indices_fractional(
        box, image_size, patch_size, min_overlap=0.3
    )

    mask = np.zeros((image_size, image_size), dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    idx_mask = mask_to_patch_indices(mask, image_size, patch_size, threshold=0.3)
    assert sorted(idx_analytic) == sorted(idx_mask)


def test_fractional_strict_subset_of_overlap():
    """Patches passing the fractional rule are a subset of all overlapping patches."""
    box = (100, 100, 130, 145)
    overlapping = set(bbox_to_patch_indices(box, 224, 16))
    frac_idx, _ = bbox_to_patch_indices_fractional(box, 224, 16, min_overlap=0.25)
    assert set(frac_idx).issubset(overlapping)


# ---------------------------------------------------------------------------
# mask_to_patch_indices — vectorized implementation vs the original loop
# ---------------------------------------------------------------------------

def _mask_to_patch_indices_loop_reference(mask, image_size, patch_size, threshold=0.25):
    """The pre-vectorization per-cell loop, kept verbatim as the oracle."""
    from PIL import Image as PILImage

    mask_img = PILImage.fromarray((mask > 0.5).astype(np.uint8) * 255, mode="L")
    mask_resized = np.array(
        mask_img.resize((image_size, image_size), PILImage.NEAREST)
    ).astype(float) / 255.0

    grid = image_size // patch_size
    indices = []
    for r in range(grid):
        for c in range(grid):
            patch = mask_resized[
                r * patch_size : (r + 1) * patch_size,
                c * patch_size : (c + 1) * patch_size,
            ]
            if patch.mean() > threshold:
                indices.append(r * grid + c)
    return sorted(indices)


@pytest.mark.parametrize(
    "image_size,patch_size",
    [(224, 16), (224, 14), (96, 16), (60, 16)],  # (60, 16): non-patch-aligned edge
)
@pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5])
def test_mask_to_patch_indices_matches_loop_reference(image_size, patch_size, threshold):
    """Vectorized mask_to_patch_indices must return the SAME index sets as the
    original per-cell loop on random speckle/rectangle/float masks of varied,
    non-square original sizes."""
    rng = np.random.default_rng(1234)
    for i in range(20):
        h, w = (int(v) for v in rng.integers(20, 300, size=2))
        kind = i % 3
        if kind == 0:
            m = rng.random((h, w)) > 0.6                    # speckle bool
        elif kind == 1:
            m = np.zeros((h, w), dtype=bool)                # solid rectangle
            y0, x0 = int(rng.integers(0, h // 2)), int(rng.integers(0, w // 2))
            m[y0 : y0 + int(rng.integers(1, h - y0 + 1)),
              x0 : x0 + int(rng.integers(1, w - x0 + 1))] = True
        else:
            m = rng.random((h, w))                          # float mask (>0.5 binarised)
        got = mask_to_patch_indices(m, image_size, patch_size, threshold=threshold)
        ref = _mask_to_patch_indices_loop_reference(m, image_size, patch_size, threshold=threshold)
        assert got == ref, f"mismatch for mask {i} ({h}x{w}, kind={kind})"
        assert all(isinstance(v, int) for v in got)


# ---------------------------------------------------------------------------
# RegionCollator
# ---------------------------------------------------------------------------

from datasets.api_schema.objects_parts_structured.types import (
    Attributes,
    ContextTypicality,
    Hierarchy,
    ImageAnnotation,
    LabelConfidence,
    Location,
    ObjectAnnotation,
)
from datasets.collate_region import RegionCollator


def _empty_attributes() -> Attributes:
    return Attributes(
        colors=(), materials=(), pose_or_state=None, size_cue=None,
        expression=None, markings=(), clothing=(), condition=None, other=(),
    )


def _make_object(
    *,
    obj_id: int,
    label: str,
    bbox: tuple[float, float, float, float],
    salience: float = 0.9,
    visibility: str = "fully_visible",
) -> ObjectAnnotation:
    return ObjectAnnotation(
        id=obj_id,
        basic_label=label,
        salience=salience,
        brief_description=f"the {label}",
        visibility=visibility,
        location=Location(anchor_point=((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                          bounding_box=bbox),
        bounding_description=None,
        count=1,
        group_id=None,
        occluded_by_id=None,
        rendition=None,
        hierarchy=None,
        confusable_with=(),
        context_typicality=None,
        intrinsic_parts=(),
        associated_items=(),
        attributes=_empty_attributes(),
        text_on_object=(),
        recognition_requires_text=False,
        recognition_requires_context=False,
    )


def _make_sample(objects: list[ObjectAnnotation], *, image_size: int = 224):
    img = torch.zeros(3, image_size, image_size)
    ann = ImageAnnotation(
        image_summary=None,
        scene_context=None,
        objects=tuple(objects),
        interactions=(),
        global_text=(),
        uncertain_items=(),
        raw={},
    )
    meta = {"image_name": "test.jpg", "annotation": ann}
    return img, None, meta


def test_collator_basic_shapes():
    sample = _make_sample([
        _make_object(obj_id=1, label="dog", bbox=(0.0, 0.0, 0.5, 0.5)),
        _make_object(obj_id=2, label="cat", bbox=(0.5, 0.5, 1.0, 1.0)),
    ])
    coll = RegionCollator(image_size=224, patch_size=16)
    out = coll([sample])
    assert out["pixel_values"].shape == (1, 3, 224, 224)
    assert out["region_image_idx"].tolist() == [0, 0]
    assert out["region_mask"].shape == out["region_indices_pad"].shape
    assert out["region_mask"].shape[0] == 2
    assert out["region_indices_pad"].shape[1] >= 1
    assert all(t.startswith("a photo of") for t in out["region_texts"])
    # No padding needed when both regions are the same size; mask should be
    # all True for the valid prefix and False for any padding.
    for i in range(out["region_mask"].shape[0]):
        valid = out["region_mask"][i].sum().item()
        assert valid > 0


def test_collator_filters_tiny_bbox():
    sample = _make_sample([
        _make_object(obj_id=1, label="dot", bbox=(0.0, 0.0, 0.001, 0.001)),
    ])
    coll = RegionCollator(image_size=224, patch_size=16, min_bbox_norm_area=0.005)
    out = coll([sample])
    assert out["pixel_values"] is None
    assert out["region_image_idx"].numel() == 0


def test_collator_padding_across_regions():
    sample = _make_sample([
        _make_object(obj_id=1, label="big", bbox=(0.0, 0.0, 1.0, 1.0)),
        _make_object(obj_id=2, label="small", bbox=(0.0, 0.0, 0.2, 0.2)),
    ])
    coll = RegionCollator(image_size=224, patch_size=16, min_overlap=0.25)
    out = coll([sample])
    # Big region must have more valid positions than the small one.
    counts = out["region_mask"].sum(dim=1).tolist()
    assert counts[0] != counts[1]
    assert max(counts) > min(counts)
    # K_max == max(counts); padding positions are -1.
    k_max = out["region_indices_pad"].shape[1]
    assert k_max == max(counts)
    # All padding positions must be marked invalid.
    pad_mask = ~out["region_mask"]
    assert (out["region_indices_pad"][pad_mask] == -1).all()


def test_collator_two_images_image_idx():
    s0 = _make_sample([_make_object(obj_id=1, label="a", bbox=(0, 0, 0.5, 0.5))])
    s1 = _make_sample([
        _make_object(obj_id=1, label="b", bbox=(0, 0, 1.0, 0.5)),
        _make_object(obj_id=2, label="c", bbox=(0, 0.5, 1.0, 1.0)),
    ])
    coll = RegionCollator(image_size=224, patch_size=16)
    out = coll([s0, s1])
    assert out["pixel_values"].shape[0] == 2
    assert out["region_image_idx"].tolist() == [0, 1, 1]


def test_collator_include_parts_filter():
    sample = _make_sample([
        _make_object(obj_id=1, label="main", bbox=(0, 0, 1, 1), salience=0.9),
        _make_object(obj_id=2, label="part", bbox=(0, 0, 0.3, 0.3), salience=0.2),
    ])
    coll = RegionCollator(image_size=224, patch_size=16, include_parts=False)
    out = coll([sample])
    labels = [m["basic_label"] for m in out["region_meta"]]
    assert "main" in labels and "part" not in labels


def test_collator_max_regions_per_image_caps_by_salience():
    sample = _make_sample([
        _make_object(obj_id=i, label=f"o{i}", bbox=(0, 0, 1, 1), salience=0.9 - 0.05 * i)
        for i in range(5)
    ])
    coll = RegionCollator(image_size=224, patch_size=16, max_regions_per_image=2)
    out = coll([sample])
    assert out["region_indices_pad"].shape[0] == 2
    # Highest salience first → o0, o1.
    assert [m["object_id"] for m in out["region_meta"]] == [0, 1]


def test_collator_template_uses_basic_label():
    sample = _make_sample([
        _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1)),
    ])
    coll = RegionCollator(
        image_size=224, patch_size=16,
        text_template="a {basic_label}",
    )
    out = coll([sample])
    assert out["region_texts"] == ["a banana"]


# ---------------------------------------------------------------------------
# Region caption sources (template / brief / sample_levels)
# ---------------------------------------------------------------------------

from dataclasses import replace

from datasets.api_schema.objects_parts_structured.types import Hierarchy, LabelConfidence
from datasets.collate_region import _basic_to_fine_labels, _render_text


def test_render_text_brief_uses_brief_description_verbatim():
    obj = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))  # brief="the banana"
    got = _render_text(obj, template="a photo of {basic_label}", fallback="an object",
                       max_chars=200, source="brief")
    assert got == "the banana"  # template ignored; original brief form


def test_render_text_sample_levels_no_hierarchy_is_basic():
    obj = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))  # hierarchy=None
    assert _basic_to_fine_labels(obj) == ["banana"]
    got = _render_text(obj, template="a photo of {basic_label}", fallback="an object",
                       max_chars=200, source="sample_levels")
    assert got == "a photo of banana"


def test_render_text_sample_levels_draws_from_basic_to_fine():
    base = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))
    obj = replace(base, hierarchy=Hierarchy(
        coarser_levels=(LabelConfidence(label="fruit", confidence=0.9),),  # excluded
        basic_confidence=0.95,
        finer_levels=(LabelConfidence(label="cavendish banana", confidence=0.8),
                      LabelConfidence(label="ripe cavendish", confidence=0.7)),
        confidence_note=None,
    ))
    # basic + finer only (coarser "fruit" excluded).
    assert _basic_to_fine_labels(obj) == ["banana", "cavendish banana", "ripe cavendish"]
    allowed = {"a photo of banana", "a photo of cavendish banana", "a photo of ripe cavendish"}
    seen = {
        _render_text(obj, template="a photo of {basic_label}", fallback="x",
                     max_chars=200, source="sample_levels")
        for _ in range(50)
    }
    assert seen and seen.issubset(allowed)


def test_render_text_finest_no_hierarchy_is_basic():
    obj = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))  # hierarchy=None
    assert _basic_to_fine_labels(obj) == ["banana"]
    got = _render_text(obj, template="a photo of {basic_label}", fallback="an object",
                       max_chars=200, source="finest")
    assert got == "a photo of banana"  # falls back to basic when no finer level


def test_render_text_finest_takes_last_ladder_rung_deterministically():
    base = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))
    obj = replace(base, hierarchy=Hierarchy(
        coarser_levels=(LabelConfidence(label="fruit", confidence=0.9),),  # excluded
        basic_confidence=0.95,
        finer_levels=(LabelConfidence(label="cavendish banana", confidence=0.8),
                      LabelConfidence(label="ripe cavendish", confidence=0.7)),
        confidence_note=None,
    ))
    assert _basic_to_fine_labels(obj) == ["banana", "cavendish banana", "ripe cavendish"]
    # Deterministic: always the finest (last) rung, every call.
    got = {
        _render_text(obj, template="a photo of {basic_label}", fallback="x",
                     max_chars=200, source="finest")
        for _ in range(20)
    }
    assert got == {"a photo of ripe cavendish"}


def test_render_text_invalid_source_fails_fast():
    obj = _make_object(obj_id=1, label="banana", bbox=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="text source"):
        _render_text(obj, template="{basic_label}", fallback="x", max_chars=200,
                     source="nonsense")


# ---------------------------------------------------------------------------
# SigLIP2 gradable pool head (skip if model can't load — keep test light)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("with_padding", [False, True])
def test_pool_with_attention_head_grad_no_padding_matches_hf(with_padding):
    """When no positions are padded, the gradable pool-head call must agree
    with the HF in-tree forward (within bf16/fp32 numerical noise)."""
    try:
        from models.siglip2 import SigLIP2
    except Exception as e:
        pytest.skip(f"SigLIP2 import failed: {e}")
    try:
        model = SigLIP2(device="cpu")
    except Exception as e:
        pytest.skip(f"SigLIP2 weights unavailable: {e}")

    head = model.model.vision_model.head
    D = head.probe.shape[-1]
    R, K = 2, 5
    tokens = torch.randn(R, K, D, dtype=next(head.parameters()).dtype)

    with torch.no_grad():
        expected = head(tokens)
    if with_padding:
        # Mask the last position as padding; result should differ from
        # the unmasked one (sanity check that the mask flows through).
        mask = torch.zeros(R, K, dtype=torch.bool)
        mask[:, -1] = True
        got = model.pool_with_attention_head_grad(tokens, key_padding_mask=mask)
        assert got.shape == expected.shape
        assert not torch.allclose(got, expected, atol=1e-4)
    else:
        got = model.pool_with_attention_head_grad(tokens, key_padding_mask=None)
        assert got.shape == expected.shape
        assert torch.allclose(got, expected, atol=1e-4)


def test_pool_with_attention_head_grad_respects_head_arg():
    """The dual-pool-head path passes a separate region head through ``head=``;
    a perturbed region head must change the pooled output vs the global head."""
    import copy

    try:
        from models.siglip2 import SigLIP2
    except Exception as e:
        pytest.skip(f"SigLIP2 import failed: {e}")
    try:
        model = SigLIP2(device="cpu")
    except Exception as e:
        pytest.skip(f"SigLIP2 weights unavailable: {e}")

    global_head = model.model.vision_model.head
    D = global_head.probe.shape[-1]
    tokens = torch.randn(2, 5, D, dtype=next(global_head.parameters()).dtype)

    region_head = copy.deepcopy(global_head)
    with torch.no_grad():
        region_head.probe.add_(1.0)  # diverge from the global head

    base = model.pool_with_attention_head_grad(tokens)                 # global head
    via_region = model.pool_with_attention_head_grad(tokens, head=region_head)
    # head=None must equal the explicit global head; the region head must differ.
    assert torch.allclose(
        base, model.pool_with_attention_head_grad(tokens, head=global_head), atol=1e-5
    )
    assert not torch.allclose(base, via_region, atol=1e-4)
