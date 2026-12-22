"""Geometry regression tests for the region->patch-grid mapping.

The bench bug this guards: CLIP's processor does a shortest-edge resize + center crop
(``do_center_crop=true`` in openai/clip-vit-base-patch16's preprocessor
config), but the bench mapped GT boxes / masks to the patch grid assuming a
SigLIP-style squash — on non-square images the patch bag was shifted/stretched
by up to ~17% of the grid at 4:3. These tests pin the fix, pure geometry only
(processor attributes are synthesized; no model download):

- ``InputGeometry.from_image_processor`` derives squash vs shortest-edge+crop
  from the processor surface (dict and legacy-int config forms), and fails
  fast on unmodellable crops;
- under center-crop geometry an off-center region on a non-square image maps
  to the patch bag of the pixels the model actually sees — and provably NOT
  to the bag the historical squash math produced (the regression);
- a region wholly outside the visible crop maps to no patches;
- the squash path stays BIT-IDENTICAL to the historical mapping (the SigLIP
  columns' numbers must not move).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from regions.patch_mapping import (
    InputGeometry,
    bbox_to_patch_indices,
    mask_to_patch_indices,
    raw_bbox_to_patch_indices,
    raw_mask_to_patch_indices_nearest,
)

# Small synthetic model frame: 16px input, 4px patches -> 4x4 grid.
INPUT, PATCH = 16, 4
SQUASH = InputGeometry(mode="squash", input_size=INPUT)
CROP = InputGeometry(mode="shortest_edge_crop", input_size=INPUT, resize_size=INPUT)

# Landscape 2:1 raw image: after shortest-edge resize (no-op at 16) the
# center crop keeps raw x in [8, 24) — the left/right 8px are NOT seen.
IMAGE_WH = (32, 16)


# ---------------------------------------------------------------------------
# InputGeometry.from_image_processor
# ---------------------------------------------------------------------------

def test_from_image_processor_clip_dict_form():
    proc = SimpleNamespace(do_center_crop=True,
                           crop_size={"height": 224, "width": 224},
                           size={"shortest_edge": 224})
    geo = InputGeometry.from_image_processor(proc, 224)
    assert geo.mode == "shortest_edge_crop"
    assert geo.resize_size == 224


def test_from_image_processor_clip_legacy_int_form():
    # The on-disk openai/clip-vit-base-patch16 preprocessor_config.json uses
    # ints ("crop_size": 224, "size": 224); accept both forms.
    proc = SimpleNamespace(do_center_crop=True, crop_size=224, size=224)
    geo = InputGeometry.from_image_processor(proc, 224)
    assert geo.mode == "shortest_edge_crop"
    assert geo.resize_size == 224


def test_from_image_processor_siglip_like_is_squash():
    # SigLIP-family processors have no center-crop stage at all.
    proc = SimpleNamespace(image_mean=[0.5, 0.5, 0.5])
    geo = InputGeometry.from_image_processor(proc, 384)
    assert geo == InputGeometry(mode="squash", input_size=384)


def test_from_image_processor_fails_fast_on_unmodellable_crops():
    with pytest.raises(ValueError, match="non-square"):
        InputGeometry.from_image_processor(
            SimpleNamespace(do_center_crop=True,
                            crop_size={"height": 224, "width": 196}, size=224), 224)
    with pytest.raises(ValueError, match="input size"):
        InputGeometry.from_image_processor(
            SimpleNamespace(do_center_crop=True, crop_size=224, size=224), 384)
    with pytest.raises(ValueError, match="shortest edge"):
        InputGeometry.from_image_processor(
            SimpleNamespace(do_center_crop=True, crop_size=224, size=196), 224)
    with pytest.raises(ValueError, match="shortest-edge"):
        InputGeometry.from_image_processor(
            SimpleNamespace(do_center_crop=True, crop_size=224,
                            size={"height": 224, "width": 224}), 224)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="mode"):
        InputGeometry(mode="letterbox", input_size=16)


# ---------------------------------------------------------------------------
# Crop-window math
# ---------------------------------------------------------------------------

def test_raw_crop_box_landscape():
    # 32x16 @ shortest-edge 16: resized 32x16, crop offset (8, 0) -> the model
    # sees raw x in [8, 24), all of y.
    assert CROP.raw_crop_box(IMAGE_WH) == (8.0, 0.0, 24.0, 16.0)


def test_raw_crop_box_portrait():
    geo = InputGeometry(mode="shortest_edge_crop", input_size=16, resize_size=16)
    assert geo.raw_crop_box((16, 32)) == (0.0, 8.0, 16.0, 24.0)


def test_resized_wh_uses_hf_int_truncation():
    geo = InputGeometry(mode="shortest_edge_crop", input_size=224, resize_size=224)
    # 500x375 landscape: short side 375 -> 224, long side int(224*500/375)=298.
    assert geo.resized_wh((500, 375)) == (298, 224)


# ---------------------------------------------------------------------------
# THE regression: center-crop geometry vs the historical squash math
# ---------------------------------------------------------------------------

def _legacy_squash_box_indices(box_xyxy, image_wh, input_size, patch_size):
    """The bench's pre-fix `_box_patch_indices`, replicated verbatim."""
    width, height = image_wh
    x1, y1, x2, y2 = box_xyxy
    scaled = (
        int(x1 / width * input_size),
        int(y1 / height * input_size),
        max(int(x1 / width * input_size) + 1, int(round(x2 / width * input_size))),
        max(int(y1 / height * input_size) + 1, int(round(y2 / height * input_size))),
    )
    return bbox_to_patch_indices(scaled, input_size, patch_size)


def _legacy_grid_mask_indices(mask, grid):
    """The bench's pre-fix `_grid_mask_to_patch_indices`, replicated verbatim."""
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = np.array(img.resize((grid, grid), Image.NEAREST)) > 127
    return [int(i) for i in np.flatnonzero(resized.reshape(-1))]


def test_box_center_crop_correct_bag_not_squash_bag():
    # Raw box [8, 16) x [0, 8): the left quarter of what the crop shows.
    box = (8, 0, 16, 8)
    crop_bag = raw_bbox_to_patch_indices(box, IMAGE_WH, geometry=CROP,
                                         patch_size=PATCH)
    # In the input frame the box is [0, 8) x [0, 8) -> top-left 2x2 patches.
    assert crop_bag == [0, 1, 4, 5]
    # The pre-fix squash math lands one column to the right — the bug.
    squash_bag = _legacy_squash_box_indices(box, IMAGE_WH, INPUT, PATCH)
    assert squash_bag == [1, 5]
    assert crop_bag != squash_bag


def test_box_outside_crop_returns_empty():
    # Entirely in the raw strip the center crop discards.
    assert raw_bbox_to_patch_indices((0, 0, 6, 10), IMAGE_WH,
                                     geometry=CROP, patch_size=PATCH) == []


def test_pixel_mask_center_crop_correct_bag_not_squash_bag():
    mask = np.zeros((16, 32), dtype=bool)
    mask[0:8, 8:16] = True  # same footprint as the box above
    crop_bag = raw_mask_to_patch_indices_nearest(mask, IMAGE_WH, geometry=CROP,
                                                 patch_size=PATCH)
    assert crop_bag == [0, 1, 4, 5]
    squash_bag = raw_mask_to_patch_indices_nearest(mask, IMAGE_WH,
                                                   geometry=SQUASH,
                                                   patch_size=PATCH)
    assert squash_bag == [1, 5]


def test_coarse_grid_store_mask_scales_crop_window_to_mask_frame():
    # A legacy 14x14-style grid store at a different resolution than the raw
    # image: here 4x8 spanning the full 32x16 frame. The crop window must be
    # rescaled into the mask's own frame before sampling.
    mask = np.zeros((4, 8), dtype=bool)
    mask[0:2, 2:4] = True  # raw x in [8, 16), y in [0, 8)
    bag = raw_mask_to_patch_indices_nearest(mask, IMAGE_WH, geometry=CROP,
                                            patch_size=PATCH)
    assert bag == [0, 1, 4, 5]


def test_mask_nearest_crop_mode_requires_image_wh():
    mask = np.zeros((16, 32), dtype=bool)
    mask[0, 8] = True
    with pytest.raises(ValueError, match="image_wh"):
        raw_mask_to_patch_indices_nearest(mask, None, geometry=CROP,
                                          patch_size=PATCH)


def test_coverage_mask_to_patch_indices_geometry_aware():
    # The baselines' masked_pool path (>=threshold patch coverage).
    mask = np.zeros((16, 32), dtype=bool)
    mask[0:8, 8:16] = True
    crop_bag = mask_to_patch_indices(mask, INPUT, PATCH, threshold=0.5,
                                     geometry=CROP)
    assert crop_bag == [0, 1, 4, 5]
    legacy_bag = mask_to_patch_indices(mask, INPUT, PATCH, threshold=0.5)
    assert legacy_bag == [1, 5]


def test_coverage_mask_geometry_input_size_mismatch_fails_fast():
    mask = np.ones((16, 32), dtype=bool)
    with pytest.raises(ValueError, match="input_size"):
        mask_to_patch_indices(mask, 32, PATCH, geometry=CROP)


# ---------------------------------------------------------------------------
# SigLIP bit-identity: the squash path must reproduce the historical mapping
# ---------------------------------------------------------------------------

def test_squash_box_bit_identical_to_legacy():
    image_wh = (30, 20)  # non-square, non-multiple sizes on purpose
    boxes = [(3, 5, 17, 13), (0, 0, 1, 1), (29, 19, 30, 20), (7.5, 2.25, 22.4, 19.9)]
    for box in boxes:
        assert raw_bbox_to_patch_indices(
            box, image_wh, geometry=SQUASH, patch_size=PATCH
        ) == _legacy_squash_box_indices(box, image_wh, INPUT, PATCH)


def test_squash_mask_bit_identical_to_legacy():
    rng = np.random.default_rng(0)
    mask = rng.random((20, 30)) > 0.6
    grid = INPUT // PATCH
    assert raw_mask_to_patch_indices_nearest(
        mask, None, geometry=SQUASH, patch_size=PATCH
    ) == _legacy_grid_mask_indices(mask, grid)


def test_coverage_mask_squash_geometry_matches_no_geometry():
    rng = np.random.default_rng(1)
    mask = rng.random((20, 30)) > 0.5
    with_geo = mask_to_patch_indices(mask, INPUT, PATCH, threshold=0.25,
                                     geometry=SQUASH)
    without = mask_to_patch_indices(mask, INPUT, PATCH, threshold=0.25)
    assert with_geo == without


def test_square_image_crop_equals_squash_bags():
    # On a square image at resize_size == input_size the crop is the identity,
    # so both geometries must agree.
    image_wh = (16, 16)
    box = (2, 3, 11, 14)
    assert raw_bbox_to_patch_indices(
        box, image_wh, geometry=CROP, patch_size=PATCH
    ) == raw_bbox_to_patch_indices(
        box, image_wh, geometry=SQUASH, patch_size=PATCH)
    mask = np.zeros((16, 16), dtype=bool)
    mask[3:14, 2:11] = True
    assert raw_mask_to_patch_indices_nearest(
        mask, image_wh, geometry=CROP, patch_size=PATCH
    ) == raw_mask_to_patch_indices_nearest(
        mask, image_wh, geometry=SQUASH, patch_size=PATCH)
