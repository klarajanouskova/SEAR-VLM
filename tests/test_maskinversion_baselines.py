"""Unit tests for ``maskinversion.baselines``.

CPU-only, no network, no HF model loads — a minimal fake ``BaseVLM`` stand-in
(``FakeVLM``) exercises exactly the surface the baselines touch
(``encode_image`` / ``get_patch_tokens`` / ``encode_region`` / ``patch_size``
/ ``image_size`` / ``processor.image_processor.image_mean``).

Covers:

- every baseline in ``BASELINES`` returns a unit-norm 1-D tensor;
- every mask-taking baseline raises ``ValueError`` on an empty mask;
- ``_mask_bbox`` / ``_expand_bbox`` pixel-bbox math;
- ``_apply_mean_fill`` (masked_crop's pixel helper) fills the background and
  leaves the foreground untouched, and ``masked_crop`` actually changes the
  embedding vs. ``global_embedding``;
- ``_fgvp_composite`` keeps the masked region pixel-identical and changes
  the background;
- ``_draw_red_circle`` draws non-original (red) pixels near the bbox
  boundary and leaves the image centre untouched;
- ``crop`` with ``context=0`` equals ``crop_embed`` on the raw mask bbox;
- ``masked_pool`` pools exactly the patch indices ``mask_to_patch_indices``
  produces, and raises when no patch survives thresholding.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from maskinversion import baselines
from maskinversion.baselines import BASELINES
from pooling.crop_pooling import crop_embed
from regions.patch_mapping import mask_to_patch_indices


# ---------------------------------------------------------------------------
# Fake BaseVLM
# ---------------------------------------------------------------------------

class _FakeImageProcessor:
    image_mean = [0.5, 0.5, 0.5]


class _FakeProcessor:
    def __init__(self):
        self.image_processor = _FakeImageProcessor()


class FakeVLM:
    """Minimal ``BaseVLM`` stand-in — deterministic, no torch model.

    ``encode_image`` derives a unit-norm embedding from the image's own
    (resized) pixels, so different pixel content reliably produces different
    embeddings. ``get_patch_tokens`` splits the resized image into a
    ``patch_size``-grid and mean-pools RGB per patch. ``encode_region``
    records the last call's indices/tokens so ``masked_pool`` tests can
    assert on exactly what was pooled.
    """

    def __init__(self, image_size: int = 16, patch_size: int = 4):
        self.image_size = image_size
        self.patch_size = patch_size
        self.processor = _FakeProcessor()
        self.last_encode_region_indices: list[int] | None = None
        self.last_encode_region_patch_tokens: torch.Tensor | None = None

    def _resized_array(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        return np.asarray(resized, dtype=np.float32) / 255.0

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        arr = self._resized_array(image)
        vec = torch.from_numpy(arr.reshape(-1).copy())
        return F.normalize(vec, dim=0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        arr = self._resized_array(image)
        grid = self.image_size // self.patch_size
        tokens = np.zeros((grid * grid, 3), dtype=np.float32)
        for r in range(grid):
            for c in range(grid):
                patch = arr[
                    r * self.patch_size : (r + 1) * self.patch_size,
                    c * self.patch_size : (c + 1) * self.patch_size,
                ]
                tokens[r * grid + c] = patch.reshape(-1, 3).mean(axis=0)
        return torch.from_numpy(tokens)

    def encode_region(self, patch_tokens: torch.Tensor, indices: list[int]) -> torch.Tensor:
        self.last_encode_region_indices = list(indices)
        self.last_encode_region_patch_tokens = patch_tokens
        selected = patch_tokens[indices]
        pooled = selected.mean(dim=0)
        return F.normalize(pooled, dim=0)


@pytest.fixture
def fake_model() -> FakeVLM:
    return FakeVLM(image_size=16, patch_size=4)


# ---------------------------------------------------------------------------
# Test image helpers
# ---------------------------------------------------------------------------

def _solid_image(size: int, color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (size, size), color=color)


def _gradient_image(size: int) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    ramp = np.linspace(0, 255, size, dtype=np.uint8)
    arr[:, :, 0] = ramp[np.newaxis, :]
    arr[:, :, 1] = ramp[:, np.newaxis]
    arr[:, :, 2] = 128
    return Image.fromarray(arr, mode="RGB")


def _split_image(size: int, left: tuple[int, int, int], right: tuple[int, int, int]) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, : size // 2] = left
    arr[:, size // 2 :] = right
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Registry / shape / unit-norm
# ---------------------------------------------------------------------------

def test_baselines_registry_keys():
    assert set(BASELINES) == {
        "global", "crop", "masked_crop", "fgvp_blur", "red_circle", "masked_pool"
    }


def test_all_baselines_return_unit_norm_1d(fake_model):
    image = _gradient_image(24)
    mask = np.zeros((24, 24), dtype=bool)
    mask[4:20, 6:18] = True
    for name, fn in BASELINES.items():
        emb = fn(fake_model, image, mask)
        assert emb.dim() == 1, f"{name}: expected a 1-D embedding, got shape {tuple(emb.shape)}"
        assert torch.isfinite(emb).all(), f"{name}: non-finite embedding"
        assert abs(emb.norm().item() - 1.0) < 1e-4, f"{name}: not unit-norm ({emb.norm().item()})"


def test_empty_mask_raises_for_every_masked_baseline(fake_model):
    image = _gradient_image(24)
    mask = np.zeros((24, 24), dtype=bool)
    for name in ("crop", "masked_crop", "fgvp_blur", "red_circle", "masked_pool"):
        with pytest.raises(ValueError):
            BASELINES[name](fake_model, image, mask)


def test_global_embedding_matches_encode_image(fake_model):
    image = _gradient_image(20)
    assert torch.equal(
        baselines.global_embedding(fake_model, image),
        fake_model.encode_image(image),
    )


# ---------------------------------------------------------------------------
# _mask_bbox / _expand_bbox
# ---------------------------------------------------------------------------

def test_mask_bbox_basic():
    mask = np.zeros((10, 12), dtype=bool)
    mask[3:7, 2:9] = True
    assert baselines._mask_bbox(mask) == (2, 3, 9, 7)


def test_mask_bbox_empty_raises():
    mask = np.zeros((10, 12), dtype=bool)
    with pytest.raises(ValueError, match="empty"):
        baselines._mask_bbox(mask)


def test_mask_bbox_accepts_torch_tensor():
    mask = torch.zeros((10, 10), dtype=torch.bool)
    mask[1:4, 2:5] = True
    assert baselines._mask_bbox(mask) == (2, 1, 5, 4)


def test_expand_bbox_zero_context_is_identity():
    bbox = (5, 6, 15, 20)
    assert baselines._expand_bbox(bbox, 0.0, (40, 40)) == bbox


def test_expand_bbox_clamps_to_image():
    bbox = (0, 0, 10, 10)
    assert baselines._expand_bbox(bbox, 1.0, (12, 12)) == (0, 0, 12, 12)


# ---------------------------------------------------------------------------
# masked_crop / _apply_mean_fill
# ---------------------------------------------------------------------------

def test_processor_mean_fill_siglip_like(fake_model):
    # image_mean = [0.5, 0.5, 0.5] -> 127.5 -> banker's rounding -> 128.
    assert baselines._processor_mean_fill(fake_model) == (128, 128, 128)


def test_apply_mean_fill_replaces_background_only():
    size = 10
    image = Image.new("RGB", (size, size), color=(255, 255, 0))
    mask = np.zeros((size, size), dtype=bool)
    mask[2:6, 2:6] = True
    fill = (10, 20, 30)
    filled = baselines._apply_mean_fill(image, mask, fill)
    arr = np.array(filled)
    assert np.all(arr[mask] == (255, 255, 0))
    assert np.all(arr[~mask] == fill)


def test_masked_crop_replaces_background_and_changes_embedding(fake_model):
    size = 20
    image = Image.new("RGB", (size, size), color=(255, 255, 0))  # bright background
    mask = np.zeros((size, size), dtype=bool)
    mask[5:15, 5:15] = True

    fill = baselines._processor_mean_fill(fake_model)
    filled = baselines._apply_mean_fill(image, mask, fill)
    arr = np.array(filled)
    assert np.all(arr[mask] == (255, 255, 0))   # original pixels inside the mask
    assert np.all(arr[~mask] == fill)            # fill colour outside the mask

    global_emb = baselines.global_embedding(fake_model, image)
    masked_emb = baselines.masked_crop(fake_model, image, mask, crop_to_bbox=False)
    assert not torch.allclose(global_emb, masked_emb, atol=1e-4)


# ---------------------------------------------------------------------------
# fgvp_blur / _fgvp_composite
# ---------------------------------------------------------------------------

def test_fgvp_composite_keeps_mask_identical_and_changes_background():
    size = 40
    image = _split_image(size, left=(255, 0, 0), right=(0, 0, 255))
    mask = np.zeros((size, size), dtype=bool)
    mask[:, : size // 2] = True  # left (red) half is foreground

    composite = baselines._fgvp_composite(image, mask, blur_radius=5.0)
    orig = np.array(image)
    comp = np.array(composite)

    assert np.array_equal(comp[mask], orig[mask])           # foreground pixel-identical
    assert not np.array_equal(comp[~mask], orig[~mask])     # background changed (blur bleeds over the seam)


def test_fgvp_composite_empty_mask_raises():
    image = _solid_image(10, (1, 2, 3))
    mask = np.zeros((10, 10), dtype=bool)
    with pytest.raises(ValueError):
        baselines._fgvp_composite(image, mask, blur_radius=5.0)


# ---------------------------------------------------------------------------
# red_circle / _draw_red_circle
# ---------------------------------------------------------------------------

def test_red_circle_draws_near_boundary_leaves_centre_untouched():
    size = 40
    bg = (200, 200, 200)
    image = Image.new("RGB", (size, size), color=bg)
    mask = np.zeros((size, size), dtype=bool)
    mask[2:10, 2:10] = True  # small square near the top-left corner

    canvas = baselines._draw_red_circle(image, mask, width_frac=0.05, color=(255, 0, 0))
    arr = np.array(canvas)

    bbox = baselines._mask_bbox(mask)
    x1, y1, x2, y2 = baselines._expand_bbox(bbox, 0.1, image.size)
    region = arr[max(0, y1 - 2) : y2 + 2, max(0, x1 - 2) : x2 + 2]
    assert np.any(np.all(region == np.array([255, 0, 0]), axis=-1))

    cy, cx = size // 2, size // 2
    assert tuple(arr[cy, cx]) == bg


# ---------------------------------------------------------------------------
# crop
# ---------------------------------------------------------------------------

def test_crop_context_zero_equals_crop_embed(fake_model):
    image = _gradient_image(24)
    mask = np.zeros((24, 24), dtype=bool)
    mask[5:15, 6:18] = True

    bbox = baselines._mask_bbox(mask)
    expected = crop_embed(fake_model, image, bbox)
    got = baselines.crop(fake_model, image, mask, context=0.0)
    assert torch.allclose(got, expected, atol=1e-6)


def test_crop_with_context_uses_expanded_bbox(fake_model):
    image = _gradient_image(24)
    mask = np.zeros((24, 24), dtype=bool)
    mask[8:16, 8:16] = True

    bbox = baselines._mask_bbox(mask)
    expanded = baselines._expand_bbox(bbox, 0.5, image.size)
    assert expanded != bbox  # sanity: context actually grows the box

    expected = crop_embed(fake_model, image, expanded)
    got = baselines.crop(fake_model, image, mask, context=0.5)
    assert torch.allclose(got, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# masked_pool
# ---------------------------------------------------------------------------

def test_masked_pool_uses_mask_to_patch_indices(fake_model):
    image = _gradient_image(32)
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 8:24] = True

    baselines.masked_pool(fake_model, image, mask, threshold=0.5)
    expected = mask_to_patch_indices(
        mask, fake_model.image_size, fake_model.patch_size, threshold=0.5
    )
    assert expected  # sanity: some patches survive thresholding
    assert fake_model.last_encode_region_indices == expected


def test_masked_pool_no_surviving_patch_raises(fake_model):
    size = fake_model.image_size
    mask = np.zeros((size, size), dtype=bool)
    mask[0, 0] = True  # a single pixel covers 1/16 of its patch (< 0.5 threshold)
    image = _solid_image(size, (10, 10, 10))
    with pytest.raises(ValueError, match="no patch"):
        baselines.masked_pool(fake_model, image, mask)


class _FakeCropImageProcessor:
    """CLIP-style processor surface: shortest-edge resize + center crop."""

    image_mean = [0.5, 0.5, 0.5]
    do_center_crop = True
    crop_size = {"height": 16, "width": 16}
    size = {"shortest_edge": 16}


def test_masked_pool_center_crop_geometry(fake_model):
    """Regression: with a center-cropping processor the pooled patch bag
    must live in the CROP's coordinate frame, not the squash frame.

    Landscape 32x16 image, 16px input: the crop shows raw x in [8, 24). A
    mask at raw x [8, 16) is the crop's left half -> grid cols 0-1; the
    pre-fix squash assumption pooled cols 1 only (bag [1, 5])."""
    fake_model.processor.image_processor = _FakeCropImageProcessor()
    image = Image.new("RGB", (32, 16), (100, 100, 100))
    mask = np.zeros((16, 32), dtype=bool)
    mask[0:8, 8:16] = True

    baselines.masked_pool(fake_model, image, mask, threshold=0.5)
    assert fake_model.last_encode_region_indices == [0, 1, 4, 5]
    # The squash mapping of the same mask — what the pre-fix code pooled.
    assert mask_to_patch_indices(mask, 16, 4, threshold=0.5) == [1, 5]
