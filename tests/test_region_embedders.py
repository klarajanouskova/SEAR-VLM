"""Model-native region readouts (``alpha`` / ``mask_inversion``) on the four
readout-axis dense tasks — CPU-only, synthetic fixtures, no real backbone.

Covers the properties that make this axis trustworthy:

- the readouts are wired into ``refexp_rec`` / ``refexp_mask_cls`` /
  ``lvis_region_recognition`` / ``fg_ovd_ranking`` and are *actually used*
  (the embedding a row scores comes from the embedder, not the patch bag);
- **MaskInversion runs ONCE per image with ALL of that image's masks** — the
  whole cost argument of the method (one trunk capture + one joint optimisation,
  never a loop over regions), asserted on the call count and the ``(R, H, W)``
  mask shape;
- MaskInversion re-enables gradients inside a no-grad task and returns a
  detached embedding, so the task's no-grad contract is unchanged;
- adding the axis moves NO existing number (the patch-bag rows are bit-identical
  with and without a new readout in the same run, and FG-OVD's default keeps its
  historical variant name);
- a readout an encoder cannot serve fails fast, naming both.

Run::

    python -m pytest tests/test_region_embedders.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.dense import region_embedders as re_mod  # noqa: E402
from evaluation.dense.region_embedders import (  # noqa: E402
    REGION_READOUTS,
    RegionEmbedOptions,
    build_region_embedder,
    require_support,
    serves_any_region_readout,
    supports,
)

_DIM = 8
_MI_CFG = {
    "iterations": 3, "lr": 0.1, "alpha": 0.0, "layer_index": -1,
    "image_size": 32, "mask_size": 16, "max_regions": 8,
    "robust_norm_quantile": None,
}


# --------------------------------------------------------------------------- #
# Fakes: an Alpha-CLIP-shaped backbone and a LeGrad-shaped engine
# --------------------------------------------------------------------------- #

class _FakeAlphaTower:
    """``encode_image(pixels, alpha)`` — the batched call the alpha path makes.

    The embedding is a pure function of the ALPHA map (per row-band means), so a
    region's identity is observable in its embedding: a test can tell which
    region an embedding came from, which is what "the readout is actually used"
    needs to be checkable.
    """

    def __init__(self):
        self.calls: list[tuple] = []

    def encode_image(self, pixels, alpha):
        self.calls.append((tuple(pixels.shape), tuple(alpha.shape)))
        bands = alpha[:, 0].mean(dim=-1)                      # (B, S)
        return F.adaptive_avg_pool1d(bands.unsqueeze(1), _DIM).squeeze(1)


class _FakeAlphaVLM:
    """The wrapper surface the alpha capability probe looks for."""

    image_size = 16                       # read by the driver's RegionModel

    def __init__(self):
        self.model = _FakeAlphaTower()

    def alpha_from_mask(self, mask):                          # pragma: no cover
        return mask

    def whole_image_alpha(self, pixel_values):                # pragma: no cover
        return pixel_values[:, :1]


class _StubVLM:
    """Just enough backbone surface for LVIS's map_global / value_pool rows.

    Deliberately NOT a CLIP/SigLIP2 instance, so the mask_inversion capability
    probe (which asks whether ``build_legrad`` has a recipe) says no for a plain
    patch-bag column.
    """

    def pool_with_attention_head_grad(self, gathered, key_padding_mask=None):
        return torch.eye(_DIM)[: gathered.shape[0]].clone()

    def project_patch_tokens(self, tokens, head=None):
        return torch.zeros(tokens.shape[0], _DIM)


class _FakeCapture:
    def __init__(self, num_masks):
        self.num_masks = num_masks


class _FakeEngine:
    """LeGrad-engine stand-in recording the per-image call pattern."""

    def __init__(self):
        self.preprocess_calls = 0
        self.capture_calls: list[int] = []
        self.kwargs: dict = {}

    def preprocess(self, image):
        self.preprocess_calls += 1
        return torch.zeros(1, 3, 32, 32)

    def capture(self, pixel_values, num_masks):
        self.capture_calls.append(int(num_masks))
        return _FakeCapture(num_masks)


class _FakeMiResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


@pytest.fixture()
def mi_spy(monkeypatch):
    """Replace the two MaskInversion seams; return ``(engine, calls)``.

    ``calls`` holds one entry per ``run_mask_inversion`` invocation — the
    batching guarantee is read straight off it.
    """
    engine = _FakeEngine()
    calls: list[dict] = []

    def _engine_factory(vlm, **kwargs):
        engine.kwargs = kwargs
        return engine

    def _run(eng, image, masks, cfg, capture, init_embeddings=None):
        calls.append({
            "masks_shape": tuple(masks.shape),
            "grad_enabled": torch.is_grad_enabled(),
            "capture_masks": capture.num_masks,
            "iterations": cfg.iterations,
            # None for the official recipe, (R, D) for the crop-init variants —
            # what distinguishes `mask_inversion` from `*_cropinit` / `*_adapted`.
            "init_shape": None if init_embeddings is None else tuple(init_embeddings.shape),
            "robust_norm_quantile": cfg.robust_norm_quantile,
        })
        r = masks.shape[0]
        # One-hot per region so a region's embedding identifies it downstream.
        emb = torch.eye(_DIM)[torch.arange(r) % _DIM].clone().requires_grad_(True)
        return _FakeMiResult(emb)

    monkeypatch.setattr(re_mod, "_legrad_engine", _engine_factory)
    monkeypatch.setattr(re_mod, "_mask_inversion", _run)
    return engine, calls


# --------------------------------------------------------------------------- #
# Fake encoder columns
# --------------------------------------------------------------------------- #

class _BaseStubEncoder:
    """The common scoring surface every stub column needs."""

    device = torch.device("cpu")
    image_size, patch_size, grid_size = 16, 8, 2

    def __init__(self, name: str, table: dict | None = None):
        self.name = name
        self.table = table or {}

    def text_features(self, texts):
        return torch.stack([self.table[t] for t in texts])

    def score(self, img, txt):
        return F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T


class _PatchBagEncoder(_BaseStubEncoder):
    """Serves the patch-bag readouts; region *i* embeds to one-hot(i)."""

    def __init__(self, name: str, table: dict | None = None):
        super().__init__(name, table)
        self.vlm = _StubVLM()
        self.n_forward = 0

    def patch_tokens(self, pix):
        self.n_forward += 1
        return torch.zeros(1, self.grid_size ** 2, _DIM)

    def region_pool(self, tokens, pad, mask, image_idx):
        return torch.eye(_DIM)[: pad.shape[0]].clone()

    def dense_patch_features(self, tokens):
        return torch.zeros(self.grid_size ** 2, _DIM)

    def global_image_features(self, pix):
        return torch.eye(_DIM)[: pix.shape[0]].clone()


class _AlphaEncoder(_BaseStubEncoder):
    """Alpha-CLIP-shaped column: the alpha channel is its ONLY region path."""

    def __init__(self, name="alphaclip", table=None):
        super().__init__(name, table)
        self.vlm = _FakeAlphaVLM()


class _MaskInversionEncoder(_PatchBagEncoder):
    """Patch-bag column that ALSO declares the mask_inversion readout.

    ``region_readouts`` is the documented duck-typed escape hatch: a stub cannot
    be an ``isinstance`` of the real CLIP / SigLIP2 wrappers the LeGrad recipes
    are registered for.
    """

    region_readouts = ("region_pool", "gap", "crop", "map_global", "value_pool",
                       "mask_inversion")


def _stub_transform(enc):
    return lambda image: torch.zeros(3, enc.image_size, enc.image_size)


class _Region:
    """Minimal region: a normalised box plus an optional mask."""

    def __init__(self, box, mask=None):
        self.box_xywh_norm = box
        self.mask = mask


def _mask(h=8, w=8, rows=slice(0, 4)):
    m = np.zeros((h, w), dtype=bool)
    m[rows] = True
    return m


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #

class TestOptions:
    def test_no_block_is_fine_without_a_native_readout(self):
        opts = RegionEmbedOptions.from_config(None, ["region_pool", "crop"])
        assert opts.mask_inversion is None

    def test_mask_inversion_without_hyperparameters_raises(self):
        with pytest.raises(ValueError, match="refusing to invent"):
            RegionEmbedOptions.from_config(None, ["mask_inversion"])
        with pytest.raises(ValueError, match="refusing to invent"):
            RegionEmbedOptions.from_config({"alpha_batch_size": 4}, ["mask_inversion"])

    def test_missing_hyperparameter_names_itself(self):
        block = {k: v for k, v in _MI_CFG.items() if k != "lr"}
        with pytest.raises(ValueError, match="lr"):
            RegionEmbedOptions.from_config({"mask_inversion": block}, ["mask_inversion"])

    def test_null_quantile_is_explicit_not_missing(self):
        # `robust_norm_quantile: null` selects the official min-max normalisation
        # — an explicit choice, so the key must be PRESENT and may be None.
        opts = RegionEmbedOptions.from_config({"mask_inversion": _MI_CFG},
                                              ["mask_inversion"])
        assert opts.mask_inversion.robust_norm_quantile is None
        assert opts.mask_inversion.iterations == 3
        assert opts.mask_inversion.fast_decomposition is False

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError, match="unknown key"):
            RegionEmbedOptions.from_config({"alpha": {}}, ["alpha"])


# --------------------------------------------------------------------------- #
# Capability
# --------------------------------------------------------------------------- #

class TestCapability:
    def test_alpha_needs_an_alpha_backbone(self):
        assert supports(_AlphaEncoder(), "alpha")
        assert not supports(_PatchBagEncoder("siglip"), "alpha")

    def test_patch_bag_readouts_need_the_dense_region_surface(self):
        assert supports(_PatchBagEncoder("siglip"), "region_pool")
        assert not supports(_AlphaEncoder(), "region_pool")

    def test_an_adapter_without_a_region_path_is_rejected(self):
        # THE bug this predicate exists for: Encoder.region_pool is a plain
        # method, so `hasattr` says yes for every column and an adapter that
        # never overrides pool_regions_from_tokens (Alpha-CLIP's) only blew up at
        # the first forward. The adapter, not the method, is the honest probe.
        from models.finetune_adapter import FinetuneAdapter

        class _NoRegionAdapter:
            pool_regions_from_tokens = FinetuneAdapter.pool_regions_from_tokens

        column = _PatchBagEncoder("no-region")
        column.adapter = _NoRegionAdapter()
        assert not supports(column, "region_pool")

    def test_declared_readouts_win(self):
        enc = _MaskInversionEncoder("siglip")
        assert supports(enc, "mask_inversion")
        assert not supports(enc, "alpha")

    def test_task_gate_admits_an_alpha_only_column(self):
        # The point of the widened gate: an Alpha-CLIP column belongs in the
        # refexp / LVIS / FG-OVD tables even though it serves no patch-bag readout.
        assert serves_any_region_readout(_AlphaEncoder())
        assert serves_any_region_readout(_PatchBagEncoder("siglip"))

    def test_require_support_names_encoder_and_readout(self):
        with pytest.raises(ValueError, match="'siglip'.*'alpha'"):
            require_support(_PatchBagEncoder("siglip"), "alpha")
        with pytest.raises(ValueError, match="'alphaclip'.*'region_pool'"):
            require_support(_AlphaEncoder(), "region_pool")

    def test_build_rejects_an_unknown_readout(self):
        with pytest.raises(ValueError, match="unknown region embedder"):
            build_region_embedder(_AlphaEncoder(), "blur",
                                  options=RegionEmbedOptions())


# --------------------------------------------------------------------------- #
# Alpha embedder
# --------------------------------------------------------------------------- #

class TestAlphaEmbedder:
    def _embed(self, regions, *, use_masks=True, batch_size=16):
        enc = _AlphaEncoder()
        embedder = build_region_embedder(
            enc, "alpha",
            options=RegionEmbedOptions(alpha_batch_size=batch_size),
            transform=_stub_transform(enc),
        )
        return enc, embedder(Image.new("RGB", (8, 8)), regions, use_masks=use_masks)

    def test_shape_and_one_forward_item_per_region(self):
        regions = [_Region((0.0, 0.0, 0.5, 0.5)), _Region((0.5, 0.5, 0.5, 0.5))]
        enc, feats = self._embed(regions)
        assert feats.shape == (2, _DIM)
        # One batched forward, batch = R, pixels broadcast, one alpha per region.
        assert enc.vlm.model.calls == [((2, 3, 16, 16), (2, 1, 16, 16))]

    def test_regions_get_distinct_embeddings(self):
        # Top-half vs bottom-half boxes must not collapse: the alpha map IS the
        # conditioning, so identical embeddings would mean it never reached the
        # tower.
        regions = [_Region((0.0, 0.0, 1.0, 0.5)), _Region((0.0, 0.5, 1.0, 0.5))]
        _, feats = self._embed(regions)
        assert not torch.allclose(feats[0], feats[1])

    def test_masks_are_used_when_available_and_ignored_for_box_conditioning(self):
        # Same box, different mask: the `mask` source must see the mask and the
        # `box` source must not — that is what makes LVIS/FG-OVD's box-vs-mask
        # comparison meaningful for this readout too.
        region = _Region((0.0, 0.0, 1.0, 1.0), mask=_mask())
        _, with_mask = self._embed([region], use_masks=True)
        _, box_only = self._embed([region], use_masks=False)
        assert not torch.allclose(with_mask[0], box_only[0])

    def test_batching_is_capped_but_the_result_is_unchanged(self):
        regions = [_Region((0.0, i / 4, 1.0, 0.25)) for i in range(4)]
        big_enc, big = self._embed(regions, batch_size=16)
        small_enc, small = self._embed(regions, batch_size=2)
        assert torch.allclose(big, small)
        assert len(big_enc.vlm.model.calls) == 1
        assert len(small_enc.vlm.model.calls) == 2


# --------------------------------------------------------------------------- #
# masked_crop_alpha — the published region protocol, pinned to upstream's code
# --------------------------------------------------------------------------- #

def _upstream_masked_crop(image: np.ndarray, bbox_xywh, bi_mask: np.ndarray, scale: float):
    """Alpha-CLIP's ``masked_crop`` + ``crop``, merged into one function.

    From ``train/dataset/mask_image_test.py`` of
    https://github.com/SunzeY/AlphaCLIP (Apache-2.0, see
    ``models/_alpha_clip/LICENSE``).
    It is the reference our :func:`_masked_crop_rect` claims to reproduce, so it
    is checked in as executable rather than paraphrased in a comment. Deliberately
    not cleaned up: its ``int()`` truncations and its asymmetric ``-1`` on the
    right/bottom clamp are the behaviour under test.
    """
    image = np.pad(image, ((600, 600), (600, 600), (0, 0)), "constant", constant_values=255)
    bi_mask = np.pad(bi_mask, ((600, 600), (600, 600)), "constant", constant_values=0)
    bbox_xywh = np.array(bbox_xywh, dtype=float)
    bbox_xywh[:2] += 600

    tl_x, tl_y = int(bbox_xywh[0]), int(bbox_xywh[1])
    w = int(bbox_xywh[2]) if int(bbox_xywh[2]) > 0 else 1
    h = int(bbox_xywh[3]) if int(bbox_xywh[3]) > 0 else 1
    image_h, image_w = image.shape[:2]
    r = max(h, w)
    tl_x -= (r - w) / 2
    tl_y -= (r - h) / 2
    half_scale = (scale - 1.0) / 2
    w_l = int(tl_x - half_scale * r) if (tl_x - half_scale * r) > 0 else 0
    w_r = int(tl_x + (1 + half_scale) * r) if (tl_x + (1 + half_scale) * r) < image_w else image_w - 1
    h_t = int(tl_y - half_scale * r) if (tl_y - half_scale * r) > 0 else 0
    h_b = int(tl_y + (1 + half_scale) * r) if (tl_y + (1 + half_scale) * r) < image_h else image_h - 1
    return image[h_t:h_b, w_l:w_r, :], bi_mask[h_t:h_b, w_l:w_r]


class TestMaskedCropAlphaGeometry:
    """The crop rect must be upstream's, pixel for pixel.

    This readout exists to make a cell comparable to Alpha-CLIP's
    published region-recognition tables; a crop that differs by a pixel of scale
    quietly forfeits that, and nothing downstream would notice.
    """

    def _ours(self, arr: np.ndarray, mask: np.ndarray, box_px, scale: float):
        from evaluation.dense.alphaclip_region.runner import _masked_crop_rect

        h, w = arr.shape[:2]
        bx, by, bw, bh = box_px
        x0, y0, x1, y1 = _masked_crop_rect((bx / w, by / h, bw / w, bh / h), w, h, scale)
        canvas = np.full((y1 - y0, x1 - x0, 3), 255, dtype=arr.dtype)
        m = np.zeros((y1 - y0, x1 - x0), dtype=mask.dtype)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]
            m[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = mask[sy0:sy1, sx0:sx1]
        return canvas, m

    def test_matches_upstream_on_random_boxes(self):
        from evaluation.dense.alphaclip_region.runner import MASKED_CROP_SCALE

        rng = np.random.default_rng(0)
        for _ in range(200):
            w, h = int(rng.integers(60, 900)), int(rng.integers(60, 900))
            arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            mask = (rng.random((h, w)) > 0.5).astype(np.uint8)
            bw, bh = float(rng.integers(1, w)), float(rng.integers(1, h))
            box = (float(rng.integers(0, w - int(bw) + 1)),
                   float(rng.integers(0, h - int(bh) + 1)), bw, bh)

            up_img, up_msk = _upstream_masked_crop(arr, box, mask, MASKED_CROP_SCALE)
            our_img, our_msk = self._ours(arr, mask, box, MASKED_CROP_SCALE)
            assert np.array_equal(up_img, our_img), f"pixels differ for {box} in {w}x{h}"
            assert np.array_equal(up_msk, our_msk), f"mask differs for {box} in {w}x{h}"

    def test_crop_is_square_and_15x_the_long_side(self):
        from evaluation.dense.alphaclip_region.runner import _masked_crop_rect

        x0, y0, x1, y1 = _masked_crop_rect((0.4, 0.4, 0.1, 0.2), 1000, 1000, 1.5)
        assert (x1 - x0, y1 - y0) == (300, 300)   # 1.5 * max(100, 200)

    def test_crop_overhangs_the_border_rather_than_clamping(self):
        # A box in the corner must still yield the full square — upstream pads
        # instead of shrinking, and a clamped rect would change the region's
        # scale inside the frame.
        from evaluation.dense.alphaclip_region.runner import _masked_crop_rect

        x0, y0, x1, y1 = _masked_crop_rect((0.0, 0.0, 0.2, 0.2), 500, 500, 1.5)
        assert (x0, y0) == (-25, -25) and (x1 - x0, y1 - y0) == (150, 150)

    @staticmethod
    def _tf(size: int):
        def t(im):
            arr = np.asarray(im.convert("RGB").resize((size, size))).copy()
            return torch.from_numpy(arr).permute(2, 0, 1).float()
        return t

    def test_mask_in_a_foreign_frame_falls_back_to_the_box(self):
        """A mask whose frame is not the image's must degrade to the box rect.

        SACo-Gold ``crowded_a`` carries one image whose entry declares 1200x600
        while the JPEG on disk is 600x1200 (no EXIF), with the RLE encoded in that
        same transposed frame. ``_conform_mask`` cannot catch it — the mask agrees
        with the DECLARED size — so it reached this readout, where indexing it with
        the image's pixel coordinates raised a shape error mid-run. Stretching it
        onto the image frame would fabricate GT, so the region must fall back to
        the same box rectangle a maskless dataset gets.
        """
        from evaluation.dense.alphaclip_region.runner import _masked_crop_alpha_pair

        size, box = 16, (0.2, 0.2, 0.4, 0.4)
        image = Image.new("RGB", (60, 120))            # w=60, h=120 -> mask (120, 60)
        foreign = np.ones((60, 120), dtype=bool)       # the TRANSPOSED frame

        pix_f, alpha_f = _masked_crop_alpha_pair(
            image, foreign, box, size=size, transform=self._tf(size))
        pix_b, alpha_b = _masked_crop_alpha_pair(
            image, None, box, size=size, transform=self._tf(size))
        assert torch.equal(pix_f, pix_b)
        assert torch.equal(alpha_f, alpha_b)

    def test_matching_frame_still_uses_the_mask(self):
        """The guard must not fire on well-formed data — 99.998% of regions."""
        from evaluation.dense.alphaclip_region.runner import _masked_crop_alpha_pair

        size, box = 16, (0.2, 0.2, 0.4, 0.4)
        image = Image.new("RGB", (60, 120))
        mask = np.zeros((120, 60), dtype=bool)         # correct frame, (h, w)
        mask[24:72, 12:36] = True

        _, alpha_m = _masked_crop_alpha_pair(
            image, mask, box, size=size, transform=self._tf(size))
        _, alpha_b = _masked_crop_alpha_pair(
            image, None, box, size=size, transform=self._tf(size))
        assert not torch.equal(alpha_m, alpha_b)


class TestMaskedCropAlphaEmbedder:
    def _embed(self, regions, *, use_masks=True, batch_size=16):
        enc = _AlphaEncoder()
        embedder = build_region_embedder(
            enc, "masked_crop_alpha",
            options=RegionEmbedOptions(alpha_batch_size=batch_size),
            transform=_stub_transform(enc),
        )
        return enc, embedder(Image.new("RGB", (8, 8)), regions, use_masks=use_masks)

    def test_shape_and_pixels_vary_per_region(self):
        regions = [_Region((0.0, 0.0, 0.5, 0.5)), _Region((0.5, 0.5, 0.5, 0.5))]
        enc, feats = self._embed(regions)
        assert feats.shape == (2, _DIM)
        # Unlike `alpha`, the crop moves with the box, so nothing is broadcast:
        # both the pixels and the alpha carry a batch dim of R.
        assert enc.vlm.model.calls == [((2, 3, 16, 16), (2, 1, 16, 16))]

    def test_differs_from_the_full_frame_alpha_readout(self):
        # The whole point: same region, same weights, different conditioning.
        region = _Region((0.1, 0.1, 0.3, 0.3), mask=_mask())
        enc = _AlphaEncoder()
        opts = RegionEmbedOptions(alpha_batch_size=8)
        image = Image.new("RGB", (8, 8))
        alpha = build_region_embedder(enc, "alpha", options=opts,
                                      transform=_stub_transform(enc))
        cropped = build_region_embedder(enc, "masked_crop_alpha", options=opts,
                                        transform=_stub_transform(enc))
        assert not torch.allclose(alpha(image, [region], use_masks=True),
                                  cropped(image, [region], use_masks=True))

    def test_batching_is_capped_but_the_result_is_unchanged(self):
        regions = [_Region((0.0, i / 4, 1.0, 0.25)) for i in range(4)]
        big_enc, big = self._embed(regions, batch_size=16)
        small_enc, small = self._embed(regions, batch_size=2)
        assert torch.allclose(big, small)
        assert len(big_enc.vlm.model.calls) == 1
        assert len(small_enc.vlm.model.calls) == 2

    def test_needs_an_alpha_channel_like_the_alpha_readout(self):
        assert not supports(_PatchBagEncoder("patchbag"), "masked_crop_alpha")
        assert supports(_AlphaEncoder(), "masked_crop_alpha")


# --------------------------------------------------------------------------- #
# MaskInversion embedder — the batching guarantee
# --------------------------------------------------------------------------- #

class TestMaskInversionBatching:
    def _embedder(self, **overrides):
        opts = RegionEmbedOptions.from_config(
            {"mask_inversion": {**_MI_CFG, **overrides}}, ["mask_inversion"],
        )
        return build_region_embedder(_MaskInversionEncoder("siglip"),
                                     "mask_inversion", options=opts)

    def test_one_call_per_image_with_every_mask(self, mi_spy):
        engine, calls = mi_spy
        embedder = self._embedder()
        regions = [_Region((0.0, 0.0, 0.5, 0.5), mask=_mask()) for _ in range(5)]
        feats = embedder(Image.new("RGB", (8, 8)), regions, use_masks=True)
        assert feats.shape == (5, _DIM)
        # THE contract: one trunk capture + one joint optimisation for the whole
        # image, with all R masks in a single (R, H, W) batch — not R calls.
        assert len(calls) == 1
        assert calls[0]["masks_shape"] == (5, 16, 16)   # mask_size from the config
        assert engine.preprocess_calls == 1
        assert engine.capture_calls == [5]

    def test_two_images_are_two_calls_but_one_engine(self, mi_spy):
        engine, calls = mi_spy
        embedder = self._embedder()
        regions = [_Region((0.0, 0.0, 1.0, 1.0), mask=_mask()) for _ in range(2)]
        for _ in range(3):
            embedder(Image.new("RGB", (8, 8)), regions, use_masks=True)
        assert [c["masks_shape"][0] for c in calls] == [2, 2, 2]
        assert engine.preprocess_calls == 3      # per image ...
        assert engine.kwargs                     # ... off ONE engine build

    def test_crowded_images_chunk_but_still_share_one_preprocess(self, mi_spy):
        engine, calls = mi_spy
        embedder = self._embedder(max_regions=2)
        regions = [_Region((0.0, 0.0, 1.0, 1.0), mask=_mask()) for _ in range(5)]
        feats = embedder(Image.new("RGB", (8, 8)), regions, use_masks=True)
        assert feats.shape == (5, _DIM)
        assert [c["masks_shape"][0] for c in calls] == [2, 2, 1]
        assert engine.preprocess_calls == 1

    def test_runs_and_detaches_inside_a_no_grad_caller(self, mi_spy):
        _engine, calls = mi_spy
        embedder = self._embedder()
        regions = [_Region((0.0, 0.0, 1.0, 1.0), mask=_mask())]
        with torch.no_grad():                     # every task-facing caller
            feats = embedder(Image.new("RGB", (8, 8)), regions, use_masks=True)
        assert calls[0]["grad_enabled"] is True   # the optimisation got its grads
        assert not feats.requires_grad            # ... and the caller gets none

    def test_hyperparameters_reach_the_optimiser(self, mi_spy):
        engine, calls = mi_spy
        embedder = self._embedder(iterations=7, image_size=64, layer_index=-2)
        embedder(Image.new("RGB", (8, 8)),
                 [_Region((0.0, 0.0, 1.0, 1.0), mask=_mask())], use_masks=True)
        assert calls[0]["iterations"] == 7
        assert engine.kwargs == {"layer_index": -2, "image_size": 64}

    def test_box_only_conditioning_still_produces_a_nonempty_target(self, mi_spy):
        # A region with no mask (or `box` conditioning) falls back to the box
        # rectangle; run_mask_inversion RAISES on an all-zero target, so this is
        # the guard that keeps a maskless dataset runnable.
        _engine, calls = mi_spy
        embedder = self._embedder()
        embedder(Image.new("RGB", (8, 8)),
                 [_Region((0.4, 0.4, 0.01, 0.01))], use_masks=False)
        assert calls[0]["masks_shape"] == (1, 16, 16)


# --------------------------------------------------------------------------- #
# refexp: both protocols
# --------------------------------------------------------------------------- #

from evaluation.dense.cache import FeatureCache  # noqa: E402
from evaluation.dense.refexp.samples_refexp import (  # noqa: E402
    CandidateRegion,
    RefExpression,
    RefExpSample,
)


class _StubCache(FeatureCache):
    """Real cache, synthetic pixels — the fixtures carry no image files."""

    def transform(self, encoder):
        return _stub_transform(encoder)

    def image(self, sample):
        return Image.new("RGB", (8, 8))


def _refexp_samples(with_masks: bool):
    cands = [
        CandidateRegion(region_id=1, box_xywh_norm=(0.0, 0.0, 1.0, 0.5),
                        mask=_mask(rows=slice(0, 4)) if with_masks else None),
        CandidateRegion(region_id=2, box_xywh_norm=(0.0, 0.5, 1.0, 0.5),
                        mask=_mask(rows=slice(4, 8)) if with_masks else None),
    ]
    return [RefExpSample(
        image_id="img0", image_path="/nonexistent/img0.jpg", width=8, height=8,
        expressions=[RefExpression(ref_id=0, sentences=["the top thing"],
                                   gt_region_ids=(1,))],
        gt_candidates=cands,
    )]


_REFEXP_TABLE = {"the top thing": torch.eye(_DIM)[0]}


class TestRefExpWiring:
    def _rec(self, encoders, readouts, **kw):
        from evaluation.dense.refexp.rec_runner import task_refexp_rec

        return task_refexp_rec(
            encoders, _refexp_samples(False), "refcoco (val)", cache=_StubCache(),
            candidate_source="gt", readouts=readouts, viz_examples=0, **kw,
        )

    def _mask_cls(self, encoders, readouts, **kw):
        from evaluation.dense.refexp.mask_cls_runner import task_refexp_mask_cls

        return task_refexp_mask_cls(
            encoders, _refexp_samples(True), "PhraseCut (val)", cache=_StubCache(),
            readouts=readouts, viz_examples=0, **kw,
        )

    def test_alpha_is_a_column_of_both_protocols(self):
        alpha = _AlphaEncoder(table=_REFEXP_TABLE)
        rec = self._rec([alpha], ["alpha"])
        assert set(rec.metrics) == {"alphaclip · alpha"}
        assert rec.metrics["alphaclip · alpha"]["n_expressions"] == 1
        mask_cls = self._mask_cls([alpha], ["alpha"])
        assert set(mask_cls.metrics) == {"alphaclip · alpha"}
        # One batched alpha forward per image per protocol. The column has no
        # patch_tokens whatsoever, so a run that reached for the cached tokens on
        # its behalf would have raised rather than reported.
        assert not hasattr(alpha, "patch_tokens")
        assert len(alpha.vlm.model.calls) == 2

    def test_mask_inversion_is_a_column_and_batches_per_image(self, mi_spy):
        _engine, calls = mi_spy
        enc = _MaskInversionEncoder("siglip", table=_REFEXP_TABLE)
        res = self._mask_cls([enc], ["mask_inversion"],
                             readout_options={"mask_inversion": _MI_CFG})
        assert set(res.metrics) == {"siglip · mask_inversion"}
        # One image, two candidate masks, ONE optimisation.
        assert len(calls) == 1 and calls[0]["masks_shape"] == (2, 16, 16)

    def test_existing_readouts_are_bit_identical_beside_a_new_one(self):
        # The no-drift guarantee: adding a column must not perturb the others.
        alone = self._rec([_PatchBagEncoder("siglip", _REFEXP_TABLE)],
                          ["region_pool", "gap"])
        with_new = self._rec(
            [_PatchBagEncoder("siglip", _REFEXP_TABLE),
             _AlphaEncoder(table=_REFEXP_TABLE)],
            ["region_pool", "gap", "alpha"],
        )
        for column in ("siglip · region_pool", "siglip · gap"):
            assert with_new.metrics[column] == alone.metrics[column]
        assert "alphaclip · alpha" in with_new.metrics
        # ... and the incapable pairings are simply absent, not crashing.
        assert "alphaclip · region_pool" not in with_new.metrics
        assert "siglip · alpha" not in with_new.metrics

    def test_pinned_metric_values_for_the_patch_bag_readouts(self):
        # Literal pin, not just self-consistency: the stub selects candidate 0
        # (the gold ann) for the single sentence, so both rows read a perfect 1.0.
        res = self._rec([_PatchBagEncoder("siglip", _REFEXP_TABLE)],
                        ["region_pool", "gap"])
        for column in ("siglip · region_pool", "siglip · gap"):
            assert res.metrics[column]["acc"] == pytest.approx(1.0)
            assert res.metrics[column]["acc_ann"] == pytest.approx(1.0)
            assert res.metrics[column]["n_expressions"] == 1

    def test_unservable_readout_for_every_column_fails_fast(self):
        with pytest.raises(ValueError, match="none of the loaded encoders"):
            self._rec([_PatchBagEncoder("siglip", _REFEXP_TABLE)], ["alpha"])

    def test_unknown_readout_still_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            self._rec([_AlphaEncoder(table=_REFEXP_TABLE)], ["blur"])

    def test_mask_inversion_without_options_fails_before_any_image(self, mi_spy):
        _engine, calls = mi_spy
        enc = _MaskInversionEncoder("siglip", table=_REFEXP_TABLE)
        with pytest.raises(ValueError, match="refusing to invent"):
            self._mask_cls([enc], ["mask_inversion"])
        assert calls == []


# --------------------------------------------------------------------------- #
# LVIS
# --------------------------------------------------------------------------- #

from evaluation.dense.lvis.loader import LvisClass, LvisVocabulary  # noqa: E402
from evaluation.dense.lvis.runner import task_lvis_region_recognition  # noqa: E402


class _LvisInstance:
    def __init__(self, label, box, mask=None):
        self.label = label
        self.box_xywh_norm = box
        self.mask = mask
        self.area = 300.0
        self.iscrowd = False


class _LvisSample:
    image_id = "img0"
    image_path = "/nonexistent/img0.jpg"

    def __init__(self):
        self.instances = [
            _LvisInstance("dog", (0.0, 0.0, 1.0, 0.5), _mask(rows=slice(0, 4))),
            _LvisInstance("cat", (0.0, 0.5, 1.0, 0.5), _mask(rows=slice(4, 8))),
        ]

    def load_image(self):
        return Image.new("RGB", (8, 8))


def _lvis_vocab():
    return LvisVocabulary([
        LvisClass(category_id=1, name="dog", synonyms=("dog",), frequency="f",
                  image_count=10),
        LvisClass(category_id=2, name="cat", synonyms=("cat",), frequency="c",
                  image_count=10),
    ])


class _ClassBankMixin:
    """LVIS encodes class PROMPTS, not raw labels — a positional bank suffices."""

    def text_features(self, prompts):
        return torch.eye(_DIM)[: len(prompts)].clone()


class _LvisAlphaEncoder(_ClassBankMixin, _AlphaEncoder):
    pass


class _LvisPatchEncoder(_ClassBankMixin, _PatchBagEncoder):
    pass


class _LvisMiEncoder(_ClassBankMixin, _MaskInversionEncoder):
    pass


def _run_lvis(encoders, baselines, **kw):
    return task_lvis_region_recognition(
        encoders, [_LvisSample()], "lvis-tiny", _lvis_vocab(),
        cache=_StubCache(), sources=["box", "mask"], mask_threshold=0.25,
        keep_parenthetical=False, template="a photo of a {}.",
        baselines=baselines, viz_examples=0, **kw,
    )


class TestLvisWiring:
    _ALPHA_ROW = "alphaclip · Alpha-CLIP alpha channel"

    def test_alpha_row_appears_per_source(self):
        results = _run_lvis([_LvisAlphaEncoder()], ["alpha"])
        box = next(r for r in results if r.variant == "box")
        mask = next(r for r in results if r.variant == "mask")
        assert self._ALPHA_ROW in box.metrics
        assert self._ALPHA_ROW in mask.metrics
        # region_pool is implicit in this task, and the alpha column cannot serve
        # it — that row is dropped for this column rather than crashing.
        assert "alphaclip · region MAP (conditioned)" not in box.metrics

    def test_box_and_mask_conditioning_each_get_their_own_forward(self):
        # The two sources genuinely condition differently (box rectangle vs the
        # instance mask), so the mask table is not a duplicate of the box one.
        enc = _LvisAlphaEncoder()
        _run_lvis([enc], ["alpha"])
        assert len(enc.vlm.model.calls) == 2      # one batched forward per source

    def test_mask_inversion_row_batches_per_image(self, mi_spy):
        _engine, calls = mi_spy
        results = _run_lvis([_LvisMiEncoder("siglip")], ["mask_inversion"],
                            readout_options={"mask_inversion": _MI_CFG})
        box = next(r for r in results if r.variant == "box")
        assert "siglip · MaskInversion (test-time)" in box.metrics
        # One image x two sources = two optimisations, each over BOTH regions.
        assert [c["masks_shape"] for c in calls] == [(2, 16, 16)] * 2

    def test_existing_rows_are_bit_identical_beside_a_new_one(self):
        alone = _run_lvis([_LvisPatchEncoder("siglip")], ["gap", "map_global"])
        with_new = _run_lvis([_LvisPatchEncoder("siglip"), _LvisAlphaEncoder()],
                             ["gap", "map_global", "alpha"])
        a_box = next(r for r in alone if r.variant == "box").metrics
        n_box = next(r for r in with_new if r.variant == "box").metrics
        for row in ("siglip · region MAP (conditioned)", "siglip · GAP over patches",
                    "siglip · MAP global head (unconditioned)"):
            assert n_box[row] == a_box[row]
        assert self._ALPHA_ROW in n_box

    def test_alpha_only_column_needs_no_trunk_forward(self):
        # An Alpha-CLIP column's adapter has no patch_tokens at all; the runner
        # must not reach for them (nor decode the RLE masks) on its behalf, so a
        # run that completes is itself the assertion.
        alpha = _LvisAlphaEncoder()
        results = _run_lvis([alpha], ["alpha"])
        assert not hasattr(alpha, "patch_tokens")
        assert any(self._ALPHA_ROW in r.metrics for r in results)

    def test_unservable_row_fails_fast(self):
        with pytest.raises(ValueError, match="none of the loaded encoders"):
            _run_lvis([_LvisPatchEncoder("siglip")], ["alpha"])


# --------------------------------------------------------------------------- #
# FG-OVD (the task that had no readout axis at all)
# --------------------------------------------------------------------------- #

from evaluation.dense.fg_ovd.runner import task_fg_ovd_ranking  # noqa: E402


class _FgInstance:
    def __init__(self, label, negatives, box, mask=None):
        self.label = label
        self.negatives = list(negatives)
        self.box_xywh_norm = box
        self.mask = mask


class _FgSample:
    image_id = "color:img0"
    image_path = "/nonexistent/img0.jpg"
    track = "color"

    def __init__(self):
        self.instances = [
            _FgInstance("a red car", ["a blue car"], (0.0, 0.0, 1.0, 0.5),
                        _mask(rows=slice(0, 4))),
            _FgInstance("a white dog", ["a black dog"], (0.0, 0.5, 1.0, 0.5),
                        _mask(rows=slice(4, 8))),
        ]

    def load_image(self):
        return Image.new("RGB", (8, 8))


# The runner encodes the track's captions in sorted() order.
_FG_CAPS = ["a black dog", "a blue car", "a red car", "a white dog"]
_FG_TABLE = {c: torch.eye(_DIM)[i] for i, c in enumerate(_FG_CAPS)}


def _run_fg(encoders, **kw):
    return task_fg_ovd_ranking(
        encoders, [_FgSample()], "FG-OVD (1 tracks)", [], cache=_StubCache(),
        sources=["box"], mask_threshold=0.25, template="{}", viz_examples=0, **kw,
    )


class TestFgOvdReadoutAxis:
    def test_default_keeps_the_historical_variant_and_rows(self):
        # The axis is additive: an existing config passes no `readouts`, gets the
        # one region_pool table, and its variant is still the bare source — so no
        # metrics.json key or prediction-store path moves.
        res = _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)])
        assert len(res) == 1
        assert res[0].variant == "box"
        assert set(res[0].metrics) == {"siglip · Color", "siglip · macro (1 tracks)"}

    def test_explicit_default_readout_is_the_same_table(self):
        implicit = _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)])
        explicit = _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)],
                           readouts=["region_pool"])
        assert explicit[0].variant == implicit[0].variant
        assert explicit[0].metrics == implicit[0].metrics

    def test_alpha_adds_a_table_without_moving_the_default_one(self):
        base = _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)])
        both = _run_fg(
            [_PatchBagEncoder("siglip", _FG_TABLE), _AlphaEncoder(table=_FG_TABLE)],
            readouts=["region_pool", "alpha"],
        )
        by_variant = {r.variant: r for r in both}
        assert set(by_variant) == {"box", "box_alpha"}
        assert by_variant["box"].metrics == base[0].metrics
        assert set(by_variant["box_alpha"].metrics) == {
            "alphaclip · Color", "alphaclip · macro (1 tracks)"}
        assert by_variant["box_alpha"].metrics["alphaclip · Color"]["n_objects"] == 2

    def test_mask_inversion_table_batches_per_image(self, mi_spy):
        _engine, calls = mi_spy
        res = _run_fg([_MaskInversionEncoder("siglip", _FG_TABLE)],
                      readouts=["mask_inversion"],
                      readout_options={"mask_inversion": _MI_CFG})
        assert res[0].variant == "box_mask_inversion"
        assert [c["masks_shape"] for c in calls] == [(2, 16, 16)]

    def test_unknown_readout_rejected(self):
        with pytest.raises(ValueError, match="unknown readout"):
            _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)], readouts=["blur"])

    def test_unservable_readout_fails_fast(self):
        with pytest.raises(ValueError, match="none of the loaded encoders"):
            _run_fg([_PatchBagEncoder("siglip", _FG_TABLE)], readouts=["alpha"])


# --------------------------------------------------------------------------- #
# Config schema
# --------------------------------------------------------------------------- #

from evaluation.dense.config import (  # noqa: E402
    TASK_CAPABILITY,
    TASKS,
    validate_eval_config,
)

_READOUT_AXIS_TASKS = ("refexp_rec", "refexp_mask_cls", "lvis_region_recognition",
                       "fg_ovd_ranking")


def _cfg(bench):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "benchmarks": [bench],
        "unsupported_readouts": "error",
        "encoders": {"base": [{"backbone": "siglip2_base", "label": "b"}],
                     "finetuned": []},
    })


_REC = {"candidate_sources": ["gt"], "readouts": ["region_pool"],
        "iou_thr": 0.5, "min_overlap": 0.0}
_FG = {"sources": ["box"], "mask_threshold": 0.25, "template": "{}"}


class TestConfigSchema:
    def test_readout_options_is_optional_everywhere(self):
        for task in _READOUT_AXIS_TASKS:
            assert "readout_options" in TASKS[task].optional_option_keys
            assert "readout_options" not in TASKS[task].option_keys

    def test_fg_ovd_readouts_is_optional(self):
        # Adding the axis must not invalidate a shipped config.
        assert "readouts" in TASKS["fg_ovd_ranking"].optional_option_keys
        assert "readouts" not in TASKS["fg_ovd_ranking"].option_keys

    def test_refexp_accepts_the_native_readouts_and_their_options(self):
        opts = {**_REC, "readouts": ["region_pool", "alpha", "mask_inversion"],
                "readout_options": {"mask_inversion": _MI_CFG}}
        validate_eval_config(_cfg(
            {"dataset": "refcoco", "split": "val", "tasks": {"refexp_rec": opts}}))

    def test_fg_ovd_accepts_a_readout_axis(self):
        opts = {**_FG, "readouts": ["region_pool", "alpha"]}
        validate_eval_config(_cfg(
            {"dataset": "fg_ovd", "tracks": ["color"], "min_negatives": 1,
             "tasks": {"fg_ovd_ranking": opts}}))

    def test_lvis_accepts_the_native_baselines(self):
        opts = {"sources": ["box"], "mask_threshold": 0.25,
                "keep_parenthetical": False, "template": "a photo of a {}.",
                "baselines": ["crop", "alpha"]}
        validate_eval_config(_cfg(
            {"dataset": "lvis", "split": "val",
             "tasks": {"lvis_region_recognition": opts}}))

    def test_capability_gate_admits_an_alpha_only_column(self):
        for task in _READOUT_AXIS_TASKS:
            assert TASK_CAPABILITY[task](_AlphaEncoder())
            assert TASK_CAPABILITY[task](_PatchBagEncoder("siglip"))


# --------------------------------------------------------------------------- #
# Parity with the standalone driver (evaluation/dense/alphaclip_region/)
#
# That driver is the published reference for both methods. If these embedders
# ever diverged from it, the suite would silently be reporting a SECOND protocol
# under the same names — so the geometry is imported from it, and these tests
# hold the whole path (not just the geometry) to its output.
#
# Verified against the REAL Alpha-CLIP L/14@336 checkpoint too (torch.equal on
# the 768-d embeddings, max abs diff 0.0); this is the CPU-runnable version.
# --------------------------------------------------------------------------- #

class _DriverSample:
    """The sample surface ``_iter_jobs`` reads."""

    width, height = 61, 97

    def __init__(self, image):
        self._image = image

    def load_image(self):
        return self._image


def _driver_alpha_embeddings(enc, image, rows):
    """Reference ``(R, D)``: the standalone driver's own alpha path."""
    from evaluation.dense.alphaclip_region.runner import (
        RegionModel,
        _encode_jobs,
        _iter_jobs,
    )

    model = RegionModel(key=enc.name, vlm=enc.vlm, adapter=None,
                        supports_alpha=True, transform=_stub_transform(enc))
    whole = torch.zeros(1, enc.image_size, enc.image_size)
    out, _timing = _encode_jobs(
        model, _iter_jobs("alpha", [_DriverSample(image)], [rows], model, whole),
        batch_size=8, device=torch.device("cpu"), autocast_dtype=None,
    )
    return torch.stack([out[(0, r)] for r in range(len(rows))])


def test_alpha_embeddings_match_the_standalone_driver():
    enc = _AlphaEncoder()
    image = Image.new("RGB", (61, 97))
    top = _mask(97, 61, slice(0, 48))
    bot = _mask(97, 61, slice(48, 97))
    regions = [_Region((0.0, 0.0, 1.0, 0.5), top), _Region((0.1, 0.5, 0.8, 0.5), bot)]
    rows = [(r.box_xywh_norm, r.mask, False) for r in regions]

    reference = _driver_alpha_embeddings(enc, image, rows)
    mine = build_region_embedder(
        enc, "alpha", options=RegionEmbedOptions(), transform=_stub_transform(enc),
    )(image, regions, use_masks=True)
    assert torch.equal(reference, mine)


def test_mask_inversion_targets_match_the_standalone_driver(monkeypatch):
    """Both paths must hand ``run_mask_inversion`` the SAME ``(R, H, W)`` masks.

    Patched at the SOURCE modules (not this module's seams), so the driver — which
    imports them inside its own function — sees the same fakes.
    """
    import maskinversion.inversion as mi_inversion
    import maskinversion.legrad as mi_legrad
    from evaluation.dense.alphaclip_region.runner import (
        MaskInversionOptions as DriverMiOptions,
    )
    from evaluation.dense.alphaclip_region.runner import _encode_mask_inversion

    seen: list[torch.Tensor] = []

    def _run(engine, image, masks, cfg, capture=None, init_embeddings=None):
        seen.append(masks.clone())
        return _FakeMiResult(torch.zeros(masks.shape[0], _DIM))

    monkeypatch.setattr(mi_legrad, "build_legrad", lambda vlm, **kw: _FakeEngine())
    monkeypatch.setattr(mi_inversion, "run_mask_inversion", _run)

    enc = _MaskInversionEncoder("siglip")
    image = Image.new("RGB", (61, 97))
    regions = [_Region((0.0, 0.0, 1.0, 0.5), _mask(97, 61, slice(0, 48))),
               _Region((0.1, 0.5, 0.8, 0.5), None)]   # exercises the box fallback
    rows = [(r.box_xywh_norm, r.mask, False) for r in regions]

    model = type("M", (), {"vlm": enc.vlm})()
    _encode_mask_inversion(
        model, [_DriverSample(image)], [rows],
        opts=DriverMiOptions(**_MI_CFG), device=torch.device("cpu"),
    )
    build_region_embedder(
        enc, "mask_inversion",
        options=RegionEmbedOptions.from_config({"mask_inversion": _MI_CFG},
                                               ["mask_inversion"]),
    )(image, regions, use_masks=True)

    assert len(seen) == 2                      # one per path, one call each
    assert torch.equal(seen[0], seen[1])


# --------------------------------------------------------------------------- #
# Per-readout capability: the probes, on the REAL backbone classes
#
# The bug these cover: an encoder column used to accept any readout the config
# named — `supports()` answered ONE question ("has this column a region path at
# all") for every patch-bag readout — and a CLIP-L column then died mid-run, one
# loaded model and thousands of scored images in:
#   * `map_global`  -> NotImplementedError("CLIP does not provide a gradable pool head")
#   * `gap`         -> TypeError: project_patch_tokens() got an unexpected keyword 'head'
#   * `value_pool`  -> BaseVLM's normalise-the-raw-tokens fallback (wrong space)
#
# The columns here are *uninitialised* instances of the real wrapper/adapter
# classes (``object.__new__``): every probe reads only class surface — an adapter
# override, the backbone's ``has_attention_pool_head()`` self-report, a method
# signature — so this exercises the real CLIP/SigLIP2 verdict with NO weights, NO
# checkpoint and NO forward (asserted below).
# --------------------------------------------------------------------------- #

def _shell(name: str, vlm_cls, adapter_cls):
    """A column shell: real classes, no ``__init__``, no weights, no forward."""
    from evaluation.dense.encoders import Encoder

    enc = object.__new__(Encoder)
    enc.name = name
    enc.vlm = object.__new__(vlm_cls)
    enc.adapter = object.__new__(adapter_cls)
    enc.head = None
    return enc


def _clip_column(name="base_CLIP-L-336"):
    from models.clip import CLIP
    from models.finetune_adapter import CLIPFinetuneAdapter

    return _shell(name, CLIP, CLIPFinetuneAdapter)


def _siglip2_column(name="base SigLIP2 @384"):
    from models.finetune_adapter import SigLIP2FinetuneAdapter
    from models.siglip2 import SigLIP2

    return _shell(name, SigLIP2, SigLIP2FinetuneAdapter)


class TestPerReadoutCapability:
    def test_no_model_is_loaded_by_the_probes(self):
        # The shells hold no weights at all (no `.model`), so a probe that tried
        # to run a forward would raise instead of silently costing a GPU.
        for column in (_clip_column(), _siglip2_column()):
            assert not hasattr(column.vlm, "model")
            for readout in REGION_READOUTS:
                supports(column, readout)     # pure surface inspection

    def test_clip_serves_the_value_pathway_readouts_but_not_map_global(self):
        # CLIP.project_patch_tokens (the MaskCLIP/CLIPSelf value pathway, added
        # for the COCO-panoptic protocol) turned `gap` and `value_pool` on
        # through the surface probe — with no edit to the capability table,
        # exactly as the probe design intends. `map_global` stays off: CLIP
        # still has no gradable MAP head.
        column = _clip_column()
        assert supports(column, "gap")
        assert supports(column, "value_pool")
        assert not supports(column, "map_global")

    def test_clip_still_serves_the_readouts_it_genuinely_implements(self):
        column = _clip_column()
        # CLSPoolFinetuneAdapter implements the region path, and the crop row is
        # the ordinary global encode — the two rows eval/refexp_clipl keeps.
        assert supports(column, "region_pool")
        assert supports(column, "crop")

    def test_siglip2_serves_every_patch_bag_readout(self):
        column = _siglip2_column()
        for readout in ("region_pool", "gap", "crop", "map_global", "value_pool"):
            assert supports(column, readout), readout
        # ...and no existing SigLIP2 row is lost: the alpha channel is the only
        # readout it cannot serve, exactly as before.
        assert not supports(column, "alpha")

    def test_each_rejection_names_the_missing_surface(self):
        with pytest.raises(ValueError, match="has_attention_pool_head"):
            require_support(_clip_column(), "map_global")
        # The gap/value_pool rejections need a backbone WITHOUT the value
        # pathway now that CLIP implements it: a BaseVLM subclass that keeps
        # only the normalise-the-raw-tokens fallback.
        from models.base_vlm import BaseVLM

        class _NoProjection(BaseVLM):
            # Satisfy the ABC's abstract set — the capability probe inspects
            # class surface only, none of these are ever called.
            encode_image = encode_text = encode_region = None
            get_patch_tokens = similarity = None
            image_size = patch_size = 0

        bare = _clip_column("no-projection")
        bare.vlm = object.__new__(_NoProjection)
        with pytest.raises(ValueError, match="unexpected|head|text-comparable"):
            require_support(bare, "gap")
        with pytest.raises(ValueError, match="project_patch_tokens"):
            require_support(bare, "value_pool")

    def test_the_probe_is_a_surface_probe_not_a_model_name_list(self):
        # A NEW backbone is classified by what it implements: give a column a
        # backbone whose project_patch_tokens takes `head`, and `gap` turns on
        # without any edit to the capability table.
        column = _clip_column("hypothetical-new-backbone")

        class _WithProjection:
            def has_attention_pool_head(self):
                return False

            def project_patch_tokens(self, tokens, head=None):
                return tokens

        column.vlm = _WithProjection()
        assert supports(column, "gap")
        assert supports(column, "value_pool")
        assert not supports(column, "map_global")

    def test_a_head_less_projection_is_rejected_for_gap_but_not_value_pool(self):
        # The exact signature difference that produced the refexp TypeError:
        # `gap` threads head=..., `value_pool` calls positionally.
        column = _clip_column("positional-only")

        class _NoHeadKwarg:
            def project_patch_tokens(self, tokens):
                return tokens

        column.vlm = _NoHeadKwarg()
        assert not supports(column, "gap")
        assert supports(column, "value_pool")

    def test_a_trained_per_token_head_serves_gap_without_the_backbone(self):
        # An OWL per_token column reads dense features out of its own trained
        # class projection, so the backbone's projection is never consulted.
        column = _clip_column("owl-per-token")
        column.head = type("_Head", (), {"class_proj": object()})()
        assert supports(column, "gap")

    def test_unknown_readout_names_are_not_silently_false(self):
        with pytest.raises(ValueError, match="unknown readout"):
            supports(_siglip2_column(), "blur")


class TestCropInitSeeds:
    """The crop-init seed builder must survive degenerate region geometry.

    Regression for the Visual Genome shard crash (2026-07-23): a localisation
    miss leaves no mask, the box fallback ran unclamped, and a box lying outside
    the frame produced an all-zero mask — which `masked_crop` rejects, killing a
    multi-hour run over one region out of 74,688. `_mask_batch` has always
    clamped its own box fallback; this one now does too.
    """

    @staticmethod
    def _vlm():
        class IP:
            image_mean = [0.5, 0.5, 0.5]

        class Proc:
            image_processor = IP()

        class FakeVLM:
            processor = Proc()
            image_size = 8

            def encode_image(self, img):
                return torch.ones(1, 4)

        return FakeVLM()

    @pytest.mark.parametrize("box,mask,why", [
        ((1.2, 0.5, 0.1, 0.1), None, "entirely right of the frame"),
        ((-0.5, -0.5, 0.2, 0.2), None, "entirely above-left of the frame"),
        ((0.99, 0.99, 0.001, 0.001), None, "sub-pixel at the far corner"),
        ((0.2, 0.2, 0.3, 0.3), "zeros", "mask present but empty after resize"),
    ])
    def test_degenerate_geometry_still_seeds(self, box, mask, why):
        from PIL import Image as PILImage

        from evaluation.dense.alphaclip_region.runner import _masked_crop_seeds

        w, h = 40, 30
        m = np.zeros((h, w)) if mask == "zeros" else mask
        out = _masked_crop_seeds(self._vlm(), PILImage.new("RGB", (w, h)),
                                 [(box, m, False)])
        assert out.shape == (1, 4), why

    def test_normal_geometry_is_unaffected(self):
        from PIL import Image as PILImage

        from evaluation.dense.alphaclip_region.runner import _masked_crop_seeds

        w, h = 40, 30
        m = np.zeros((h, w)); m[5:20, 5:20] = 1
        out = _masked_crop_seeds(self._vlm(), PILImage.new("RGB", (w, h)),
                                 [((0.1, 0.1, 0.4, 0.5), m, False)])
        assert out.shape == (1, 4)


class TestReadoutAxisRegistry:
    """The config-side axis must agree with the runners' own readout tuples."""

    def test_declarable_sets_match_the_runners(self):
        from evaluation.dense.config import READOUT_AXIS
        from evaluation.dense.fg_ovd.runner import _READOUTS as FG_READOUTS
        from evaluation.dense.lvis.runner import _BASELINES
        from evaluation.dense.refexp.readouts import READOUTS as REFEXP_READOUTS

        assert READOUT_AXIS["refexp_rec"].declarable == set(REFEXP_READOUTS)
        assert READOUT_AXIS["refexp_mask_cls"].declarable == set(REFEXP_READOUTS)
        assert READOUT_AXIS["lvis_region_recognition"].declarable == set(_BASELINES)
        assert READOUT_AXIS["fg_ovd_ranking"].declarable == set(FG_READOUTS)

    def test_every_axis_readout_has_a_capability_probe(self):
        from evaluation.dense.config import READOUT_AXIS

        for name, axis in READOUT_AXIS.items():
            named = axis.declarable | axis.default | axis.implicit
            assert named <= set(REGION_READOUTS), name

    def test_lvis_region_pool_is_implicit_not_declarable(self):
        # It is the task's built-in headline row, not a config promise — which is
        # why a column that cannot serve it is logged, not fatal.
        from evaluation.dense.config import READOUT_AXIS

        axis = READOUT_AXIS["lvis_region_recognition"]
        assert axis.implicit == {"region_pool"}
        assert "region_pool" not in axis.declarable
