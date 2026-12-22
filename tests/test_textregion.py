"""TextRegion (arXiv:2505.23769) reimplementation — engine math + registration.

No network and no pretrained loads: every model is a tiny synthetic
``CLIPModel`` / ``SiglipModel`` built from a config (the
``tests/test_maskinversion_core.py`` pattern), so the whole suite runs on CPU
in seconds. What is pinned:

- the geometry helpers (mmcv-style rescale, analytic box coverage, the two
  fixed-cardinality mask fallbacks);
- the multi-resolution assembly (tile + ``global_blend`` · upsampled global);
- the global-patch filter (sink patches zeroed everywhere, dead regions
  reverting to their unfiltered mask);
- the SigLIP2 closed form against the LITERAL official formulation (constant
  keys → uniform masked attention) — the equivalence the engine's docstring
  claims;
- the CLIP value readout wiring (out_proj(m·V) → MLP without the residual
  stream → post_layernorm → visual_projection);
- registration: variants in the embedder registry, capability probes on real
  wrapper shells, fail-fast options parsing, and the embedder contract
  ``(image, regions, use_masks) -> (R, D)``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    CLIPConfig,
    CLIPModel,
    CLIPTextConfig,
    CLIPVisionConfig,
    SiglipConfig,
    SiglipModel,
    SiglipTextConfig,
    SiglipVisionConfig,
)

from evaluation.dense.region_embedders import (
    REGION_EMBEDDERS,
    REGION_READOUTS,
    TEXTREGION_VARIANTS,
    RegionEmbedOptions,
    TextRegionOptions,
    build_region_embedder,
    supports,
)
from textregion.engine import (
    ClipTextRegion,
    Siglip2TextRegion,
    TextRegionConfig,
    _box_coverage,
    _center_cell,
    _filter_global_patches,
    _rescale_size,
    build_textregion,
)

MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
INPUT = 32       # tiny vision input; patch 16 -> 2x2 grid
GRID = 2
CLIP_EMBED = 16  # CLIP projection_dim
HIDDEN = 32      # SigLIP embed dim (no separate projection)


# ---------------------------------------------------------------------------
# Tiny models / wrappers / fixtures
# ---------------------------------------------------------------------------

def _build_clip() -> CLIPModel:
    return CLIPModel(
        CLIPConfig(
            vision_config=CLIPVisionConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                num_attention_heads=2, image_size=INPUT, patch_size=16,
                projection_dim=CLIP_EMBED,
            ).to_dict(),
            text_config=CLIPTextConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, projection_dim=CLIP_EMBED, vocab_size=99,
            ).to_dict(),
            projection_dim=CLIP_EMBED,
        )
    ).eval()


def _build_siglip() -> SiglipModel:
    return SiglipModel(
        SiglipConfig(
            vision_config=SiglipVisionConfig(
                hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=3,
                num_attention_heads=2, image_size=INPUT, patch_size=16,
            ).to_dict(),
            text_config=SiglipTextConfig(
                hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, vocab_size=99,
            ).to_dict(),
        )
    ).eval()


def _fake_processor():
    return SimpleNamespace(
        image_processor=SimpleNamespace(image_mean=MEAN, image_std=STD)
    )


def _clip_wrapper(model: CLIPModel):
    """A real ``models.clip.CLIP`` shell around a tiny model: enough surface
    for ``build_textregion`` (isinstance + ``.model`` + ``.processor``)."""
    from models.clip import CLIP

    vlm = object.__new__(CLIP)
    vlm.model = model
    vlm.processor = _fake_processor()
    return vlm


def _siglip_wrapper(model: SiglipModel):
    from models.siglip2 import SigLIP2

    vlm = object.__new__(SigLIP2)
    vlm.model = model
    vlm.processor = _fake_processor()
    return vlm


def _rand_image(seed: int, h: int = 70, w: int = 55) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


@pytest.fixture(scope="module")
def clip_model() -> CLIPModel:
    torch.manual_seed(0)
    return _build_clip()


@pytest.fixture(scope="module")
def siglip_model() -> SiglipModel:
    torch.manual_seed(0)
    return _build_siglip()


@pytest.fixture
def clip_engine(clip_model) -> ClipTextRegion:
    return ClipTextRegion(clip_model, MEAN, STD, TextRegionConfig.plain())


@pytest.fixture
def siglip_engine(siglip_model) -> Siglip2TextRegion:
    return Siglip2TextRegion(siglip_model, MEAN, STD, TextRegionConfig.plain())


def _rows(*geoms):
    """Geometry rows in the readout-axis shape: (box_xywh_norm, mask, miss)."""
    return [(box, mask, False) for box, mask in geoms]


# ---------------------------------------------------------------------------
# 1. Config validation
# ---------------------------------------------------------------------------

def test_faithful_preset_sets_both_tricks():
    cfg = TextRegionConfig.faithful(scale=(2016, 672), global_patch_threshold=0.07)
    assert cfg.multi_resolution and cfg.global_patch_filter
    assert cfg.scale == (2016, 672) and cfg.global_patch_threshold == 0.07


def test_plain_preset_strips_both_tricks():
    cfg = TextRegionConfig.plain()
    assert not cfg.multi_resolution and not cfg.global_patch_filter


def test_multi_resolution_requires_scale():
    with pytest.raises(ValueError, match="scale"):
        TextRegionConfig(multi_resolution=True, global_patch_filter=False)


def test_filter_requires_threshold():
    with pytest.raises(ValueError, match="global_patch_threshold"):
        TextRegionConfig(multi_resolution=False, global_patch_filter=True)


def test_inverted_scale_rejected():
    with pytest.raises(ValueError, match="max_long"):
        TextRegionConfig(
            multi_resolution=True, global_patch_filter=False, scale=(672, 2016)
        )


# ---------------------------------------------------------------------------
# 2. Geometry helpers
# ---------------------------------------------------------------------------

def test_rescale_size_mmcv_semantics():
    # 640x480 fit into (2016, 672): the short edge binds, factor 1.4.
    assert _rescale_size(640, 480, (2016, 672)) == (896, 672)
    # Panorama: the long edge binds.
    assert _rescale_size(4000, 500, (2016, 672)) == (2016, 252)


def test_rescale_size_upscales_small_images():
    # mmcv imrescale upscales when both edges are under the caps (official
    # behaviour, kept deliberately).
    w, h = _rescale_size(100, 50, (2016, 672))
    assert (w, h) == (1344, 672)


def test_box_coverage_is_fractional():
    cov = _box_coverage((0.0, 0.0, 0.25, 1.0), 2, 2)
    assert torch.allclose(cov, torch.tensor([[0.5, 0.0], [0.5, 0.0]]))


def test_box_coverage_full_box_is_all_ones():
    assert torch.equal(_box_coverage((0, 0, 1, 1), 2, 2), torch.ones(2, 2))


def test_center_cell_clamps_into_grid():
    m = _center_cell((0.95, 0.95, 0.0, 0.0), 2, 2)
    assert m[1, 1] == 1.0 and m.sum() == 1.0


def test_grid_masks_mask_box_and_center_fallbacks(clip_engine):
    full = np.ones((40, 40), dtype=bool)
    empty = np.zeros((40, 40), dtype=bool)
    rows = _rows(
        ((0.0, 0.0, 1.0, 1.0), full),          # mask path
        ((0.0, 0.0, 0.25, 1.0), empty),        # empty mask -> box coverage
        ((0.6, 0.6, 0.0, 0.0), empty),         # degenerate box -> centre cell
    )
    masks = clip_engine._grid_masks(rows, (GRID, GRID))
    assert masks.shape == (3, 4)
    assert torch.allclose(masks[0], torch.ones(4))
    assert torch.allclose(masks[1], torch.tensor([0.5, 0.0, 0.5, 0.0]))
    assert masks[2].sum() == 1.0 and masks[2][3] == 1.0
    # Every row has support — the contract the readouts rely on.
    assert (masks.sum(dim=1) > 0).all()


def test_grid_masks_keep_soft_values(clip_engine):
    soft = np.full((40, 40), 0.6, dtype=np.float32)
    masks = clip_engine._grid_masks(_rows(((0, 0, 1, 1), soft)), (GRID, GRID))
    assert torch.allclose(masks, torch.full((1, 4), 0.6))


# ---------------------------------------------------------------------------
# 3. Global-patch filter
# ---------------------------------------------------------------------------

def test_filter_zeroes_a_sink_patch_in_every_region():
    e1 = torch.tensor([1.0, 0.0]); e2 = torch.tensor([0.0, 1.0])
    # Patch 3 is a "global" patch: similar to BOTH regions, so its in-minus-out
    # difference score is small (0.146 by hand) where the local patches score
    # 0.65 / 0.85 — a threshold between the two separates them.
    tokens = torch.stack([e1, e1, e2, (e1 + e2) / 2]).unsqueeze(0)
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    out = _filter_global_patches(tokens, masks, threshold=0.2)
    assert out[1, 3] == 0.0                       # sink dropped from its region
    assert out[0, 0] == 1.0 and out[0, 1] == 1.0  # local evidence survives
    assert out[1, 2] == 1.0


def test_filter_dead_region_reverts_to_unfiltered_mask():
    tokens = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(0))
    masks = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    # A threshold no patch can clear would empty the region; the divergence
    # from the official code (which drops it) is to revert instead.
    out = _filter_global_patches(tokens, masks, threshold=10.0)
    assert torch.equal(out, masks)


def test_filter_runs_with_a_single_region():
    # One region: the "outside" term has no support and the score degenerates
    # to the raw in-region similarity (documented caveat) — must not NaN.
    tokens = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(1))
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    out = _filter_global_patches(tokens, masks, threshold=0.07)
    assert torch.isfinite(out).all() and out.shape == masks.shape


# ---------------------------------------------------------------------------
# 4. Multi-resolution assembly
# ---------------------------------------------------------------------------

class _MarkedViews(ClipTextRegion):
    """Engine whose ``_token_features`` tags view j with the constant j+1, so
    the stitched grid exposes the blend arithmetic directly."""

    def __init__(self, model, config):
        super().__init__(model, MEAN, STD, config)
        self._seen = 0

    def _token_features(self, pixels):
        b = pixels.shape[0]
        marks = torch.arange(self._seen + 1, self._seen + b + 1,
                             dtype=torch.float32)
        self._seen += b
        return marks[:, None, None].expand(b, GRID * GRID, 4).clone()


def _tile_image() -> Image.Image:
    # 200x100 with scale (64, 32) rescales to 64x32 -> 1x2 tiles of 32px.
    return _rand_image(3, h=100, w=200)


def test_multi_resolution_blend_clip(clip_model):
    cfg = TextRegionConfig(multi_resolution=True, global_patch_filter=False,
                           scale=(64, 32))
    engine = _MarkedViews(clip_model, cfg)
    tokens, (gh, gw) = engine._token_grid(_tile_image())
    assert (gh, gw) == (GRID, 2 * GRID)
    grid = tokens[0, :, 0].reshape(gh, gw)
    # global (mark 1, blend 1.0) + tile marks 2 / 3.
    assert torch.allclose(grid[:, :GRID], torch.full((GRID, GRID), 3.0))
    assert torch.allclose(grid[:, GRID:], torch.full((GRID, GRID), 4.0))


def test_multi_resolution_blend_weight_is_per_backbone(clip_model):
    cfg = TextRegionConfig(multi_resolution=True, global_patch_filter=False,
                           scale=(64, 32))

    class _SiglipMarked(_MarkedViews):
        global_blend = Siglip2TextRegion.global_blend  # 0.5

    tokens, _ = _SiglipMarked(clip_model, cfg)._token_grid(_tile_image())
    grid = tokens[0, :, 0].reshape(GRID, 2 * GRID)
    assert torch.allclose(grid[:, :GRID], torch.full((GRID, GRID), 2.5))
    assert torch.allclose(grid[:, GRID:], torch.full((GRID, GRID), 3.5))


def test_multi_resolution_without_global_view(clip_model):
    cfg = TextRegionConfig(multi_resolution=True, global_patch_filter=False,
                           scale=(64, 32), encode_global_image=False)
    tokens, _ = _MarkedViews(clip_model, cfg)._token_grid(_tile_image())
    grid = tokens[0, :, 0].reshape(GRID, 2 * GRID)
    assert torch.allclose(grid[:, :GRID], torch.full((GRID, GRID), 1.0))
    assert torch.allclose(grid[:, GRID:], torch.full((GRID, GRID), 2.0))


def test_small_image_collapses_to_one_tile_plus_global(clip_model):
    # Rescaled dims under the input size -> 1x1 tiling: the assembled map is
    # (1 + blend) x the single view's features, exactly as the official code
    # behaves (tile == global view there).
    cfg = TextRegionConfig(multi_resolution=True, global_patch_filter=False,
                           scale=(32, 16))
    engine = _MarkedViews(clip_model, cfg)
    tokens, (gh, gw) = engine._token_grid(_rand_image(4, h=48, w=48))
    assert (gh, gw) == (GRID, GRID)
    assert torch.allclose(tokens[0, :, 0], torch.full((GRID * GRID,), 3.0))


# ---------------------------------------------------------------------------
# 5. Readout math
# ---------------------------------------------------------------------------

def test_siglip_readout_matches_literal_uniform_attention(siglip_model,
                                                          siglip_engine):
    """The closed form == the official formulation (constant keys -> uniform
    softmax over members) run through real multi-head attention shapes."""
    torch.manual_seed(5)
    tokens = torch.randn(1, 4, HIDDEN)
    masks = torch.tensor([[1.0, 1.0, 0.0, 0.0],
                          [0.3, 0.0, 0.9, 0.0],
                          [0.0, 0.0, 0.0, 0.7]])
    got = siglip_engine._readout(tokens, masks)

    attn = siglip_model.vision_model.head.attention
    heads, dim = attn.num_heads, attn.embed_dim
    hd = dim // heads
    w = attn.in_proj_weight; b = attn.in_proj_bias
    v = F.linear(tokens[0], w[2 * dim:], b[2 * dim:])            # (N, D)
    r = masks.shape[0]
    q = torch.randn(r, heads, 1, hd)          # arbitrary: uniform regardless
    k = torch.ones(r, heads, 4, hd)           # constant keys, every position
    vh = v.view(4, heads, hd).permute(1, 0, 2).unsqueeze(0).expand(r, -1, -1, -1)
    out = F.scaled_dot_product_attention(q, k, vh, attn_mask=(masks > 0)[:, None, None, :])
    out = out.permute(0, 2, 1, 3).reshape(r, dim)
    want = F.normalize(attn.out_proj(out).float(), dim=-1)
    assert torch.allclose(got, want, atol=1e-5)


def test_siglip_readout_skips_the_map_head_mlp(siglip_model, siglip_engine):
    # The official implementation stops at the output projection; running the
    # HF head's LN+MLP residual would produce a different vector.
    tokens = torch.randn(1, 4, HIDDEN, generator=torch.Generator().manual_seed(6))
    masks = torch.ones(1, 4)
    got = siglip_engine._readout(tokens, masks)
    head = siglip_model.vision_model.head
    attn = head.attention
    dim = attn.embed_dim
    v = F.linear(tokens[0], attn.in_proj_weight[2 * dim:],
                 attn.in_proj_bias[2 * dim:]).mean(dim=0, keepdim=True)
    pooled = attn.out_proj(v)
    with_mlp = F.normalize((pooled + head.mlp(head.layernorm(pooled))).float(), dim=-1)
    assert not torch.allclose(got, with_mlp, atol=1e-4)


def test_clip_readout_wiring(clip_model, clip_engine):
    """out_proj(m·V) -> +MLP(LN2) with NO input residual -> post_LN -> proj."""
    torch.manual_seed(7)
    tokens = torch.randn(1, 4, 32)
    masks = torch.tensor([[1.0, 0.5, 0.0, 0.0]])
    got = clip_engine._readout(tokens, masks)
    vm = clip_model.vision_model
    layer = vm.encoder.layers[-1]
    y = layer.self_attn.out_proj(masks @ tokens[0])
    y = y + layer.mlp(layer.layer_norm2(y))
    want = F.normalize(clip_model.visual_projection(vm.post_layernorm(y)).float(),
                       dim=-1)
    assert torch.allclose(got, want, atol=1e-5)
    assert got.shape == (1, CLIP_EMBED)


def test_clip_mask_weights_are_soft_not_binary(clip_engine):
    tokens = torch.randn(1, 4, 32, generator=torch.Generator().manual_seed(8))
    soft = clip_engine._readout(tokens, torch.tensor([[1.0, 0.5, 0.0, 0.0]]))
    hard = clip_engine._readout(tokens, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    assert not torch.allclose(soft, hard, atol=1e-4)


def test_clip_value_features_shape_and_cls_drop(clip_engine):
    px = clip_engine._preprocess(_rand_image(9)).to(torch.float32)
    v = clip_engine._token_features(px)
    assert v.shape == (1, GRID * GRID, 32)     # CLS row dropped


def test_region_embeddings_end_to_end_plain(clip_engine, siglip_engine):
    image = _rand_image(10)
    rows = _rows(((0.1, 0.1, 0.5, 0.5), None),
                 ((0.0, 0.0, 1.0, 1.0), np.ones((70, 55), dtype=bool)))
    for engine, dim in ((clip_engine, CLIP_EMBED), (siglip_engine, HIDDEN)):
        out = engine.region_embeddings(image, rows)
        assert out.shape == (2, dim) and out.dtype == torch.float32
        assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_region_embeddings_faithful_multi_res(clip_model):
    cfg = TextRegionConfig.faithful(scale=(64, 32), global_patch_threshold=0.07)
    engine = ClipTextRegion(clip_model, MEAN, STD, cfg)
    out = engine.region_embeddings(
        _rand_image(11, h=100, w=200),
        _rows(((0.0, 0.0, 0.5, 1.0), None), ((0.5, 0.0, 0.5, 1.0), None)),
    )
    assert out.shape == (2, CLIP_EMBED)
    assert torch.isfinite(out).all()


def test_region_embeddings_empty_rows(clip_engine):
    out = clip_engine.region_embeddings(_rand_image(12), [])
    assert out.shape == (0, CLIP_EMBED)


# ---------------------------------------------------------------------------
# 6. Dispatch + registration + options
# ---------------------------------------------------------------------------

def test_build_textregion_dispatch(clip_model, siglip_model):
    cfg = TextRegionConfig.plain()
    assert isinstance(build_textregion(_clip_wrapper(clip_model), cfg),
                      ClipTextRegion)
    assert isinstance(build_textregion(_siglip_wrapper(siglip_model), cfg),
                      Siglip2TextRegion)
    with pytest.raises(TypeError, match="No TextRegion recipe"):
        build_textregion(object(), cfg)


def test_variants_are_registered_readouts():
    for name in TEXTREGION_VARIANTS:
        assert name in REGION_EMBEDDERS
        assert name in REGION_READOUTS


def test_capability_follows_the_recipe():
    from models.clip import CLIP
    from models.siglip2 import SigLIP2

    for vlm_cls in (CLIP, SigLIP2):
        enc = SimpleNamespace(name="shell", vlm=object.__new__(vlm_cls))
        for name in TEXTREGION_VARIANTS:
            assert supports(enc, name), (vlm_cls.__name__, name)
    # No vlm (duck column) and no recipe both refuse.
    assert not supports(SimpleNamespace(name="duck", vlm=None), "textregion")
    assert not supports(SimpleNamespace(name="alien", vlm=object()), "textregion")


def test_options_faithful_row_requires_block():
    with pytest.raises(ValueError, match="readout_options.textregion"):
        RegionEmbedOptions.from_config(None, ["textregion"])


def test_options_plain_row_needs_no_block():
    opts = RegionEmbedOptions.from_config(None, ["textregion_plain"])
    assert opts.textregion is None


def test_options_block_parses():
    opts = RegionEmbedOptions.from_config(
        {"textregion": {"scale": [2016, 672], "global_patch_threshold": 0.07}},
        ["textregion", "textregion_plain"],
    )
    assert opts.textregion == TextRegionOptions(
        scale=(2016, 672), global_patch_threshold=0.07
    )


def test_options_block_is_fail_fast():
    with pytest.raises(ValueError, match="missing"):
        TextRegionOptions.from_config({"scale": [2016, 672]})
    with pytest.raises(ValueError, match="unknown key"):
        TextRegionOptions.from_config(
            {"scale": [2016, 672], "global_patch_threshold": 0.07, "tau": 1}
        )
    with pytest.raises(ValueError, match="max_long"):
        TextRegionOptions.from_config(
            {"scale": [2016], "global_patch_threshold": 0.07}
        )


# ---------------------------------------------------------------------------
# 7. The embedder contract
# ---------------------------------------------------------------------------

def _shell_encoder(vlm):
    return SimpleNamespace(name="tiny", vlm=vlm)


def _candidates():
    return [
        SimpleNamespace(box_xywh_norm=(0.1, 0.1, 0.5, 0.5), mask=None),
        SimpleNamespace(box_xywh_norm=(0.0, 0.0, 1.0, 1.0),
                        mask=np.ones((70, 55), dtype=bool)),
    ]


def test_embedder_contract_plain(clip_model):
    embedder = build_region_embedder(
        _shell_encoder(_clip_wrapper(clip_model)), "textregion_plain",
        options=RegionEmbedOptions.from_config(None, ["textregion_plain"]),
    )
    out = embedder(_rand_image(13), _candidates(), use_masks=True)
    assert out.shape == (2, CLIP_EMBED) and out.dtype == torch.float32


def test_embedder_contract_faithful(siglip_model):
    options = RegionEmbedOptions.from_config(
        {"textregion": {"scale": [64, 32], "global_patch_threshold": 0.07}},
        ["textregion"],
    )
    embedder = build_region_embedder(
        _shell_encoder(_siglip_wrapper(siglip_model)), "textregion",
        options=options,
    )
    out = embedder(_rand_image(14, h=100, w=200), _candidates(), use_masks=False)
    assert out.shape == (2, HIDDEN) and out.dtype == torch.float32


def test_embedder_faithful_without_options_raises(clip_model):
    with pytest.raises(ValueError, match="textregion"):
        build_region_embedder(
            _shell_encoder(_clip_wrapper(clip_model)), "textregion",
            options=RegionEmbedOptions(),
        )
