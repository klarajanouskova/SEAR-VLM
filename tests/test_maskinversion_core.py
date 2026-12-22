"""CPU-only, offline unit tests for ``maskinversion.legrad`` and
``maskinversion.inversion``.

No network and no pretrained loads: every model is a tiny synthetic
``CLIPModel`` / ``SiglipModel`` built from a config, so the whole suite runs
on CPU in seconds. The two LeGrad recipes and their deliberate deviations from
the official ``legrad_torch`` are documented in ``maskinversion/legrad.py`` —
these tests pin the pieces that matter for MaskInversion: MAP-head parity, the
true global path, the differentiable map contract, per-mask gradient
independence (the diagonal-score fix), the SigLIP background-sink correction,
the optimisation loop contract, and the fail-fast guards.
"""
from __future__ import annotations

import os

# Must precede any transformers import (pulled in transitively below).
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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

from maskinversion.legrad import (
    ClipLeGrad,
    SiglipLeGrad,
    _min_max,
    _robust_norm,
    preprocess_image,
)
from maskinversion.inversion import (
    KeyBiasConfig,
    MaskInversionConfig,
    run_key_bias_pooling,
    run_mask_inversion,
    soft_dice_loss,
)
from models.map_head import map_head_forward

torch.manual_seed(0)

MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
IMAGE_SIZE = 64
# Tiny synthetic backbones: native grid 2x2 (image_size 32 / patch 16), driven
# at IMAGE_SIZE=64 -> 4x4 grid via interpolate_pos_encoding.
EMBED_DIM = 16   # CLIP projection_dim
HIDDEN = 32      # SigLIP image-embedding dim (no separate projection head)


# ---------------------------------------------------------------------------
# Model / engine builders and fixtures
# ---------------------------------------------------------------------------

def _build_clip() -> CLIPModel:
    return CLIPModel(
        CLIPConfig(
            vision_config=CLIPVisionConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                num_attention_heads=2, image_size=32, patch_size=16,
                projection_dim=16,
            ).to_dict(),
            text_config=CLIPTextConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, projection_dim=16, vocab_size=99,
            ).to_dict(),
            projection_dim=16,
        )
    ).eval()


def _build_siglip() -> SiglipModel:
    return SiglipModel(
        SiglipConfig(
            vision_config=SiglipVisionConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                num_attention_heads=2, image_size=32, patch_size=16,
            ).to_dict(),
            text_config=SiglipTextConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, vocab_size=99,
            ).to_dict(),
        )
    ).eval()


def _empty_emb() -> torch.Tensor:
    """Deterministic (HIDDEN,) empty-prompt embedding, isolated from global RNG."""
    return torch.randn(HIDDEN, generator=torch.Generator().manual_seed(7))


def _rand_image(seed: int, h: int = 70, w: int = 55) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def _rect_masks(seed: int = 0) -> torch.Tensor:
    """Two disjoint rectangle masks, shape (2, 64, 64)."""
    m = torch.zeros(2, IMAGE_SIZE, IMAGE_SIZE)
    m[0, 8:40, 8:40] = 1.0
    m[1, 30:60, 30:62] = 1.0
    return m


@pytest.fixture(scope="module")
def clip_model() -> CLIPModel:
    # Seed right before construction so weights are deterministic regardless of
    # the (lazy) fixture instantiation order.
    torch.manual_seed(0)
    return _build_clip()


@pytest.fixture(scope="module")
def siglip_model() -> SiglipModel:
    torch.manual_seed(0)
    return _build_siglip()


@pytest.fixture
def clip_engine(clip_model) -> ClipLeGrad:
    return ClipLeGrad(clip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE)


@pytest.fixture
def siglip_engine(siglip_model) -> SiglipLeGrad:
    return SiglipLeGrad(
        siglip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE,
        empty_embedding=_empty_emb(),
    )


# ---------------------------------------------------------------------------
# 1. Inlined MAP head parity
# ---------------------------------------------------------------------------

def test_map_head_forward_matches_official_head(siglip_model):
    head = siglip_model.vision_model.head
    torch.manual_seed(1)
    tokens = torch.randn(2, 4, HIDDEN)

    pooled, probs = map_head_forward(head, tokens)
    reference = head(tokens)

    assert torch.allclose(pooled, reference, atol=1e-5)
    n_heads = head.attention.num_heads
    assert tuple(probs.shape) == (2, n_heads, 1, 4)
    # Attention rows are a proper softmax distribution.
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, n_heads, 1), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. CLIP global-path parity with get_image_features
# ---------------------------------------------------------------------------

def test_clip_global_embedding_matches_get_image_features(clip_engine, clip_model):
    px = clip_engine.preprocess(_rand_image(seed=2))
    cap = clip_engine.capture(px, 1)

    ref = clip_model.get_image_features(pixel_values=px, interpolate_pos_encoding=True)
    ref = ref.pooler_output if hasattr(ref, "pooler_output") else ref

    assert cap.global_embedding.shape == (1, EMBED_DIM)
    assert torch.allclose(cap.global_embedding, ref, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Differentiable map contract (both engines)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_fixture", ["clip_engine", "siglip_engine"])
def test_explainability_map_contract(engine_fixture, request):
    engine = request.getfixturevalue(engine_fixture)
    px = engine.preprocess(_rand_image(seed=3))
    cap = engine.capture(px, 2)

    emb = cap.global_embedding.detach().clone().requires_grad_(True)
    maps = engine.explainability_map(cap, emb)

    assert tuple(maps.shape) == (2, 1, IMAGE_SIZE, IMAGE_SIZE)
    assert maps.min() >= 0.0 and maps.max() <= 1.0
    assert maps.requires_grad

    grad = torch.autograd.grad(maps.sum(), emb)[0]
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0.0


# ---------------------------------------------------------------------------
# 4. Per-mask independence (the diagonal-score fix)
# ---------------------------------------------------------------------------

def test_clip_maps_are_per_mask_independent(clip_engine):
    px = clip_engine.preprocess(_rand_image(seed=4))
    cap = clip_engine.capture(px, 2)

    emb_a = cap.global_embedding.detach().clone()
    emb_b = emb_a.clone()
    emb_b[0] = emb_b[0] + 0.3 * torch.randn(EMBED_DIM, generator=torch.Generator().manual_seed(5))

    # min-max is per-map, so comparing the post-processed maps per-row is valid.
    maps_a = clip_engine.explainability_map(cap, emb_a)
    maps_b = clip_engine.explainability_map(cap, emb_b)

    assert torch.allclose(maps_a[1], maps_b[1], atol=1e-6)          # untouched mask
    assert not torch.allclose(maps_a[0], maps_b[0], atol=1e-6)      # perturbed mask


def test_siglip_grid_maps_are_per_mask_independent(siglip_engine):
    # Compare at the pre-min-max grid level: min-max normalisation can make the
    # post-processed comparison numerically flaky for SigLIP.
    px = siglip_engine.preprocess(_rand_image(seed=6))
    cap = siglip_engine.capture(px, 2)

    emb_a = cap.global_embedding.detach().clone()
    emb_b = emb_a.clone()
    emb_b[0] = emb_b[0] + 0.3 * torch.randn(HIDDEN, generator=torch.Generator().manual_seed(8))

    grid_a = siglip_engine._grid_maps(cap, emb_a)
    grid_b = siglip_engine._grid_maps(cap, emb_b)

    assert torch.allclose(grid_a[1], grid_b[1], atol=1e-6)
    assert not torch.allclose(grid_a[0], grid_b[0], atol=1e-6)


# ---------------------------------------------------------------------------
# 5. SigLIP background-sink correction
# ---------------------------------------------------------------------------

def test_sink_threshold_zeroes_every_patch(siglip_model):
    # Every patch is above threshold=-1.0 (min-max maps live in [0, 1]) -> the
    # whole map is zeroed out.
    engine = SiglipLeGrad(
        siglip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE,
        empty_embedding=_empty_emb(), sink_threshold=-1.0,
    )
    cap = engine.capture(engine.preprocess(_rand_image(seed=9)), 2)
    assert cap.sink_zero_mask is not None
    assert bool(cap.sink_zero_mask.all())

    emb = cap.global_embedding.detach().clone().requires_grad_(True)
    maps = engine.explainability_map(cap, emb)
    assert torch.all(maps == 0.0)


def test_no_empty_embedding_disables_sink(siglip_model):
    engine = SiglipLeGrad(
        siglip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE,
        empty_embedding=None,
    )
    cap = engine.capture(engine.preprocess(_rand_image(seed=10)), 2)
    assert cap.sink_zero_mask is None

    emb = cap.global_embedding.detach().clone().requires_grad_(True)
    maps = engine.explainability_map(cap, emb)
    assert maps.abs().sum() > 0.0


# ---------------------------------------------------------------------------
# 6. run_mask_inversion contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_fixture, dim", [("clip_engine", EMBED_DIM),
                                                 ("siglip_engine", HIDDEN)])
def test_run_mask_inversion_contract(engine_fixture, dim, request):
    engine = request.getfixturevalue(engine_fixture)
    image = _rand_image(seed=0)
    masks = _rect_masks()

    result = run_mask_inversion(
        engine, image, masks, MaskInversionConfig(iterations=4, lr=0.1)
    )

    # Embeddings: (R, D), unit-norm.
    assert tuple(result.embeddings.shape) == (2, dim)
    assert torch.allclose(result.embeddings.norm(dim=-1), torch.ones(2), atol=1e-5)

    # Maps at mask resolution.
    assert tuple(result.expl_maps.shape) == (2, IMAGE_SIZE, IMAGE_SIZE)

    # Dice trace: one row per iteration, one entry per mask.
    assert len(result.dice_trace) == 4
    assert all(len(row) == 2 for row in result.dice_trace)

    # Tiny random models still optimise: mean Dice drops over the 4 steps.
    # (Deterministic here — seeded weights + seeded image + no dropout in eval.)
    assert np.mean(result.dice_trace[3]) < np.mean(result.dice_trace[0])

    # Final IoU: one per mask, in [0, 1].
    assert len(result.final_iou) == 2
    assert all(0.0 <= iou <= 1.0 for iou in result.final_iou)

    # alpha == 0 -> no regulariser trace.
    assert result.reg_trace == []


@pytest.mark.parametrize("engine_fixture", ["clip_engine", "siglip_engine"])
def test_run_mask_inversion_alpha_records_reg_trace(engine_fixture, request):
    engine = request.getfixturevalue(engine_fixture)
    result = run_mask_inversion(
        engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=4, lr=0.1, alpha=5.0),
    )
    assert len(result.reg_trace) == 4


@pytest.mark.parametrize("engine_fixture", ["clip_engine", "siglip_engine"])
def test_returned_map_corresponds_to_returned_embedding(engine_fixture, request):
    # The maps/IoU are recomputed after the final optimizer step: the returned
    # map must be exactly the returned embedding's map, not one step stale.
    engine = request.getfixturevalue(engine_fixture)
    image = _rand_image(seed=0)
    masks = _rect_masks()
    cap = engine.capture(engine.preprocess(image), num_masks=2)

    result = run_mask_inversion(
        engine, image, masks, MaskInversionConfig(iterations=3, lr=0.1),
        capture=cap)

    expected = engine.explainability_map(cap, result.embeddings, create_graph=False)
    expected = F.interpolate(expected, size=masks.shape[-2:], mode="bilinear")[:, 0]
    assert torch.allclose(result.expl_maps, expected.detach(), atol=1e-5)


def test_run_mask_inversion_zero_iterations_returns_init(clip_engine):
    # iterations=0 is now well-defined: the init embedding and *its* map.
    result = run_mask_inversion(
        clip_engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=0))

    assert result.dice_trace == []
    assert torch.allclose(result.embeddings, result.global_embedding, atol=1e-6)
    assert tuple(result.expl_maps.shape) == (2, IMAGE_SIZE, IMAGE_SIZE)


# ---------------------------------------------------------------------------
# 7. Fail-fast guards
# ---------------------------------------------------------------------------

def test_empty_mask_in_batch_raises(clip_engine):
    masks = torch.zeros(2, IMAGE_SIZE, IMAGE_SIZE)
    masks[0, 10:20, 10:20] = 1.0  # mask 1 stays empty
    with pytest.raises(ValueError, match="empty mask"):
        run_mask_inversion(
            clip_engine, _rand_image(seed=0), masks,
            MaskInversionConfig(iterations=2),
        )


def test_wrong_ndim_masks_raise(clip_engine):
    masks = torch.ones(IMAGE_SIZE, IMAGE_SIZE)  # 2-D, missing the R axis
    with pytest.raises(ValueError, match=r"\(R, H, W\)"):
        run_mask_inversion(
            clip_engine, _rand_image(seed=0), masks,
            MaskInversionConfig(iterations=2),
        )


def test_layer_index_out_of_range_raises(clip_model):
    with pytest.raises(ValueError, match="out of range"):
        ClipLeGrad(clip_model, MEAN, STD, layer_index=5, image_size=IMAGE_SIZE)


def test_layer_index_minus_two_selects_two_layers(clip_model):
    engine = ClipLeGrad(clip_model, MEAN, STD, layer_index=-2, image_size=IMAGE_SIZE)
    assert len(engine.selected_layers) == 2

    cap = engine.capture(engine.preprocess(_rand_image(seed=11)), 1)
    assert len(cap.layer_targets) == 2
    assert len(cap.attn_probs) == 2


# ---------------------------------------------------------------------------
# 8. Eager attention is scoped to the CLIP capture (and restored after)
# ---------------------------------------------------------------------------

def test_clip_capture_scopes_eager_attention():
    # Eager attention is mandatory *inside* capture (SDPA never materialises
    # the attention probs), but it must not leak: a shared wrapper keeps its
    # fast kernels for every other consumer.
    torch.manual_seed(0)
    model = _build_clip()
    engine = ClipLeGrad(model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE)
    model.set_attn_implementation("sdpa")

    cap = engine.capture(engine.preprocess(_rand_image(seed=12)), 1)

    assert cap.attn_probs[0] is not None            # eager ran inside capture
    assert model.config._attn_implementation == "sdpa"   # ...and was restored


# ---------------------------------------------------------------------------
# 8b. Batched capture == independent per-mask captures (single-forward capture)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_fixture", ["clip_engine", "siglip_engine"])
def test_capture_at_r2_matches_two_r1_captures(engine_fixture, request):
    # capture() runs the trunk once and expands to R — the maps must be
    # indistinguishable from two independent R=1 captures.
    engine = request.getfixturevalue(engine_fixture)
    px = engine.preprocess(_rand_image(seed=13))

    cap2 = engine.capture(px, 2)
    cap1 = engine.capture(px, 1)

    emb = cap2.global_embedding.detach().clone()
    emb[1] = emb[1] + 0.3 * torch.randn(
        emb.shape[-1], generator=torch.Generator().manual_seed(14))

    maps2 = engine.explainability_map(cap2, emb)
    map_a = engine.explainability_map(cap1, emb[:1])
    map_b = engine.explainability_map(cap1, emb[1:2])

    assert torch.allclose(cap2.global_embedding[0], cap1.global_embedding[0], atol=1e-6)
    assert torch.allclose(maps2[0], map_a[0], atol=1e-5)
    assert torch.allclose(maps2[1], map_b[0], atol=1e-5)


def test_capture_rejects_batched_pixel_values(clip_engine):
    px = clip_engine.preprocess(_rand_image(seed=15)).repeat(2, 1, 1, 1)
    with pytest.raises(ValueError, match="single image"):
        clip_engine.capture(px, 2)


# ---------------------------------------------------------------------------
# 9. preprocess_image
# ---------------------------------------------------------------------------

def test_preprocess_image_shape_and_gray_maps_to_zero():
    size = 24
    gray = Image.new("RGB", (40, 30), color=(128, 128, 128))
    out = preprocess_image(gray, size, MEAN, STD)

    assert tuple(out.shape) == (1, 3, size, size)
    # 128/255 ~ 0.502; (0.502 - 0.5) / 0.5 ~ 0.004 -> ~0 everywhere.
    assert torch.allclose(out, torch.zeros_like(out), atol=0.02)


# ---------------------------------------------------------------------------
# 10. SigLIP2 adaptation: crop-init (init_embeddings)
# ---------------------------------------------------------------------------

def test_init_embeddings_change_final_embeddings(clip_engine):
    # The crop-init basin dominates within K steps, so a random seed lands the
    # optimisation somewhere different from the default global init.
    image = _rand_image(seed=0)
    masks = _rect_masks()
    init = torch.randn(2, EMBED_DIM, generator=torch.Generator().manual_seed(3))

    default = run_mask_inversion(
        clip_engine, image, masks, MaskInversionConfig(iterations=4, lr=0.1))
    seeded = run_mask_inversion(
        clip_engine, image, masks, MaskInversionConfig(iterations=4, lr=0.1),
        init_embeddings=init)

    assert not torch.allclose(default.embeddings, seeded.embeddings, atol=1e-4)


def test_init_embeddings_rescaled_preserves_direction(clip_engine):
    # The seed is renormalised to the per-mask global-embedding norm; with lr=0
    # AdamW never moves the LET, so the returned (renormalised) embedding is
    # exactly the direction of the supplied init.
    init = torch.randn(2, EMBED_DIM, generator=torch.Generator().manual_seed(4))
    result = run_mask_inversion(
        clip_engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=1, lr=0.0), init_embeddings=init)

    assert torch.allclose(result.embeddings, F.normalize(init, dim=-1), atol=1e-5)


def test_init_embeddings_wrong_shape_raises(clip_engine):
    bad = torch.randn(2, EMBED_DIM + 3)  # right R, wrong D
    with pytest.raises(ValueError, match="init_embeddings"):
        run_mask_inversion(
            clip_engine, _rand_image(seed=0), _rect_masks(),
            MaskInversionConfig(iterations=2), init_embeddings=bad)


@pytest.mark.parametrize("use_init", [False, True])
def test_alpha_reg_anchors_at_init(clip_engine, use_init):
    # The alpha regulariser pulls the LET toward its own init (the global
    # embedding by default, or the supplied seed). At step 0 the LET *is* the
    # anchor, so their cosine is 1 and reg[0] == 0 for either init source.
    init = (torch.randn(2, EMBED_DIM, generator=torch.Generator().manual_seed(6))
            if use_init else None)
    result = run_mask_inversion(
        clip_engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=3, lr=0.1, alpha=5.0),
        init_embeddings=init)

    assert result.reg_trace[0] < 1e-5


# ---------------------------------------------------------------------------
# 11. SigLIP2 adaptation: robust-norm quantile (sink denoising)
# ---------------------------------------------------------------------------

def test_robust_norm_resists_single_outlier():
    # Uniform bulk 0..1 plus one huge outlier. Min-max pins the max to the
    # outlier and crushes the bulk toward 0; robust-norm clips the tail so the
    # bulk keeps its spread -> larger std.
    bulk = torch.linspace(0.0, 1.0, steps=99)
    x = torch.cat([bulk, torch.tensor([100.0])]).view(1, 1, 100)

    mm = _min_max(x)
    rn = _robust_norm(x, 0.95)

    assert rn.min() >= 0.0 and rn.max() <= 1.0
    assert rn.std() > mm.std()


@pytest.mark.parametrize("bad_q", [0.5, 1.0, 0.3, 1.2])
def test_robust_norm_invalid_quantile_raises(bad_q):
    x = torch.rand(1, 1, 16)
    with pytest.raises(ValueError, match="quantile"):
        _robust_norm(x, bad_q)


def test_run_mask_inversion_robust_norm_runs(siglip_engine):
    result = run_mask_inversion(
        siglip_engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=3, lr=0.1, robust_norm_quantile=0.9))

    assert result.expl_maps.min() >= 0.0 and result.expl_maps.max() <= 1.0


# ---------------------------------------------------------------------------
# 12. SigLIP2 adaptation: key-side conditioning (run_key_bias_pooling)
# ---------------------------------------------------------------------------

def test_key_bias_identity_at_zero_iterations(siglip_model):
    # bias == 0 reproduces the MAP head's own pooler_output exactly.
    engine = SiglipLeGrad(
        siglip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE)
    image = _rand_image(seed=0)

    result = run_key_bias_pooling(
        engine, image, _rect_masks(), KeyBiasConfig(iterations=0))

    out = siglip_model.vision_model(
        pixel_values=engine.preprocess(image), interpolate_pos_encoding=True)
    ref = F.normalize(out.pooler_output, dim=-1)         # (1, HIDDEN)

    cos = (result.embeddings * ref).sum(dim=-1)          # (R,)
    assert tuple(result.embeddings.shape) == (2, HIDDEN)
    assert (cos > 0.9999).all()
    assert result.dice_trace == []


def test_key_bias_optimises_and_contract(siglip_engine):
    result = run_key_bias_pooling(
        siglip_engine, _rand_image(seed=0), _rect_masks(),
        KeyBiasConfig(iterations=30, lr=0.5))

    # Embeddings: (R, D), unit-norm.
    assert tuple(result.embeddings.shape) == (2, HIDDEN)
    assert torch.allclose(result.embeddings.norm(dim=-1), torch.ones(2), atol=1e-5)

    # Attention maps at mask resolution, in [0, 1].
    assert tuple(result.attn_maps.shape) == (2, IMAGE_SIZE, IMAGE_SIZE)
    assert result.attn_maps.min() >= 0.0 and result.attn_maps.max() <= 1.0

    # Final IoU: one per mask, in [0, 1].
    assert len(result.final_iou) == 2
    assert all(0.0 <= iou <= 1.0 for iou in result.final_iou)

    # Key-side steering matches the masks: mean Dice drops over the run.
    assert np.mean(result.dice_trace[-1]) < np.mean(result.dice_trace[0])


def test_key_bias_empty_mask_raises(siglip_engine):
    masks = torch.zeros(2, IMAGE_SIZE, IMAGE_SIZE)
    masks[0, 10:20, 10:20] = 1.0  # mask 1 stays empty
    with pytest.raises(ValueError, match="empty mask"):
        run_key_bias_pooling(
            siglip_engine, _rand_image(seed=0), masks, KeyBiasConfig(iterations=2))


def test_key_bias_wrong_ndim_raises(siglip_engine):
    masks = torch.ones(IMAGE_SIZE, IMAGE_SIZE)  # 2-D, missing the R axis
    with pytest.raises(ValueError, match=r"\(R, H, W\)"):
        run_key_bias_pooling(
            siglip_engine, _rand_image(seed=0), masks, KeyBiasConfig(iterations=2))


def test_key_bias_requires_map_head(clip_engine):
    # CLIP has no MAP-head attention to bias -> fail fast.
    with pytest.raises(TypeError, match="MAP-head"):
        run_key_bias_pooling(
            clip_engine, _rand_image(seed=0), _rect_masks(),
            KeyBiasConfig(iterations=2))


def test_key_bias_capture_fast_path_matches_recompute(siglip_engine):
    # A SigLIP capture stashes the post-LN trunk tokens; passing it must give
    # the same result as re-forwarding the trunk from the image.
    image = _rand_image(seed=0)
    cap = siglip_engine.capture(siglip_engine.preprocess(image), num_masks=2)
    assert cap.post_ln_tokens is not None

    slow = run_key_bias_pooling(
        siglip_engine, image, _rect_masks(), KeyBiasConfig(iterations=5))
    fast = run_key_bias_pooling(
        siglip_engine, image, _rect_masks(), KeyBiasConfig(iterations=5),
        capture=cap)

    assert torch.allclose(slow.embeddings, fast.embeddings, atol=1e-5)
    assert torch.allclose(slow.attn_maps, fast.attn_maps, atol=1e-5)
    assert np.allclose(slow.dice_trace, fast.dice_trace, atol=1e-6)


# ---------------------------------------------------------------------------
# 13. sink_patches diagnostic on the result
# ---------------------------------------------------------------------------

def test_sink_patches_reported_when_correction_on(siglip_engine):
    image = _rand_image(seed=0)
    masks = _rect_masks()
    cap = siglip_engine.capture(siglip_engine.preprocess(image), num_masks=2)

    result = run_mask_inversion(
        siglip_engine, image, masks, MaskInversionConfig(iterations=2),
        capture=cap)

    assert result.sink_patches is not None
    assert result.sink_patches == int(cap.sink_zero_mask.sum())


def test_sink_patches_none_without_empty_embedding(siglip_model):
    engine = SiglipLeGrad(
        siglip_model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE,
        empty_embedding=None)
    result = run_mask_inversion(
        engine, _rand_image(seed=0), _rect_masks(),
        MaskInversionConfig(iterations=2))

    assert result.sink_patches is None


# ---------------------------------------------------------------------------
# 14. MaskInversion §3.3 gradient decomposition (opt-in fast path)
# ---------------------------------------------------------------------------

def _masks(count: int) -> torch.Tensor:
    """``count`` distinct non-empty rectangle masks, shape (count, 64, 64)."""
    m = torch.zeros(count, IMAGE_SIZE, IMAGE_SIZE)
    for r in range(count):
        top = (5 * r) % 32
        m[r, top:top + 24, (7 * r) % 32:(7 * r) % 32 + 28] = 1.0
    return m


def test_fast_decomposition_reproduces_probability_gradient(clip_engine):
    # The decomposition is exact: the analytic d score / d probs must equal the
    # double-backward one it replaces, elementwise.
    px = clip_engine.preprocess(_rand_image(seed=20))
    cap = clip_engine.capture(px, 3)
    emb = F.normalize(
        torch.randn(3, EMBED_DIM, generator=torch.Generator().manual_seed(21)), dim=-1)

    fast = clip_engine.build_fast_decomposition(cap)
    assert len(fast) == len(cap.attn_probs)

    for layer, (target, probs) in zip(fast, zip(cap.layer_targets, cap.attn_probs)):
        reference = torch.autograd.grad(
            (emb * target).sum(), probs, retain_graph=True)[0]
        analytic = layer.grad_probs(emb)
        assert analytic.shape == reference.shape
        scale = reference.abs().max()
        assert (analytic - reference).abs().max() < 1e-6 * max(float(scale), 1.0)


@pytest.mark.parametrize("layer_index", [-1, -2])
def test_fast_map_matches_vanilla_map(clip_engine, clip_model, layer_index):
    engine = ClipLeGrad(clip_model, MEAN, STD, layer_index=layer_index,
                        image_size=IMAGE_SIZE)
    cap = engine.capture(engine.preprocess(_rand_image(seed=22)), 4)
    emb = torch.randn(4, EMBED_DIM, generator=torch.Generator().manual_seed(23))

    slow = engine.explainability_map(cap, emb, create_graph=False)
    quick = engine.explainability_map_fast(cap, engine.build_fast_decomposition(cap), emb)

    assert torch.allclose(slow, quick, atol=1e-6)


def test_fast_map_gradient_matches_vanilla_gradient(clip_engine):
    # The whole point is the *backward*: the LET gradient the optimiser steps on
    # must be the same whether it came through a double backward or the
    # contraction.
    cap = clip_engine.capture(clip_engine.preprocess(_rand_image(seed=24)), 3)
    masks = _masks(3)
    fast = clip_engine.build_fast_decomposition(cap)

    grads = []
    for maker in (lambda e: clip_engine.explainability_map(cap, e),
                  lambda e: clip_engine.explainability_map_fast(cap, fast, e)):
        emb = cap.global_embedding.detach().clone().requires_grad_(True)
        expl = F.interpolate(maker(emb), size=masks.shape[-2:], mode="bilinear")[:, 0]
        grads.append(torch.autograd.grad(soft_dice_loss(expl, masks).mean(), emb)[0])

    assert torch.allclose(grads[0], grads[1], atol=1e-6)


@pytest.mark.parametrize("num_masks", [1, 3])
@pytest.mark.parametrize("alpha, quantile", [(0.0, None), (5.0, 0.9)])
def test_fast_decomposition_end_to_end_equivalence(clip_engine, num_masks,
                                                   alpha, quantile):
    # Primary evidence: K optimiser steps of the fast path land on the same
    # embeddings (and the same Dice trace) as the vanilla path.
    image = _rand_image(seed=25)
    masks = _masks(num_masks)
    kwargs = dict(iterations=6, lr=0.1, alpha=alpha, robust_norm_quantile=quantile)

    slow = run_mask_inversion(clip_engine, image, masks,
                              MaskInversionConfig(**kwargs))
    quick = run_mask_inversion(clip_engine, image, masks,
                               MaskInversionConfig(fast_decomposition=True, **kwargs))

    assert torch.allclose(slow.embeddings, quick.embeddings, atol=1e-5)
    assert np.allclose(slow.dice_trace, quick.dice_trace, atol=1e-6)
    assert np.allclose(slow.reg_trace, quick.reg_trace, atol=1e-6)
    assert torch.allclose(slow.expl_maps, quick.expl_maps, atol=1e-5)
    assert np.allclose(slow.final_iou, quick.final_iou, atol=1e-6)


def test_fast_decomposition_default_is_off():
    # Default OFF: existing runs keep the vanilla path bit-for-bit.
    assert MaskInversionConfig().fast_decomposition is False


def test_fast_decomposition_unsupported_engine_fails_fast(siglip_engine):
    # No silent fallback — a SigLIP run must not quietly keep the slow path.
    with pytest.raises(NotImplementedError, match="§3.3"):
        run_mask_inversion(
            siglip_engine, _rand_image(seed=26), _rect_masks(),
            MaskInversionConfig(iterations=2, fast_decomposition=True))


def test_fast_decomposition_rejects_foreign_capture(clip_engine, siglip_engine):
    # A SigLIP capture has no stashed block inputs to linearise around.
    cap = siglip_engine.capture(siglip_engine.preprocess(_rand_image(seed=27)), 2)
    with pytest.raises(ValueError, match="block_inputs"):
        clip_engine.build_fast_decomposition(cap)


def test_fast_decomposition_detects_structure_mismatch():
    # The linearisation is re-derived from the block's modules rather than read
    # off the autograd graph, so it is checked against the capture's own score
    # target: a backbone that moved under the capture is caught, not absorbed.
    # Own model (never the shared fixture) — this test mutates weights.
    torch.manual_seed(0)
    model = _build_clip()
    engine = ClipLeGrad(model, MEAN, STD, layer_index=-1, image_size=IMAGE_SIZE)
    cap = engine.capture(engine.preprocess(_rand_image(seed=28)), 2)

    # Perturb a single output channel: a *uniform* bias shift would be removed
    # exactly by the post_layernorm and is genuinely invisible in the target.
    with torch.no_grad():
        model.vision_model.encoder.layers[-1].mlp.fc2.bias[0].add_(1.0)

    with pytest.raises(RuntimeError, match="disagrees with"):
        engine.build_fast_decomposition(cap)
