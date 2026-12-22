"""Contract tests for the ``pool_head`` adapter strategy on CLS-pool backbones
(CLIP and DINOv3.txt; see :class:`models.finetune_adapter.CLSPoolFinetuneAdapter`).

CLIP/DINOv3.txt ship no separate MAP head — the global embedding IS the CLS
token, produced by the final vision block attending over the patch tokens.
``freeze_except_pool_head`` unfreezes exactly that block in place (via
``BaseVLM.pooling_head()``), mirroring SigLIP2's ``pool_head`` recipe: the
frozen encoder produces patch tokens, and only the pooling tail trains, with
NO separate region/global head split (unlike the dual-pool-head recipe).

Two properties this rests on:

1. GLOBAL IS REPRODUCED EXACTLY AT STEP 0. Before any training, pooling over
   *every* patch must equal ``image_features`` bit-for-bit — this is what lets
   ``eval_at_start`` log a true zero-shot baseline. If it does not, the region
   pooling path is miswired relative to the model's own forward.
2. ``freeze_except_pool_head`` unfreezes only the pooling head's parameters —
   region pooling must produce gradients there and nowhere else in the
   backbone.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from transformers import CLIPConfig, CLIPModel

from finetune.adapters import apply_strategy
from models.clip import CLIP
from models.dinov3txt import DINOv3Txt
from models.finetune_adapter import DINOv3TxtFinetuneAdapter, build_finetune_adapter


def _tiny_clip() -> CLIP:
    """A 6-layer random-init CLIP — small enough to run on CPU in a test."""
    cfg = CLIPConfig()
    cfg.vision_config.num_hidden_layers = 6
    cfg.vision_config.hidden_size = 64
    cfg.vision_config.num_attention_heads = 4
    cfg.vision_config.intermediate_size = 128
    cfg.vision_config.image_size = 32
    cfg.vision_config.patch_size = 16
    cfg.projection_dim = 32
    cfg.text_config.num_hidden_layers = 2
    cfg.text_config.hidden_size = 64
    cfg.text_config.num_attention_heads = 4
    cfg.text_config.intermediate_size = 128

    vlm = CLIP.__new__(CLIP)
    vlm.model = CLIPModel(cfg).eval()
    vlm.device = torch.device("cpu")
    vlm.model_id = "tiny-clip"
    vlm._patch_size = 16
    vlm._image_size = 32
    vlm._text_max_length = cfg.text_config.max_position_embeddings
    vlm.processor = None
    return vlm


def _pool_head_adapter():
    ad = build_finetune_adapter(_tiny_clip())
    apply_strategy(ad, "pool_head")
    return ad.eval()


def test_global_embedding_is_preserved_exactly():
    """Pooling over ALL patches == the backbone's own global embedding."""
    ad = _pool_head_adapter()
    pv = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        pooled = ad.global_features_from_tokens(ad.patch_tokens(pv))
        ref = ad.image_features(pv)
    assert (pooled - ref).abs().max().item() < 1e-5


def test_freeze_except_pool_head_unfreezes_only_last_block():
    ad = _pool_head_adapter()
    vm = ad.vlm.model.vision_model
    for i, layer in enumerate(vm.encoder.layers):
        expect_trainable = i == len(vm.encoder.layers) - 1
        assert all(p.requires_grad == expect_trainable for p in layer.parameters()), i
    assert all(p.requires_grad for p in vm.post_layernorm.parameters())
    assert all(p.requires_grad for p in ad.vlm.model.visual_projection.parameters())
    assert not any(p.requires_grad for p in ad.vlm.model.text_model.parameters())


def test_region_pooling_matches_global_over_the_full_patch_grid():
    """Pooling a region that covers every patch must equal the global embedding."""
    ad = _pool_head_adapter()
    pv = torch.randn(1, 3, 32, 32)
    tokens = ad.patch_tokens(pv)
    n_patches = tokens.shape[1] - ad.num_prefix_tokens
    idx = torch.arange(n_patches).unsqueeze(0)
    mask = torch.ones_like(idx, dtype=torch.bool)
    with torch.no_grad():
        region = ad.pool_regions_from_tokens(tokens, idx, mask, torch.tensor([0]))
        ref = ad.global_features_from_tokens(tokens)
    assert (region - ref).abs().max().item() < 1e-5


def test_region_pooling_gradients_reach_only_the_pool_head():
    ad = _pool_head_adapter()
    pv = torch.randn(2, 3, 32, 32)
    idx = torch.tensor([[0, 1, -1], [2, 3, -1]])
    out = ad.pool_regions_from_tokens(ad.patch_tokens(pv), idx, idx >= 0, torch.tensor([0, 1]))
    out.sum().backward()

    vm = ad.vlm.model.vision_model
    last_block_params = list(vm.encoder.layers[-1].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in last_block_params)
    for layer in vm.encoder.layers[:-1]:
        assert not any(p.grad is not None for p in layer.parameters())


@pytest.mark.parametrize("bad_shape", [(2, 3, 40, 40)])
def test_patch_tokens_stops_one_block_short_of_last_hidden_state(bad_shape):
    """patch_tokens() must be the pooler's INPUT, not last_hidden_state (its output)."""
    ad = _pool_head_adapter()
    pv = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        tokens = ad.patch_tokens(pv)
        vm = ad.vlm.model.vision_model
        full = vm.embeddings(pv)
        full = vm.pre_layrnorm(full)
        for layer in vm.encoder.layers[:-1]:
            full = layer(full, attention_mask=None)
    assert torch.equal(tokens, full)


# ----------------------------------------------------------------------------
# DINOv3.txt: pooling_head() must expose ONLY head.blocks[-1] (+ln_final+proj),
# never head.blocks[0] — that block is part of the FROZEN trunk (applied to the
# full sequence by backbone_tokens_grad), not the pooler. Returning the whole
# head here would let freeze_except_pool_head train two attention layers where
# SigLIP2/CLIP train one. A real bug that regressed once; stub the hub model
# rather than downloading the gated DINOv3 checkpoint in a unit test.
# ----------------------------------------------------------------------------


class _StubHead(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.ln_final = nn.LayerNorm(dim)
        self.linear_projection = nn.Linear(dim, dim)


class _StubModelConfig:
    embed_dim = 16


class _StubVisualModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.head = _StubHead(dim)
        self.num_register_tokens = 4


class _StubDinoTxtModel(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.visual_model = _StubVisualModel(dim)
        self.text_model = nn.Linear(dim, dim)
        self.model_config = _StubModelConfig()
        self.logit_scale = nn.Parameter(torch.tensor(0.0))


def _stub_dinov3txt() -> DINOv3Txt:
    vlm = DINOv3Txt.__new__(DINOv3Txt)
    vlm.model = _StubDinoTxtModel()
    vlm.device = torch.device("cpu")
    return vlm


def test_dinov3txt_pooling_head_excludes_first_head_block():
    vlm = _stub_dinov3txt()
    head = vlm.pooling_head()
    head_params = {id(p) for p in head.parameters()}
    block0_params = {id(p) for p in vlm.model.visual_model.head.blocks[0].parameters()}
    block1_params = {id(p) for p in vlm.model.visual_model.head.blocks[-1].parameters()}
    assert head_params.isdisjoint(block0_params), (
        "pooling_head() must not include head.blocks[0] — it belongs to the "
        "frozen trunk, not the pooler."
    )
    assert block1_params <= head_params


def test_freeze_except_pool_head_leaves_first_dino_head_block_frozen():
    vlm = _stub_dinov3txt()
    ad = DINOv3TxtFinetuneAdapter(vlm)
    apply_strategy(ad, "pool_head")
    head = vlm.model.visual_model.head
    assert not any(p.requires_grad for p in head.blocks[0].parameters())
    assert all(p.requires_grad for p in head.blocks[-1].parameters())
    assert all(p.requires_grad for p in head.ln_final.parameters())
    assert all(p.requires_grad for p in head.linear_projection.parameters())
    assert not any(p.requires_grad for p in vlm.model.text_model.parameters())


# ----------------------------------------------------------------------------
# DINOv3.txt: forward-pass numeric contract — the same properties the CLIP
# tests above check (global == image_features at step 0, region-over-full-grid
# == global, gradients reach only the pool head, patch_tokens stops one block
# short). ``_StubHead`` above uses plain ``nn.Linear`` blocks, which can't
# exercise this: ``pool_cls_over_region_grad`` / ``_head_block_masked`` index
# real self-attention internals (``block.norm1``, ``attn.qkv``,
# ``attn.num_heads``, ...), so this fixture hand-builds tiny but real
# self-attention blocks instead.
# ----------------------------------------------------------------------------

_DIM, _HEADS, _PROJ_DIM = 16, 2, 8
_NUM_REGISTERS, _NUM_PATCHES, _IMAGE_SIDE = 2, 4, 8


class _FakeAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.num_heads = heads
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Identity()


class _FakeSelfAttentionBlock(nn.Module):
    """Pre-LN self-attention + pre-LN MLP, both residual — the exact shape
    ``DINOv3Txt._head_block_masked`` expects. ``forward`` delegates to that
    same (real, production) method with an all-valid mask, so calling a block
    directly — as ``backbone_tokens_grad`` does for ``blocks[0]`` and this
    file's reference ``encode_image`` does for both blocks — is bit-identical
    to the masked path with nothing actually masked out (as
    ``pool_cls_over_region_grad`` computes for ``blocks[-1]`` over a region
    covering every patch).
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _FakeAttention(dim, heads)
        self.ls1 = nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.ls2 = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keep = torch.ones(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)
        return DINOv3Txt._head_block_masked(self, x, keep)


class _FakeDinoHead(nn.Module):
    def __init__(self, dim: int, heads: int, proj_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_FakeSelfAttentionBlock(dim, heads), _FakeSelfAttentionBlock(dim, heads)]
        )
        self.ln_final = nn.LayerNorm(dim)
        self.linear_projection = nn.Linear(dim, proj_dim)


class _FakeDinoVisualModel(nn.Module):
    """Stand-in for dinov3's VisionTower: a learned CLS/register embedding
    plus a linear "patchifier" feeding the dinotxt head. Backbone realism
    doesn't matter here — only the pool-head wiring downstream of it
    (freeze / pool / patch_tokens) is under test.
    """

    def __init__(
        self, dim: int, heads: int, proj_dim: int, num_registers: int, num_patches: int, image_numel: int
    ):
        super().__init__()
        self.num_register_tokens = num_registers
        self.cls_token = nn.Parameter(torch.randn(dim))
        self.register_tokens = nn.Parameter(torch.randn(num_registers, dim))
        self.patch_proj = nn.Linear(image_numel, num_patches * dim)
        self._num_patches = num_patches
        self._dim = dim
        self.head = _FakeDinoHead(dim, heads, proj_dim)

    def get_backbone_features(self, pixel_values: torch.Tensor):
        b = pixel_values.shape[0]
        cls_token = self.cls_token.expand(b, -1)
        register_tokens = self.register_tokens.expand(b, -1, -1)
        patch_tokens = self.patch_proj(pixel_values.flatten(1)).view(b, self._num_patches, self._dim)
        return cls_token, patch_tokens, register_tokens


class _FakeDinoModelConfig:
    def __init__(self, embed_dim: int):
        self.embed_dim = embed_dim


class _FakeDinoTxtModel(nn.Module):
    """Stand-in for the dinotxt ``model`` object DINOv3Txt wraps — with a real
    (tiny) ``encode_image`` so the "global == image_features" parity check has
    something genuine to compare against.
    """

    def __init__(
        self, dim: int, heads: int, proj_dim: int, num_registers: int, num_patches: int, image_numel: int
    ):
        super().__init__()
        self.visual_model = _FakeDinoVisualModel(
            dim, heads, proj_dim, num_registers, num_patches, image_numel
        )
        self.text_model = nn.Linear(dim, dim)
        self.model_config = _FakeDinoModelConfig(2 * proj_dim)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def encode_image(self, pixel_values: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        vt = self.visual_model
        cls_token, patch_tokens, register_tokens = vt.get_backbone_features(pixel_values)
        seq = torch.cat([cls_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        for block in vt.head.blocks:
            seq = block(seq)  # unmasked, full sequence — mirrors pretrained behaviour
        seq = vt.head.ln_final(seq)
        seq = vt.head.linear_projection(seq)
        p = 1 + vt.num_register_tokens
        cls_part = seq[:, 0]
        patch_mean = seq[:, p:].mean(dim=1)
        return torch.cat([cls_part, patch_mean], dim=-1)


def _tiny_dinov3txt() -> DINOv3Txt:
    """A tiny fake DINOv3.txt (no gated hub weights) with real self-attention
    blocks, exercising the same numeric contracts as the CLIP tests above.
    """
    vlm = DINOv3Txt.__new__(DINOv3Txt)
    vlm.device = torch.device("cpu")
    vlm.hub_model = "tiny-dinov3txt"
    vlm.model = _FakeDinoTxtModel(
        _DIM, _HEADS, _PROJ_DIM, _NUM_REGISTERS, _NUM_PATCHES, image_numel=3 * _IMAGE_SIDE * _IMAGE_SIDE
    ).eval()
    vlm._tokenizer = None
    vlm._patch_size = 4
    vlm._image_size = _IMAGE_SIDE
    vlm._last_global = None
    return vlm


def _pool_head_dino_adapter():
    ad = build_finetune_adapter(_tiny_dinov3txt())
    apply_strategy(ad, "pool_head")
    return ad.eval()


def test_dino_global_embedding_is_preserved_exactly():
    """Pooling over ALL patches == the backbone's own global embedding."""
    ad = _pool_head_dino_adapter()
    pv = torch.randn(2, 3, _IMAGE_SIDE, _IMAGE_SIDE)
    with torch.no_grad():
        pooled = ad.global_features_from_tokens(ad.patch_tokens(pv))
        ref = ad.image_features(pv)
    assert (pooled - ref).abs().max().item() < 1e-5


def test_dino_region_pooling_matches_global_over_the_full_patch_grid():
    """Pooling a region that covers every patch must equal the global embedding."""
    ad = _pool_head_dino_adapter()
    pv = torch.randn(1, 3, _IMAGE_SIDE, _IMAGE_SIDE)
    tokens = ad.patch_tokens(pv)
    n_patches = tokens.shape[1] - ad.num_prefix_tokens
    idx = torch.arange(n_patches).unsqueeze(0)
    mask = torch.ones_like(idx, dtype=torch.bool)
    with torch.no_grad():
        region = ad.pool_regions_from_tokens(tokens, idx, mask, torch.tensor([0]))
        ref = ad.global_features_from_tokens(tokens)
    assert (region - ref).abs().max().item() < 1e-5


def test_dino_region_pooling_gradients_reach_only_the_pool_head():
    ad = _pool_head_dino_adapter()
    pv = torch.randn(2, 3, _IMAGE_SIDE, _IMAGE_SIDE)
    idx = torch.tensor([[0, 1, -1], [2, 3, -1]])
    out = ad.pool_regions_from_tokens(ad.patch_tokens(pv), idx, idx >= 0, torch.tensor([0, 1]))
    out.sum().backward()

    head = ad.vlm.model.visual_model.head
    last_block_params = list(head.blocks[-1].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in last_block_params)
    assert not any(p.grad is not None for p in head.blocks[0].parameters())
    assert not any(p.grad is not None for p in ad.vlm.model.visual_model.patch_proj.parameters())


def test_dino_patch_tokens_stops_one_block_short_of_head_output():
    """patch_tokens() must be head.blocks[-1]'s INPUT, not the head's final output."""
    ad = _pool_head_dino_adapter()
    pv = torch.randn(2, 3, _IMAGE_SIDE, _IMAGE_SIDE)
    with torch.no_grad():
        tokens = ad.patch_tokens(pv)
        vt = ad.vlm.model.visual_model
        cls_token, patch_tokens, register_tokens = vt.get_backbone_features(pv)
        seq = torch.cat([cls_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        seq = vt.head.blocks[0](seq)
    assert torch.equal(tokens, seq)


# ----------------------------------------------------------------------------
# EVA02-CLIP (open_clip / timm's Eva trunk): same numeric contracts as CLIP
# above, but using the REAL pretrained ViT-B/16 checkpoint rather than a
# synthetic tiny config — timm's Eva trunk (RoPE + sub-LN attention + SwiGLU)
# is intricate enough that hand-building a tiny random instance risks not
# matching the real wiring, and EVA02-B-16 (12-layer ViT-B, single-image
# batches) is small enough to run on CPU in a test. This is the load-bearing
# check for models.eva_clip.EvaClip.pool_cls_over_region_grad's bit-exact
# reproduction of EvaBlock/EvaAttention.forward (RoPE table sliced by patch
# index, sub-LN, SwiGLU) — see that method's docstring.
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _eva02_pool_head_adapter():
    from models.eva_clip import EvaClip

    vlm = EvaClip(device="cpu")
    ad = build_finetune_adapter(vlm)
    apply_strategy(ad, "pool_head")
    return ad.eval()


def test_eva02_global_embedding_is_preserved_exactly(_eva02_pool_head_adapter):
    """Pooling over ALL patches == the backbone's own global embedding."""
    ad = _eva02_pool_head_adapter
    pv = torch.randn(2, 3, ad.vlm.image_size, ad.vlm.image_size)
    with torch.no_grad():
        pooled = ad.global_features_from_tokens(ad.patch_tokens(pv))
        ref = ad.image_features(pv)
    assert (pooled - ref).abs().max().item() < 1e-4


def test_eva02_region_pooling_matches_global_over_the_full_patch_grid(_eva02_pool_head_adapter):
    """Pooling a region that covers every patch must equal the global embedding."""
    ad = _eva02_pool_head_adapter
    pv = torch.randn(1, 3, ad.vlm.image_size, ad.vlm.image_size)
    tokens = ad.patch_tokens(pv)
    n_patches = tokens.shape[1] - ad.num_prefix_tokens
    idx = torch.arange(n_patches).unsqueeze(0)
    mask = torch.ones_like(idx, dtype=torch.bool)
    with torch.no_grad():
        region = ad.pool_regions_from_tokens(tokens, idx, mask, torch.tensor([0]))
        ref = ad.global_features_from_tokens(tokens)
    assert (region - ref).abs().max().item() < 1e-4


def test_eva02_region_pooling_gradients_reach_only_the_pool_head(_eva02_pool_head_adapter):
    ad = _eva02_pool_head_adapter
    pv = torch.randn(2, 3, ad.vlm.image_size, ad.vlm.image_size)
    idx = torch.tensor([[0, 1, -1], [2, 3, -1]])
    out = ad.pool_regions_from_tokens(ad.patch_tokens(pv), idx, idx >= 0, torch.tensor([0, 1]))
    out.sum().backward()

    trunk = ad.vlm.model.visual.trunk
    last_block_params = list(trunk.blocks[-1].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in last_block_params)
    for blk in trunk.blocks[:-1]:
        assert not any(p.grad is not None for p in blk.parameters())
    # Module-scoped fixture: leave grads clean for the next test.
    for p in ad.parameters():
        p.grad = None


def test_eva02_patch_tokens_stops_one_block_short_of_last_hidden_state(_eva02_pool_head_adapter):
    """patch_tokens() must be the pooler's INPUT, not the full-trunk output."""
    ad = _eva02_pool_head_adapter
    pv = torch.randn(2, 3, ad.vlm.image_size, ad.vlm.image_size)
    with torch.no_grad():
        tokens = ad.patch_tokens(pv)
        trunk = ad.vlm.model.visual.trunk
        x = trunk.patch_embed(pv)
        x, rope = trunk._pos_embed(x)
        x = trunk.norm_pre(x)
        for blk in trunk.blocks[:-1]:
            x = blk(x, rope=rope)
    assert torch.equal(tokens, x)


def test_eva02_freeze_except_pool_head_unfreezes_only_last_block(_eva02_pool_head_adapter):
    ad = _eva02_pool_head_adapter
    trunk = ad.vlm.model.visual.trunk
    for i, blk in enumerate(trunk.blocks):
        expect_trainable = i == len(trunk.blocks) - 1
        assert all(p.requires_grad == expect_trainable for p in blk.parameters()), i
    assert all(p.requires_grad for p in trunk.norm.parameters())
    assert all(p.requires_grad for p in trunk.head.parameters())
    assert not any(p.requires_grad for p in ad.vlm.model.text.parameters())


def test_eva02_lora_all_wraps_expected_modules():
    """The exact adapter recipe conf/finetune/aaai_s1_qwen_eva02_loraall_hn.yaml
    uses: LoRA on blocks 0..10, block 11 (the pooling head) fully trained,
    untouched by LoRA — mirrors CLIP's num_last_layers=23/skip_last_layers=1
    split (see aaai_s1_clip_loraall.yaml) for EVA02's 12 blocks.
    """
    import peft

    from models.eva_clip import EvaClip

    vlm = EvaClip(device="cpu")
    ad = build_finetune_adapter(vlm)
    apply_strategy(
        ad, "lora",
        r=4, alpha=8, dropout=0.0, bias="none",
        num_last_layers=11, skip_last_layers=1, map_head="full",
        gradient_checkpointing=False,
    )
    lora_module_names = [
        n for n, m in ad.named_modules() if isinstance(m, peft.tuners.lora.Linear)
    ]
    assert any("blocks.10.attn.q_proj" in n for n in lora_module_names)
    assert not any("blocks.11.attn" in n for n in lora_module_names)

    trunk = ad.vlm.model.visual.trunk
    assert all(p.requires_grad for p in trunk.blocks[-1].parameters())
    assert all(p.requires_grad for p in trunk.norm.parameters())
    assert all(p.requires_grad for p in trunk.head.parameters())
