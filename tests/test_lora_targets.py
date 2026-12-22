"""Hermetic tests for LoRA target resolution (synthetic tower)."""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from finetune.adapters import _resolve_lora_targets
from models.base_vlm import BaseVLM
from models.finetune_adapter import FinetuneAdapter

BASE = ["q_proj", "k_proj", "v_proj", "out_proj"]


def make_vision_tower(n_layers: int = 4, dim: int = 8, heads: int = 2) -> nn.Module:
    """A minimal stand-in for SigLIP's vision_model structure."""
    def block() -> nn.Module:
        b = nn.Module()
        attn = nn.Module()
        attn.q_proj = nn.Linear(dim, dim)
        attn.k_proj = nn.Linear(dim, dim)
        attn.v_proj = nn.Linear(dim, dim)
        attn.out_proj = nn.Linear(dim, dim)
        b.self_attn = attn
        return b

    tower = nn.Module()
    encoder = nn.Module()
    encoder.layers = nn.ModuleList([block() for _ in range(n_layers)])
    tower.encoder = encoder

    head = nn.Module()
    mlp = nn.Module()
    mlp.fc1 = nn.Linear(dim, dim * 2)
    mlp.fc2 = nn.Linear(dim * 2, dim)
    head.mlp = mlp
    head.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
    head.probe = nn.Parameter(torch.randn(1, 1, dim))
    head.layernorm = nn.LayerNorm(dim)
    tower.head = head
    return tower


def test_targets_last_two_layers_no_head():
    tower = make_vision_tower(n_layers=4)
    targets = _resolve_lora_targets(tower, BASE, num_last_layers=2, map_head="none")
    assert set(targets) == {
        f"encoder.layers.{i}.self_attn.{n}" for i in (2, 3) for n in BASE
    }


def test_targets_lora_mlp_adds_head_mlp_only():
    tower = make_vision_tower(n_layers=4)
    targets = _resolve_lora_targets(tower, BASE, num_last_layers=1, map_head="lora_mlp")
    assert "head.mlp.fc1" in targets and "head.mlp.fc2" in targets
    assert any("encoder.layers" in t for t in targets)
    assert not any(("attention" in t or "probe" in t or "layernorm" in t) for t in targets)


def test_targets_full_head_adds_no_head_targets():
    tower = make_vision_tower(n_layers=4)
    targets = _resolve_lora_targets(tower, BASE, num_last_layers=2, map_head="full")
    # "full" trains the head as plain weights -> no head LoRA targets at all.
    assert set(targets) == {
        f"encoder.layers.{i}.self_attn.{n}" for i in (2, 3) for n in BASE
    }


def test_invalid_num_last_layers_fails_fast():
    tower = make_vision_tower(n_layers=4)
    with pytest.raises(ValueError):
        _resolve_lora_targets(tower, BASE, num_last_layers=5, map_head="none")


def test_targets_skip_last_layers():
    """skip_last_layers shifts the LoRA'd window away from the tower's end."""
    tower = make_vision_tower(n_layers=6)
    t = _resolve_lora_targets(tower, BASE, num_last_layers=2, map_head="none", skip_last_layers=1)
    # last-2 ending 1 before the end = blocks 3,4 (not 4,5).
    assert {int(x.split(".")[2]) for x in t} == {3, 4}


def test_targets_skip_out_of_range_fails():
    tower = make_vision_tower(n_layers=4)
    with pytest.raises(ValueError):
        _resolve_lora_targets(tower, BASE, num_last_layers=4, map_head="none", skip_last_layers=1)


def make_blocks_style_tower(n_layers: int = 4, dim: int = 8) -> nn.Module:
    """A stand-in for a DINOv3.txt-shaped tower: ``backbone.blocks[i].attn.{qkv,proj}``."""
    def block() -> nn.Module:
        b = nn.Module()
        attn = nn.Module()
        attn.qkv = nn.Linear(dim, dim * 3)
        attn.proj = nn.Linear(dim, dim)
        b.attn = attn
        return b

    tower = nn.Module()
    backbone = nn.Module()
    backbone.blocks = nn.ModuleList([block() for _ in range(n_layers)])
    tower.backbone = backbone
    return tower


def test_targets_custom_block_container_and_attn_attr():
    """block_container/attn_attr generalize target resolution to non-HF layouts."""
    tower = make_blocks_style_tower(n_layers=4)
    targets = _resolve_lora_targets(
        tower, ["qkv", "proj"], num_last_layers=2, map_head="none",
        block_container="backbone.blocks", attn_attr="attn",
    )
    assert set(targets) == {
        f"backbone.blocks.{i}.attn.{n}" for i in (2, 3) for n in ("qkv", "proj")
    }


def test_custom_block_container_missing_fails_fast():
    tower = make_vision_tower(n_layers=4)  # no 'backbone' attribute
    with pytest.raises(ValueError, match="backbone.blocks"):
        _resolve_lora_targets(
            tower, ["qkv", "proj"], num_last_layers=2, map_head="none",
            block_container="backbone.blocks", attn_attr="attn",
        )


class _Model(nn.Module):
    def __init__(self, tower: nn.Module):
        super().__init__()
        self.vision_model = tower


class _VLM(BaseVLM):
    def __init__(self, tower: nn.Module):
        self.model = _Model(tower)

    def encode_image(self, image):
        raise NotImplementedError

    def encode_text(self, text: str):
        raise NotImplementedError

    def get_patch_tokens(self, image):
        raise NotImplementedError

    def encode_region(self, patch_tokens, indices):
        raise NotImplementedError

    def similarity(self, a, b):
        raise NotImplementedError

    def pooling_head(self) -> nn.Module:
        return self.model.vision_model.head

    def clone_pooling_head(self, n_layers: int = 1) -> nn.Module:
        assert n_layers == 1
        return copy.deepcopy(self.pooling_head())

    @property
    def patch_size(self) -> int:
        return 1

    @property
    def image_size(self) -> int:
        return 8


class _Adapter(FinetuneAdapter):
    @property
    def embed_dim(self) -> int:
        return 8

    @property
    def lora_target_modules(self) -> list[str]:
        return BASE

    def image_features(self, pixel_values):
        return pixel_values

    def encode_class_prompts(self, prompts):
        return torch.zeros(len(prompts), self.embed_dim)

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.vision_model


def test_apply_lora_last_layers_and_lora_mlp_head():
    from finetune.adapters import apply_lora

    tower = make_vision_tower(n_layers=4, dim=8, heads=2)
    adapter = _Adapter(_VLM(tower))
    apply_lora(adapter, r=4, alpha=8, dropout=0.0, num_last_layers=2, map_head="lora_mlp")

    named = dict(adapter.vlm.model.vision_model.named_parameters())

    # LoRA injected on the last two layers' projections, not earlier ones.
    assert any("encoder.layers.2.self_attn.q_proj.lora_A" in k for k in named)
    assert any("encoder.layers.3.self_attn.out_proj.lora_A" in k for k in named)
    assert not any(("encoder.layers.0." in k and "lora_" in k) for k in named)

    # Head MLP gets LoRA; its base weight stays frozen.
    assert any("head.mlp.fc1.lora_A" in k for k in named)
    frozen_base = [k for k in named if k.endswith("head.mlp.fc1.base_layer.weight")]
    assert frozen_base and not named[frozen_base[0]].requires_grad

    # Fused-MHA pooler params are unfrozen (full train).
    trainable = {k for k, p in named.items() if p.requires_grad}
    assert any(".head.attention." in k for k in trainable)
    assert any(k.endswith(".head.probe") for k in trainable)
    assert any(".head.layernorm." in k for k in trainable)


def test_apply_lora_full_map_head():
    from finetune.adapters import apply_lora

    tower = make_vision_tower(n_layers=4, dim=8, heads=2)
    adapter = _Adapter(_VLM(tower))
    apply_lora(adapter, r=4, alpha=8, dropout=0.0, num_last_layers=3, map_head="full")

    named = dict(adapter.vlm.model.vision_model.named_parameters())

    # LoRA still injected on the last three layers' projections.
    assert any("encoder.layers.3.self_attn.q_proj.lora_A" in k for k in named)
    assert not any(("encoder.layers.0." in k and "lora_" in k) for k in named)

    # No LoRA anywhere on the head — it is trained as plain weights.
    assert not any((".head." in k and "lora_" in k) for k in named)

    # The entire head is trainable: pooler AND the mlp base weights.
    trainable = {k for k, p in named.items() if p.requires_grad}
    assert any(".head.attention." in k for k in trainable)
    assert any(k.endswith(".head.probe") for k in trainable)
    assert any(".head.layernorm." in k for k in trainable)
    assert any(k.endswith(".head.mlp.fc1.weight") for k in trainable)
    assert any(k.endswith(".head.mlp.fc2.weight") for k in trainable)


def test_map_head_requires_num_last_layers():
    from finetune.adapters import apply_lora

    tower = make_vision_tower(n_layers=4)
    adapter = _Adapter(_VLM(tower))
    with pytest.raises(ValueError):
        apply_lora(adapter, map_head="full")


def test_invalid_map_head_value_fails_fast():
    from finetune.adapters import apply_lora

    tower = make_vision_tower(n_layers=4)
    adapter = _Adapter(_VLM(tower))
    with pytest.raises(ValueError):
        apply_lora(adapter, num_last_layers=2, map_head="everything")


def test_legacy_include_map_head_kwarg_rejected():
    from finetune.adapters import apply_lora

    tower = make_vision_tower(n_layers=4)
    adapter = _Adapter(_VLM(tower))
    with pytest.raises(ValueError, match="map_head"):
        apply_lora(adapter, num_last_layers=2, include_map_head=True)


# ===========================================================================
# Text-tower LoRA (apply_lora(text_num_last_layers=...))
# ===========================================================================

def make_text_tower(n_layers: int = 4, dim: int = 8) -> nn.Module:
    """A minimal stand-in for SigLIP's text_model structure (no MAP head)."""
    def block() -> nn.Module:
        b = nn.Module()
        attn = nn.Module()
        attn.q_proj = nn.Linear(dim, dim)
        attn.k_proj = nn.Linear(dim, dim)
        attn.v_proj = nn.Linear(dim, dim)
        attn.out_proj = nn.Linear(dim, dim)
        b.self_attn = attn
        return b

    tower = nn.Module()
    encoder = nn.Module()
    encoder.layers = nn.ModuleList([block() for _ in range(n_layers)])
    tower.encoder = encoder
    tower.head = nn.Linear(dim, dim)  # SigLIP text head: a plain Linear
    return tower


class _ModelWithText(nn.Module):
    def __init__(self, vision: nn.Module, text: nn.Module):
        super().__init__()
        self.vision_model = vision
        self.text_model = text


class _VLMWithText(_VLM):
    def __init__(self, vision: nn.Module, text: nn.Module):
        self.model = _ModelWithText(vision, text)


def test_apply_lora_text_tower_last_layers():
    from finetune.adapters import apply_lora

    adapter = _Adapter(_VLMWithText(make_vision_tower(4), make_text_tower(4)))
    apply_lora(
        adapter, r=4, alpha=8, dropout=0.0, num_last_layers=2, map_head="full",
        text_num_last_layers=2,
    )

    text_named = dict(adapter.vlm.model.text_model.named_parameters())
    # LoRA injected on the last two text layers' projections, not earlier ones.
    assert any("encoder.layers.2.self_attn.q_proj.lora_A" in k for k in text_named)
    assert any("encoder.layers.3.self_attn.out_proj.lora_A" in k for k in text_named)
    assert not any(("encoder.layers.0." in k and "lora_" in k) for k in text_named)
    # Text base weights and the text head stay frozen; only LoRA deltas train.
    trainable = {k for k, p in text_named.items() if p.requires_grad}
    assert trainable and all("lora_" in k for k in trainable)
    # Vision side is wrapped exactly as without the text option.
    vis_named = dict(adapter.vlm.model.vision_model.named_parameters())
    assert any("encoder.layers.3.self_attn.q_proj.lora_A" in k for k in vis_named)


def test_text_lora_default_off_keeps_text_frozen():
    from finetune.adapters import apply_lora

    adapter = _Adapter(_VLMWithText(make_vision_tower(4), make_text_tower(4)))
    apply_lora(adapter, r=4, alpha=8, dropout=0.0, num_last_layers=2, map_head="full")
    assert not any(
        p.requires_grad for p in adapter.vlm.model.text_model.parameters()
    )


def test_text_num_last_layers_out_of_range_fails_fast():
    from finetune.adapters import apply_lora

    adapter = _Adapter(_VLMWithText(make_vision_tower(4), make_text_tower(4)))
    with pytest.raises(ValueError, match="text tower"):
        apply_lora(adapter, num_last_layers=2, text_num_last_layers=5)
    # Fail-fast happened before any wrapping: both towers still vanilla.
    assert not any("lora_" in k for k, _ in adapter.vlm.model.named_parameters())


def test_text_lora_without_text_model_fails_fast():
    from finetune.adapters import apply_lora

    adapter = _Adapter(_VLM(make_vision_tower(4)))  # _Model has no text_model
    with pytest.raises(AttributeError, match="text_model"):
        apply_lora(adapter, num_last_layers=2, text_num_last_layers=2)


# ===========================================================================
# Dual pool head (lora_dual_pool_head / dual_pool_head_text_lora)
# ===========================================================================

def _head_param_ids(head) -> set[int]:
    return {id(p) for p in head.parameters()}


def test_install_region_pool_head_clones_and_unfreezes():
    adapter = _Adapter(_VLM(make_vision_tower(4)))
    for p in adapter.vlm.model.parameters():
        p.requires_grad = False

    region = adapter.install_region_pool_head()
    global_head = adapter.vlm.pooling_head()

    # Registered on the adapter, a distinct module with its own parameters.
    assert adapter.region_head is region
    assert region is not global_head
    assert _head_param_ids(region).isdisjoint(_head_param_ids(global_head))
    assert "region_head.probe" in dict(adapter.named_parameters())

    # Cloned: identical weights at init, but every param trainable.
    assert torch.allclose(region.probe, global_head.probe)
    assert all(p.requires_grad for p in region.parameters())

    # Editing the clone does not touch the global head (deep copy, not alias).
    with torch.no_grad():
        region.probe.add_(1.0)
    assert not torch.allclose(region.probe, global_head.probe)


def test_install_region_pool_head_rejects_lora_wrapped_head():
    """A LoRA-wrapped MAP head (map_head='lora_mlp') can't be cloned cleanly."""
    from finetune.adapters import apply_lora

    adapter = _Adapter(_VLM(make_vision_tower(4)))
    apply_lora(adapter, r=4, alpha=8, dropout=0.0, num_last_layers=2, map_head="lora_mlp")
    with pytest.raises(RuntimeError, match="map_head='full'"):
        adapter.install_region_pool_head()


def test_lora_dual_pool_head_strategy():
    from finetune.adapters import apply_lora_dual_pool_head

    adapter = _Adapter(_VLM(make_vision_tower(4, dim=8, heads=2)))
    apply_lora_dual_pool_head(
        adapter, r=4, alpha=8, dropout=0.0, num_last_layers=2, map_head="full"
    )

    # Region head installed + fully trainable.
    assert adapter.region_head is not None
    assert all(p.requires_grad for p in adapter.region_head.parameters())

    vis_named = dict(adapter.vlm.model.vision_model.named_parameters())
    # Shared trunk: LoRA on the last vision layers.
    assert any("encoder.layers.3.self_attn.q_proj.lora_A" in k for k in vis_named)
    assert not any(("encoder.layers.0." in k and "lora_" in k) for k in vis_named)
    # Global head (inside the vision tower) trains as plain weights.
    vis_trainable = {k for k, p in vis_named.items() if p.requires_grad}
    assert any(".head.attention." in k for k in vis_trainable)
    assert any(k.endswith(".head.probe") for k in vis_trainable)
    # The region head is a separate subtree (not under the vision tower).
    assert not any("region_head" in k for k in vis_named)


def test_dual_pool_head_text_lora_strategy():
    from finetune.adapters import apply_dual_pool_head_text_lora

    adapter = _Adapter(_VLMWithText(make_vision_tower(4, dim=8, heads=2), make_text_tower(4)))
    apply_dual_pool_head_text_lora(adapter, r=4, alpha=8, dropout=0.0, text_num_last_layers=2)

    # Both heads trainable.
    assert adapter.region_head is not None
    assert all(p.requires_grad for p in adapter.region_head.parameters())
    assert all(p.requires_grad for p in adapter.vlm.pooling_head().parameters())

    # Vision encoder fully frozen: no LoRA, and the only trainable vision params
    # are the (global) head.
    vis_named = dict(adapter.vlm.model.vision_model.named_parameters())
    assert not any("lora_" in k for k in vis_named)
    vis_trainable = {k for k, p in vis_named.items() if p.requires_grad}
    # Vision is unwrapped here (no PEFT), so head keys are "head.*".
    assert vis_trainable and all("head." in k for k in vis_trainable)

    # Text tower: LoRA on the last 2 layers, only the deltas train.
    txt_named = dict(adapter.vlm.model.text_model.named_parameters())
    assert any("encoder.layers.3.self_attn.q_proj.lora_A" in k for k in txt_named)
    assert not any(("encoder.layers.0." in k and "lora_" in k) for k in txt_named)
    txt_trainable = {k for k, p in txt_named.items() if p.requires_grad}
    assert txt_trainable and all("lora_" in k for k in txt_trainable)
    # The text tower carries trainable params → the region task takes the
    # grad-enabled text path (text_tower_trainable mirror).
    assert any(p.requires_grad for p in adapter.vlm.model.text_model.parameters())


def test_dual_pool_head_text_lora_requires_text_layers():
    from finetune.adapters import apply_dual_pool_head_text_lora

    adapter = _Adapter(_VLMWithText(make_vision_tower(4), make_text_tower(4)))
    with pytest.raises(TypeError):  # text_num_last_layers is a required kwarg
        apply_dual_pool_head_text_lora(adapter, r=4, alpha=8)


# ---------------------------------------------------------------------------
# gradient_checkpointing knob (apply_strategy)
# ---------------------------------------------------------------------------

class _RecordingModel(nn.Module):
    """Stands in for the HF model: records gradient_checkpointing_enable calls."""

    def __init__(self):
        super().__init__()
        self.gc_calls: list = []
        self.lin = nn.Linear(4, 4)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc_calls.append(gradient_checkpointing_kwargs)


class _NoGCModel(nn.Module):
    """A backbone with no gradient_checkpointing_enable (must fail fast)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)


def _adapter_with(model) -> object:
    """Minimal adapter stub: apply_strategy only needs adapter.vlm.model here."""
    vlm = type("_VLM", (), {"model": model})()
    return type("_Adapter", (), {"vlm": vlm})()


def test_gradient_checkpointing_enabled_with_use_reentrant_false():
    """The non-reentrant flavour is load-bearing: the ViT input is a frozen pixel
    tensor, so reentrant checkpointing would drop grads for checkpointed blocks."""
    from finetune.adapters import apply_strategy

    model = _RecordingModel()
    apply_strategy(_adapter_with(model), "frozen", gradient_checkpointing=True)
    assert model.gc_calls == [{"use_reentrant": False}]


def test_gradient_checkpointing_off_by_default():
    from finetune.adapters import apply_strategy

    model = _RecordingModel()
    apply_strategy(_adapter_with(model), "frozen")
    assert model.gc_calls == []


def test_gradient_checkpointing_fails_fast_when_unsupported():
    """Silently training at the un-checkpointed footprint would OOM anyway —
    the caller asked for it because the plain footprint does not fit."""
    from finetune.adapters import apply_strategy

    with pytest.raises(ValueError, match="gradient_checkpointing_enable"):
        apply_strategy(_adapter_with(_NoGCModel()), "frozen", gradient_checkpointing=True)
