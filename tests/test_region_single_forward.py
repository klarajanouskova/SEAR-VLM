"""Equivalence tests for the single-ViT-forward region step.

The region task used to encode the same pixels 2–3× per step: the collator
duplicated captioned images into ``global_pixel_values`` (re-encoded by the
global term) and TIPS ran its own ``patch_tokens`` on the batch. Now one
forward feeds all three terms. These tests pin the refactor to the old
behaviour: the collator's ``global_image_idx`` must point at the right
``pixel_values`` rows, and the shared-token losses must equal the old
re-encode paths bitwise (same pixels, same weights — any drift is a bug in
the sharing, not noise).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.api_schema.objects_parts_structured.types import (  # noqa: E402
    Attributes,
    ImageAnnotation,
    Location,
    ObjectAnnotation,
)
from datasets.collate_region import RegionCollator  # noqa: E402
from finetune.losses.in_batch_siglip import InBatchSigLIPLoss  # noqa: E402
from finetune.losses.tips_local_global import (  # noqa: E402
    TipsLocalGlobalLoss,
    tips_loss_for_batch,
)
from finetune.tasks.region_contrastive import RegionContrastiveTask  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: annotation samples (collator input) + a tiny deterministic adapter
# ---------------------------------------------------------------------------

def _empty_attributes() -> Attributes:
    return Attributes(
        colors=(), materials=(), pose_or_state=None, size_cue=None,
        expression=None, markings=(), clothing=(), condition=None, other=(),
    )


def _make_object(obj_id: int, label: str, bbox) -> ObjectAnnotation:
    return ObjectAnnotation(
        id=obj_id, basic_label=label, salience=0.9,
        brief_description=f"the {label}", visibility="fully_visible",
        location=Location(anchor_point=((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                          bounding_box=bbox),
        bounding_description=None, count=1, group_id=None, occluded_by_id=None,
        rendition=None, hierarchy=None, confusable_with=(),
        context_typicality=None, intrinsic_parts=(), associated_items=(),
        attributes=_empty_attributes(), text_on_object=(),
        recognition_requires_text=False, recognition_requires_context=False,
    )


def _make_sample(name: str, fill: float, *, summary: str | None, image_size: int = 64):
    img = torch.full((3, image_size, image_size), fill)
    ann = ImageAnnotation(
        image_summary=summary, scene_context=None,
        objects=(_make_object(1, f"{name}-obj", (0.0, 0.0, 0.5, 0.5)),),
        interactions=(), global_text=(), uncertain_items=(), raw={},
    )
    return img, None, {"image_name": name, "annotation": ann}


def _collate(samples):
    coll = RegionCollator(image_size=64, patch_size=16, include_global=True)
    return coll(samples)


class _FakeVLM(nn.Module):
    """Only what ``tips_loss_for_batch`` touches: the per-bag pool head."""

    def __init__(self, d: int):
        super().__init__()
        self.head_proj = nn.Linear(d, d)

    def pool_with_attention_head_grad(self, bags, head=None):
        return self.head_proj(bags.mean(dim=1))


class _FakeAdapter(nn.Module):
    """Deterministic differentiable adapter honouring the real contract:
    ``image_features(pv) == global_features_from_tokens(patch_tokens(pv))``."""

    def __init__(self, d: int = 16, grid: int = 4):
        super().__init__()
        self._d, self._g = d, grid
        self.proj = nn.Linear(3, d)
        self.token_bias = nn.Parameter(torch.randn(grid * grid, d) * 0.02)
        self.gproj = nn.Linear(d, d)
        self.vlm = _FakeVLM(d)

    @property
    def text_tower_trainable(self) -> bool:
        return False

    def patch_tokens(self, pixel_values):
        pooled = self.proj(pixel_values.mean(dim=[2, 3]))   # (B, D)
        return pooled[:, None, :] + self.token_bias[None]   # (B, P, D)

    def pool_regions_from_tokens(self, tokens, pad, mask, image_idx):
        per = tokens[image_idx]
        safe = pad.clamp(min=0)
        gathered = torch.gather(per, 1, safe.unsqueeze(-1).expand(-1, -1, per.shape[-1]))
        mf = mask.unsqueeze(-1).to(gathered.dtype)
        return (gathered * mf).sum(1) / mask.sum(1, keepdim=True).clamp(min=1).to(gathered.dtype)

    def global_features_from_tokens(self, tokens):
        return self.gproj(tokens.mean(dim=1))

    def image_features(self, pixel_values):
        return self.global_features_from_tokens(self.patch_tokens(pixel_values))

    def frozen_text_features(self, strings):
        out = []
        for s in strings:
            gen = torch.Generator().manual_seed(abs(hash(s)) % (2 ** 31))
            out.append(torch.randn(self._d, generator=gen))
        return torch.stack(out)


class _DotScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, img, txt):
        return self.logit_scale * (img @ txt.T)


def _make_task(**flags) -> RegionContrastiveTask:
    torch.manual_seed(0)
    task = RegionContrastiveTask(_FakeAdapter(), _DotScaler(), InBatchSigLIPLoss())
    for k, v in flags.items():
        setattr(task, k, v)
    return task


# ---------------------------------------------------------------------------
# Collator: indices instead of duplicated pixels
# ---------------------------------------------------------------------------

def test_collator_emits_global_indices_not_pixels():
    batch = _collate([
        _make_sample("a.jpg", 0.1, summary="a red scene"),
        _make_sample("b.jpg", 0.5, summary=None),        # no caption -> no global row
        _make_sample("c.jpg", 0.9, summary="a blue scene"),
    ])
    assert "global_pixel_values" not in batch
    assert batch["global_image_idx"].tolist() == [0, 2]
    assert batch["global_texts"] == ["a red scene", "a blue scene"]
    # The indices must address the captioned images' pixel rows.
    assert batch["pixel_values"][0, 0, 0, 0] == pytest.approx(0.1)
    assert batch["pixel_values"][2, 0, 0, 0] == pytest.approx(0.9)


def test_collator_empty_batch_has_empty_global_idx():
    # A crop-less annotation: object below the salience floor of every filter
    # is hard to build; simply pass no samples with regions by filtering all.
    coll = RegionCollator(image_size=64, patch_size=16, include_global=True,
                          min_bbox_norm_area=1.1)   # filters every region out
    batch = coll([_make_sample("a.jpg", 0.1, summary="cap")])
    assert batch["global_image_idx"].numel() == 0
    assert "global_pixel_values" not in batch


# ---------------------------------------------------------------------------
# Global term: shared tokens == old re-encode path
# ---------------------------------------------------------------------------

def test_global_loss_from_shared_tokens_matches_reencode():
    task = _make_task(_include_global=True, _global_weight=0.7)
    batch = _collate([
        _make_sample("a.jpg", 0.1, summary="a red scene"),
        _make_sample("b.jpg", 0.5, summary="a green scene"),
        _make_sample("c.jpg", 0.9, summary="a blue scene"),
    ])
    tokens = task.adapter.patch_tokens(batch["pixel_values"])
    shared = task._global_loss(batch, tokens=tokens)
    # Old path: re-encode the captioned rows from pixels (what
    # global_pixel_values used to hold).
    reencode = task._global_loss(batch)
    assert shared is not None and reencode is not None
    assert torch.allclose(shared, reencode, atol=0, rtol=0)


def test_forward_single_call_runs_one_vit_forward(monkeypatch):
    task = _make_task(_include_global=True, _global_weight=0.7)
    batch = _collate([
        _make_sample("a.jpg", 0.1, summary="a red scene"),
        _make_sample("b.jpg", 0.5, summary="a green scene"),
    ])
    calls = {"n": 0}
    real = task.adapter.patch_tokens

    def counting(pv):
        calls["n"] += 1
        return real(pv)

    monkeypatch.setattr(task.adapter, "patch_tokens", counting)
    loss = task(batch)
    loss.backward()
    assert calls["n"] == 1
    # The global term must reach the encoder: differentiable end to end.
    assert task.adapter.proj.weight.grad is not None
    assert torch.isfinite(task.adapter.proj.weight.grad).all()


def test_detach_mode_region_grad_stops_but_global_grad_flows():
    task = _make_task(_include_global=True, _global_weight=0.5,
                      _detach_region_encoder=True)
    batch = _collate([
        _make_sample("a.jpg", 0.1, summary="a red scene"),
        _make_sample("b.jpg", 0.5, summary="a green scene"),
    ])
    # Region-only loss component: with the encoder detached on the region
    # branch, only the global term may reach proj. Zero the global weight to
    # isolate the region branch first.
    task._global_weight = 0.0
    loss = task(batch)
    loss.backward()
    grad = task.adapter.proj.weight.grad
    assert grad is None or torch.allclose(grad, torch.zeros_like(grad))

    task.zero_grad(set_to_none=True)
    task._global_weight = 1.0    # pure global term
    loss = task(batch)
    loss.backward()
    grad = task.adapter.proj.weight.grad
    assert grad is not None and not torch.allclose(grad, torch.zeros_like(grad))


# ---------------------------------------------------------------------------
# TIPS: shared tokens == its own forward
# ---------------------------------------------------------------------------

def test_tips_loss_with_shared_tokens_matches_own_forward():
    torch.manual_seed(0)
    adapter = _FakeAdapter()
    scaler = _DotScaler()
    loss_fn = TipsLocalGlobalLoss()
    pv = torch.rand(3, 3, 64, 64)
    own = tips_loss_for_batch(adapter, scaler, loss_fn, pv, chunk_size=7)
    shared = tips_loss_for_batch(
        adapter, scaler, loss_fn, pv, chunk_size=7,
        tokens=adapter.patch_tokens(pv),
    )
    assert torch.allclose(own, shared, atol=0, rtol=0)


def test_tips_loss_rejects_mismatched_tokens():
    adapter = _FakeAdapter()
    pv = torch.rand(3, 3, 64, 64)
    with pytest.raises(ValueError, match="batch dim"):
        tips_loss_for_batch(
            adapter, _DotScaler(), TipsLocalGlobalLoss(), pv, chunk_size=7,
            tokens=adapter.patch_tokens(pv[:2]),
        )
