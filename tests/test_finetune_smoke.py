"""GPU smoke test for the SigLIP linear-probe pipeline.

Verifies that the frozen-backbone + linear head + cross-entropy path runs
end-to-end on GPU: forward, loss, backward, optimizer step. Asserts that
backbone parameters do not move and head parameters do.

Skips when CUDA is unavailable. Uses synthetic pixel_values, so no ImageNet
data on disk is required — the goal is to catch wiring breakage in the
adapter / head / loss / optimizer chain, not to validate accuracy.

The fixture builds the model directly (not via ``util.path_config.setup``), so
it calls ``configure_sdpa_backends()`` itself — without that, the broken
memory-efficient SDPA backend on Blackwell GPUs (sm_12x)
would silently return WRONG attention and this test would validate corruption.
See ``util/torch_compat.py``.

Run (Blackwell is safe — the fixture applies the SDPA guard):
    python -m pytest tests/test_finetune_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent))

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU required for finetune smoke test"
)


def _make_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "models": {
                "default_backbone": "siglip2_base",
                "device": "cuda",
                "cache_dir": None,
            },
            "optim": {
                "name": "adamw",
                "lr": 1e-3,
                "weight_decay": 0.05,
                "betas": [0.9, 0.999],
            },
        }
    )


@pytest.fixture(scope="module")
def adapter_head():
    """Frozen SigLIP2 backbone + LinearHead, both on CUDA."""
    from finetune.adapters import apply_strategy
    from finetune.heads import build_head
    from models import load_model
    from models.finetune_adapter import build_finetune_adapter
    from util.torch_compat import configure_sdpa_backends

    # Bypasses util.path_config.setup(), so apply the Blackwell SDPA guard here
    # (no-op off sm_12x) before building the model. See module docstring.
    configure_sdpa_backends()

    cfg = _make_cfg()
    vlm = load_model(cfg.models.default_backbone, cfg=cfg)
    adapter = build_finetune_adapter(vlm).to("cuda")
    head = build_head(
        "linear", embed_dim=adapter.embed_dim, num_classes=1000, bias=True
    ).to("cuda")
    apply_strategy(adapter, "frozen")
    return adapter, head


def test_image_features_shape(adapter_head):
    adapter, _ = adapter_head
    px = torch.randn(2, 3, 224, 224, device="cuda")
    feats = adapter(px)
    assert feats.shape == (2, adapter.embed_dim)


def test_only_head_in_optimizer(adapter_head):
    """trainable_params yields only the linear head's parameters when frozen."""
    from finetune.optim import trainable_params

    adapter, head = adapter_head
    head_param_ids = {id(p) for p in head.parameters()}
    trainable_ids = {id(p) for p in trainable_params(adapter, head)}
    assert trainable_ids == head_param_ids, (
        f"trainable_params should yield only head params; "
        f"got {len(trainable_ids)} ids, expected {len(head_param_ids)}."
    )


def test_linear_probe_one_step_changes_head_only(adapter_head):
    """One forward+backward+step on a synthetic batch: head moves, backbone doesn't."""
    from finetune.losses import build_loss
    from finetune.optim import build_optimizer, named_trainable_params

    adapter, head = adapter_head
    cfg = _make_cfg()
    loss_fn = build_loss("ce", label_smoothing=0.0)
    optim = build_optimizer(list(named_trainable_params(adapter, head)), cfg)

    head_w_before = head.fc.weight.detach().clone()
    backbone_snapshots = {
        n: p.detach().clone() for n, p in adapter.vlm.model.named_parameters()
    }

    px = torch.randn(2, 3, 224, 224, device="cuda")
    labels = torch.tensor([0, 1], device="cuda")

    feats = adapter(px)
    logits = head(feats)
    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"

    loss.backward()
    optim.step()
    optim.zero_grad(set_to_none=True)

    assert not torch.equal(
        head.fc.weight.detach(), head_w_before
    ), "Head weights must update after optimizer step."

    after = dict(adapter.vlm.model.named_parameters())
    for name, before in backbone_snapshots.items():
        assert torch.equal(
            after[name].detach(), before
        ), f"Backbone param {name} moved — backbone should be frozen."
