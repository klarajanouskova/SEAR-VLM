"""Tests for finetune.adapters.merged_plain_state_dict — the LoRA-folding
state-dict used by the ``pool_head.pt`` sidecar.

Regression for: in ``map_head="lora_mlp"`` mode the pooling head's state dict
carried ``*.base_layer.*`` + ``lora_A/B`` keys, so downstream
``head.load_state_dict(torch.load("pool_head.pt"))`` consumers either crashed
(strict load) or silently loaded pre-finetune weights (tolerant load).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.adapters import merged_plain_state_dict


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def _lora_wrapped_head() -> _Head:
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    head = _Head()
    head = inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=4, target_modules=["fc1"]), head
    )
    # Give the LoRA delta a non-zero value (fresh lora_B is zero-initialised,
    # which would make merge-vs-no-merge indistinguishable).
    with torch.no_grad():
        for name, p in head.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return head


def test_plain_module_passes_through_unchanged():
    head = _Head()
    sd = merged_plain_state_dict(head)
    assert sd.keys() == head.state_dict().keys()
    for k in sd:
        torch.testing.assert_close(sd[k], head.state_dict()[k])


def test_lora_keys_flattened_to_vanilla_layout():
    sd = merged_plain_state_dict(_lora_wrapped_head())
    assert sd.keys() == _Head().state_dict().keys()
    assert not any("lora" in k or "base_layer" in k for k in sd)


def test_merged_weights_reproduce_finetuned_forward():
    wrapped = _lora_wrapped_head()
    fresh = _Head()
    fresh.load_state_dict(merged_plain_state_dict(wrapped))  # strict load
    x = torch.randn(3, 8)
    with torch.no_grad():
        torch.testing.assert_close(fresh(x), wrapped(x))


def test_merge_does_not_mutate_the_live_module():
    wrapped = _lora_wrapped_head()
    before = {k: v.clone() for k, v in wrapped.state_dict().items()}
    merged_plain_state_dict(wrapped)
    after = wrapped.state_dict()
    assert before.keys() == after.keys()
    for k in before:
        torch.testing.assert_close(before[k], after[k])
