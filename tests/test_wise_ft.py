"""WiSE-FT weight interpolation (finetune/wise_ft.py)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from finetune.wise_ft import apply_wise_ft, interpolate_state, snapshot_state


class _LoraLinear(nn.Module):
    """Frozen base weight plus a LoRA delta ``B @ A`` (B starts at zero)."""

    def __init__(self, d: int = 6, r: int = 2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d, d))
        self.lora_A = nn.Parameter(torch.randn(r, d))
        self.lora_B = nn.Parameter(torch.zeros(d, r))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))

    def merged(self) -> torch.Tensor:
        return self.weight + self.lora_B @ self.lora_A


def _finetune(module: _LoraLinear) -> None:
    with torch.no_grad():
        module.lora_A.add_(torch.randn_like(module.lora_A))
        module.lora_B.copy_(torch.randn_like(module.lora_B))
        module.steps.fill_(7)


@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 1.0])
def test_lora_merged_weight_is_linear_in_alpha(alpha):
    torch.manual_seed(0)
    m = _LoraLinear()
    base = snapshot_state(m)
    _finetune(m)
    w_base = m.weight.detach().clone()
    delta = (m.lora_B @ m.lora_A).detach().clone()

    apply_wise_ft(m, base, alpha)

    # Interpolating both LoRA factors would scale the delta by alpha**2.
    torch.testing.assert_close(m.merged().detach(), w_base + alpha * delta)
    assert int(m.steps) == 7  # non-float buffers come from the finetuned state


def test_plain_weights_are_lerped_and_dtype_kept():
    base = {"w": torch.zeros(3), "h": torch.ones(2, dtype=torch.float32)}
    ft = {"w": torch.full((3,), 4.0), "h": torch.full((2,), 3.0)}
    out = interpolate_state(base, ft, 0.25, {"w": torch.bfloat16, "h": torch.float32})
    torch.testing.assert_close(out["w"].float(), torch.ones(3))
    assert out["w"].dtype == torch.bfloat16
    torch.testing.assert_close(out["h"], torch.full((2,), 1.5))


def test_key_mismatch_raises():
    with pytest.raises(KeyError):
        interpolate_state({"a": torch.zeros(1)}, {"b": torch.zeros(1)}, 0.5, {"b": torch.float32})
