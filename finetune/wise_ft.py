"""WiSE-FT weight-space interpolation as a reusable state-dict transform.

Wortsman et al. 2022: linearly interpolating between the zero-shot (base) and
finetuned weights, ``theta_alpha = theta_base + alpha * (theta_ft - theta_base)``,
recovers most of the zero-shot robustness at a small alignment cost — a post-hoc
dial, no training.

This lives in ``finetune/`` (not a script) ON PURPOSE: the interpolation is a
pure operation over two state dicts, INDEPENDENT of how the model was loaded, so
every eval path that can build the finetuned task can also produce a WiSE-FT
point from it. Both eval loaders reach these through
:func:`finetune.build.load_checkpoint_weights` rather than each re-deriving the
(subtle) LoRA rule.

LoRA subtlety: a LoRA layer's merged delta is ``B @ A`` with ``B``
zero-initialised, so a plain lerp of BOTH factors would scale the delta by
``alpha**2``. Keeping ``lora_A`` at its finetuned value while lerping everything
else (including ``lora_B``, whose base is 0) reproduces the true merged-weight
interpolation ``W + alpha * (B_ft @ A_ft)`` exactly.
"""
from __future__ import annotations

import torch


def snapshot_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """CPU/float32 copy of ``module.state_dict()`` (non-float kept as-is).

    Take this BEFORE loading the finetune checkpoint to capture ``theta_base``
    (the pretrained weights the task was built from), and AFTER to capture
    ``theta_ft``.
    """
    out = {}
    for k, v in module.state_dict().items():
        v = v.detach().cpu()
        out[k] = v.float().clone() if torch.is_floating_point(v) else v.clone()
    return out


def interpolate_state(
    base: dict[str, torch.Tensor],
    ft: dict[str, torch.Tensor],
    alpha: float,
    dtypes: dict[str, torch.dtype],
) -> dict[str, torch.Tensor]:
    """``theta_alpha`` under the WiSE-FT-for-LoRA rule (see module docstring).

    ``lora_A`` keys keep the finetuned value; every other float key is lerped
    ``base + alpha * (ft - base)``; non-float keys (counters, index buffers)
    are taken from ``ft``. Tensors are cast back to the live ``dtypes``.
    """
    if base.keys() != ft.keys():
        only_b = sorted(base.keys() - ft.keys())[:5]
        only_f = sorted(ft.keys() - base.keys())[:5]
        raise KeyError(
            f"base/ft state key mismatch (base-only {only_b}, ft-only {only_f})."
        )
    out = {}
    for k, v_ft in ft.items():
        if not torch.is_floating_point(v_ft) or "lora_A" in k:
            out[k] = v_ft.clone()
        else:
            out[k] = torch.lerp(base[k], v_ft, float(alpha))
        out[k] = out[k].to(dtypes[k])
    return out


def apply_wise_ft(module: torch.nn.Module, base_state: dict[str, torch.Tensor],
                  alpha: float) -> None:
    """Interpolate ``module``'s CURRENT (finetuned) weights toward ``base_state``
    by ``alpha`` IN PLACE, and load the result back.

    ``base_state`` is a :func:`snapshot_state` taken BEFORE the checkpoint was
    loaded (the pretrained weights). ``alpha=1`` is a no-op (pure finetuned);
    ``alpha=0`` restores the base weights exactly. Loads with ``strict=True`` —
    the module and its own pre-load snapshot always share keys, so a mismatch is
    a real bug, not an expected partial load.
    """
    dtypes = {k: v.dtype for k, v in module.state_dict().items()}
    ft = snapshot_state(module)
    module.load_state_dict(interpolate_state(base_state, ft, alpha, dtypes), strict=True)
