"""Optimizer + LR scheduler factories.

Two factories, each driven by a small Hydra config block. Kept narrow on
purpose — when you need exotic optimizers (LAMB, Lion, SOAP, ...) add
another branch. Parameter grouping is built in: optional ``head_lr`` /
``lora_lr`` split LoRA vs non-LoRA params (plus an optional ``text_lora_lr``
bucket for text-tower LoRA), and ``no_decay_norm_bias`` (default on) peels
1-D/scalar params into a ``weight_decay=0`` group.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LRScheduler


def trainable_params(*modules: torch.nn.Module) -> Iterable[torch.nn.Parameter]:
    """Yield every parameter across ``modules`` whose ``requires_grad`` is True.

    Duplicate parameters are de-duplicated by object id, so callers can pass
    composite modules freely.
    """
    seen: set[int] = set()
    for m in modules:
        for p in m.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                yield p


def named_trainable_params(*modules: torch.nn.Module):
    """Yield ``(name, param)`` for every ``requires_grad`` param (de-duped by id)."""
    seen: set[int] = set()
    for m in modules:
        for name, p in m.named_parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                yield name, p


def count_parameters(*modules: torch.nn.Module) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts across modules.

    Deduplicates shared parameters by id so a parameter owned by two modules is
    counted once.
    """
    seen: dict[int, torch.nn.Parameter] = {}
    for m in modules:
        for p in m.parameters():
            seen[id(p)] = p
    total = sum(p.numel() for p in seen.values())
    trainable = sum(p.numel() for p in seen.values() if p.requires_grad)
    return trainable, total


def _make_optimizer(name: str, params, *, lr: float, wd: float, optim) -> Optimizer:
    if name == "adamw":
        betas = tuple(optim.get("betas", (0.9, 0.999)))
        return AdamW(params, lr=lr, weight_decay=wd, betas=betas)
    if name == "sgd":
        momentum = float(optim.get("momentum", 0.9))
        # Nesterov by default (it is a free improvement over plain momentum), but
        # torch rejects nesterov with momentum=0 — so a momentum-free config
        # silently means plain SGD rather than a crash.
        nesterov = bool(optim.get("nesterov", True)) and momentum > 0
        return SGD(params, lr=lr, weight_decay=wd, momentum=momentum, nesterov=nesterov)
    raise ValueError(f"Unknown optimizer '{name}'. Choose: adamw, sgd.")


def _decay_groups(named, *, lr: float, wd: float, no_decay_1d: bool) -> list[dict]:
    """Param-group dict(s) for one LR bucket.

    When ``no_decay_1d`` (the default), 1-D params — biases, LayerNorm/norm
    weights — and 0-D scalars (the learnable ``logit_scale`` / ``logit_bias``)
    are peeled into a ``weight_decay=0`` group, the standard transformer-finetune
    practice; everything else (weight matrices, embeddings) keeps ``wd``. Empty
    groups are dropped so a bucket never contributes a zero-param group.
    """
    if not no_decay_1d:
        params = [p for _, p in named]
        return [{"params": params, "lr": lr, "weight_decay": wd}] if params else []
    decay = [p for _, p in named if p.ndim > 1]
    no_decay = [p for _, p in named if p.ndim <= 1]
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": wd})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def build_optimizer(named_params, cfg) -> Optimizer:
    """Build an optimizer from ``cfg.optim`` over ``(name, param)`` pairs.

    Required: ``cfg.optim.name``. Learning rate is either a single
    ``cfg.optim.lr`` (all params) OR a ``head_lr``/``lora_lr`` pair (params named
    ``*lora_*`` get ``lora_lr``, the rest get ``head_lr``). Setting exactly one of
    head_lr/lora_lr is a fail-fast error. With the pair set, an optional
    ``text_lora_lr`` peels text-tower LoRA params (``*text_model*lora_*``) into
    their own LR bucket — for ``apply_lora(text_num_last_layers=...)`` runs that
    want a gentler text LR; null keeps text LoRA in the ``lora_lr`` bucket.
    ``weight_decay``/``betas``/``momentum`` are shared. Unless
    ``optim.no_decay_norm_bias=false``, 1-D params (biases, norms) and scalars
    (logit_scale/bias) are split into a ``weight_decay=0`` group within each LR
    bucket.
    """
    named = [(n, p) for n, p in named_params if p.requires_grad]
    optim = cfg.optim
    name = optim.name.lower()
    wd = float(optim.get("weight_decay", 0.0))
    no_decay_1d = bool(optim.get("no_decay_norm_bias", True))

    head_lr = optim.get("head_lr")
    lora_lr = optim.get("lora_lr")
    text_lora_lr = optim.get("text_lora_lr")
    if (head_lr is None) != (lora_lr is None):
        raise ValueError(
            "optim.head_lr and optim.lora_lr must be set together (both or neither); "
            f"got head_lr={head_lr!r}, lora_lr={lora_lr!r}."
        )
    if text_lora_lr is not None and head_lr is None:
        raise ValueError(
            "optim.text_lora_lr requires the head_lr/lora_lr pair to be set; "
            f"got text_lora_lr={text_lora_lr!r} with head_lr/lora_lr unset."
        )
    if head_lr is not None:
        lora_named = [(n, p) for n, p in named if "lora_" in n]
        head_named = [(n, p) for n, p in named if "lora_" not in n]
        groups = []
        if text_lora_lr is not None:
            text_lora_named = [(n, p) for n, p in lora_named if "text_model" in n]
            if not text_lora_named:
                raise ValueError(
                    "optim.text_lora_lr is set but no trainable '*text_model*lora_*' "
                    "params exist — set adapter.kwargs.text_num_last_layers (or drop "
                    "text_lora_lr)."
                )
            lora_named = [(n, p) for n, p in lora_named if "text_model" not in n]
            groups += _decay_groups(
                text_lora_named, lr=float(text_lora_lr), wd=wd, no_decay_1d=no_decay_1d
            )
        groups += (
            _decay_groups(lora_named, lr=float(lora_lr), wd=wd, no_decay_1d=no_decay_1d)
            + _decay_groups(head_named, lr=float(head_lr), wd=wd, no_decay_1d=no_decay_1d)
        )
        return _make_optimizer(name, groups, lr=float(head_lr), wd=wd, optim=optim)

    groups = _decay_groups(named, lr=float(optim.lr), wd=wd, no_decay_1d=no_decay_1d)
    return _make_optimizer(name, groups, lr=float(optim.lr), wd=wd, optim=optim)


def build_scheduler(optim: Optimizer, cfg, *, num_training_steps: int) -> LRScheduler:
    """Build a scheduler from ``cfg.scheduler``.

    Required: ``cfg.scheduler.name``.
    Optional: ``cfg.scheduler.warmup_steps`` (default 0).

    Step the returned scheduler **per optimizer step**, not per epoch.
    """
    name = cfg.scheduler.name.lower()
    warmup = int(cfg.scheduler.get("warmup_steps", 0))

    if name == "constant":
        return LambdaLR(optim, lr_lambda=lambda step: 1.0)

    if name == "cosine":
        if warmup == 0:
            return CosineAnnealingLR(optim, T_max=max(1, num_training_steps))
        return _WarmupCosine(optim, warmup_steps=warmup, total_steps=num_training_steps)

    raise ValueError(f"Unknown scheduler '{name}'. Choose: constant, cosine.")


class _WarmupCosine(LRScheduler):
    """Linear warmup → cosine decay, in one scheduler.

    Reads each param-group's ``initial_lr`` (set by ``LRScheduler.__init__``)
    as the peak LR. After warmup, decays cosine to 0 over the remaining steps.
    """

    def __init__(self, optimizer: Optimizer, *, warmup_steps: int, total_steps: int):
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)
        super().__init__(optimizer)

    def get_lr(self):
        import math

        step = self.last_epoch
        if step < self.warmup_steps:
            scale = (step + 1) / self.warmup_steps
        else:
            progress = (step - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return [base_lr * scale for base_lr in self.base_lrs]
