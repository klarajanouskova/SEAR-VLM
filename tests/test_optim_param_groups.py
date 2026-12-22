"""Param-group learning rates + run-name tokens."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.optim import build_optimizer, named_trainable_params


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Linear(2, 2)   # params named 'lora_A.*' -> lora group
        self.head = nn.Linear(2, 2)     # 'head.*' -> head group
        self.logit_scale = nn.Parameter(torch.zeros(1))  # -> head group


def _lr_of(opt):
    return {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}


def _wd_of(opt):
    return {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}


def test_param_groups_split_by_lora_name():
    m = _Tiny()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "head_lr": 1e-3, "lora_lr": 1e-4}})
    opt = build_optimizer(named_trainable_params(m), cfg)
    # lora params -> lora_lr, the rest -> head_lr (regardless of decay/no-decay
    # sub-grouping, which may put each bucket's params in two groups).
    lr_of = _lr_of(opt)
    for n, p in m.named_parameters():
        assert lr_of[id(p)] == (1e-4 if "lora_" in n else 1e-3), n


def test_no_decay_group_excludes_1d_params():
    m = _Tiny()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "lr": 2e-4, "weight_decay": 0.1}})
    opt = build_optimizer(named_trainable_params(m), cfg)
    wd_of = _wd_of(opt)
    for n, p in m.named_parameters():
        # 1-D (biases) + 0-D (logit_scale) -> wd 0; weight matrices -> wd.
        assert wd_of[id(p)] == (0.0 if p.ndim <= 1 else 0.1), n


def test_no_decay_disabled_keeps_single_group():
    m = _Tiny()
    cfg = OmegaConf.create(
        {"optim": {"name": "adamw", "lr": 2e-4, "weight_decay": 0.1, "no_decay_norm_bias": False}}
    )
    opt = build_optimizer(named_trainable_params(m), cfg)
    assert len(opt.param_groups) == 1
    assert all(g["weight_decay"] == 0.1 for g in opt.param_groups)  # legacy: decay everything


def test_exactly_one_lr_raises():
    m = _Tiny()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "head_lr": 1e-3}})
    with pytest.raises(ValueError, match="head_lr"):
        build_optimizer(named_trainable_params(m), cfg)


def test_single_lr_path_preserved():
    m = _Tiny()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "lr": 2e-4}})
    opt = build_optimizer(named_trainable_params(m), cfg)
    assert all(g["lr"] == 2e-4 for g in opt.param_groups)   # every group at the single LR


class _TinyWithText(nn.Module):
    """Mirrors the adapter param-name shape: vision LoRA vs text-tower LoRA."""

    def __init__(self):
        super().__init__()
        vision = nn.Module()
        vision.lora_A = nn.Linear(2, 2)
        self.vision_model = vision
        text = nn.Module()
        text.lora_A = nn.Linear(2, 2)
        self.text_model = text
        self.head = nn.Linear(2, 2)


def test_text_lora_lr_gets_own_bucket():
    m = _TinyWithText()
    cfg = OmegaConf.create({"optim": {
        "name": "adamw", "head_lr": 1e-3, "lora_lr": 1e-4, "text_lora_lr": 5e-5,
    }})
    opt = build_optimizer(named_trainable_params(m), cfg)
    lr_of = _lr_of(opt)
    for n, p in m.named_parameters():
        if "text_model" in n and "lora_" in n:
            expected = 5e-5
        elif "lora_" in n:
            expected = 1e-4
        else:
            expected = 1e-3
        assert lr_of[id(p)] == expected, n


def test_text_lora_lr_null_shares_lora_lr():
    m = _TinyWithText()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "head_lr": 1e-3, "lora_lr": 1e-4}})
    opt = build_optimizer(named_trainable_params(m), cfg)
    lr_of = _lr_of(opt)
    for n, p in m.named_parameters():
        assert lr_of[id(p)] == (1e-4 if "lora_" in n else 1e-3), n


def test_text_lora_lr_without_pair_raises():
    m = _TinyWithText()
    cfg = OmegaConf.create({"optim": {"name": "adamw", "lr": 2e-4, "text_lora_lr": 5e-5}})
    with pytest.raises(ValueError, match="text_lora_lr"):
        build_optimizer(named_trainable_params(m), cfg)


def test_text_lora_lr_without_text_params_raises():
    m = _Tiny()  # no text_model params
    cfg = OmegaConf.create({"optim": {
        "name": "adamw", "head_lr": 1e-3, "lora_lr": 1e-4, "text_lora_lr": 5e-5,
    }})
    with pytest.raises(ValueError, match="text_model"):
        build_optimizer(named_trainable_params(m), cfg)


def test_run_name_text_lora_token():
    from finetune.trainer import build_run_name
    cfg = OmegaConf.create({
        "run_name": "crop_union", "logging": {"run_name": "crop_union", "name_with_hparams": True},
        "optim": {"head_lr": 1e-4, "lora_lr": 1e-4, "text_lora_lr": 5e-5},
        "data": {"batch_size": 384},
        "adapter": {"kwargs": {"r": 16, "num_last_layers": 3, "text_num_last_layers": 3}},
    })
    name = build_run_name(cfg)
    assert "L3" in name and "tL3" in name


def test_run_name_uses_head_lora_lr_tokens():
    from finetune.trainer import build_run_name
    cfg = OmegaConf.create({
        "run_name": "crop_sweep",
        "logging": {"run_name": "crop_sweep", "name_with_hparams": True},
        "optim": {"head_lr": 3e-4, "lora_lr": 1e-4},
        "data": {"batch_size": 384},
        "adapter": {"kwargs": {"r": 16, "alpha": 32, "num_last_layers": 3, "map_head": "full"}},
        "seed": 0,
    })
    name = build_run_name(cfg)
    assert "hlr" in name and "llr" in name
    assert "mhfull" in name and "L3" in name


@pytest.mark.parametrize("level,token", [
    (False, "lvlOFF"), (True, "lvlON"), ("finer", "lvlFINER"), ("finest", "lvlFINEST"),
])
def test_run_name_label_level_token(level, token):
    from finetune.trainer import build_run_name
    cfg = OmegaConf.create({
        "run_name": "crop", "logging": {"run_name": "crop", "name_with_hparams": True},
        "optim": {"head_lr": 1e-4, "lora_lr": 1e-4}, "data": {"batch_size": 384},
        "train_datasets": {"datacomp": {"view": {"sample_label_level": level}}},
    })
    name = build_run_name(cfg)
    assert token in name
    # the four tokens are mutually exclusive
    others = {"lvlOFF", "lvlON", "lvlFINER", "lvlFINEST"} - {token}
    assert not any(o in name for o in others)


@pytest.mark.parametrize("level,tag", [
    (False, "labellevel-basic"), (True, "labellevel-sample"),
    ("finer", "labellevel-finer"), ("finest", "labellevel-finest"),
])
def test_label_level_tag(level, tag):
    from finetune.trainer import label_level_tag
    cfg = OmegaConf.create(
        {"train_datasets": {"datacomp": {"view": {"sample_label_level": level}}}}
    )
    assert label_level_tag(cfg) == tag


def test_label_level_tag_none_when_no_crop_view():
    from finetune.trainer import label_level_tag
    cfg = OmegaConf.create({"train_datasets": {"in1k": {"view": {}}}})
    assert label_level_tag(cfg) is None


def test_run_name_single_lr_unchanged():
    from finetune.trainer import build_run_name
    cfg = OmegaConf.create({
        "run_name": "base", "logging": {"run_name": "base", "name_with_hparams": True},
        "optim": {"lr": 3e-4}, "data": {"batch_size": 32},
    })
    name = build_run_name(cfg)
    assert "lr0.0003" in name and "hlr" not in name
