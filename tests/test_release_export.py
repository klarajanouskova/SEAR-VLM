"""Tests for :mod:`finetune.release`, the export of a full checkpoint to a
release folder holding only the learned tensors.

A toy task stands in for a recipe build: a frozen trunk, a trainable head and a
buffer. The "checkpoint" stores the trunk in bf16 and the head in fp32, as bf16
training does.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from torch import nn

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from finetune.release import (  # noqa: E402
    RELEASE_CONFIG_FILE,
    RELEASE_FORMAT,
    RELEASE_MARKER_FILE,
    RELEASE_WEIGHTS_FILE,
    export_release,
    release_config_yaml,
    select_release_state,
)
from finetune.trainer import (  # noqa: E402
    FULL_WEIGHTS_FILE,
    checkpoint_format,
    fingerprint_mismatches,
    partition_state_keys,
    tensor_fingerprints,
)


class ToyTask(nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.trunk = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g))
        self.trunk.requires_grad_(False)
        self.register_buffer("running", torch.zeros(4))


def _trained_state(task: ToyTask) -> dict[str, torch.Tensor]:
    """A full checkpoint of ``task`` after "training": head changed, trunk in bf16."""
    state = {k: v.clone() for k, v in task.state_dict().items()}
    state["head.weight"] += 1.0
    state["running"] += 0.5
    for k in ("trunk.weight", "trunk.bias"):
        state[k] = state[k].to(torch.bfloat16)
    return state


def _write_ckpt(tmp_path: Path, state: dict, step: int | None = 7) -> Path:
    ckpt = tmp_path / "run_a" / "best"
    ckpt.mkdir(parents=True)
    save_file(state, str(ckpt / FULL_WEIGHTS_FILE))
    if step is not None:
        torch.save({"step": step, "epoch": 1, "version": 3}, ckpt / "custom_checkpoint_0.pkl")
    return ckpt


# ---------------------------------------------------------------------------
# partition_state_keys (shared with lean last/ checkpoints)
# ---------------------------------------------------------------------------

def test_partition_keeps_trainable_and_buffers():
    kept, frozen, unsupported = partition_state_keys(ToyTask())
    assert kept == ["running", "head.weight", "head.bias"]
    assert frozen == ["trunk.weight", "trunk.bias"]
    assert unsupported is None


def test_partition_extra_keep():
    task = ToyTask()
    kept, frozen, _ = partition_state_keys(task, extra_keep=[task.trunk.bias])
    assert "trunk.bias" in kept and frozen == ["trunk.weight"]


# ---------------------------------------------------------------------------
# select_release_state
# ---------------------------------------------------------------------------

def test_select_keeps_only_learned_tensors():
    task = ToyTask()
    ckpt = _trained_state(task)
    split = select_release_state(task, ckpt)
    assert list(split.kept) == ["running", "head.weight", "head.bias"]
    for k, v in split.kept.items():
        assert torch.equal(v, ckpt[k])
    assert split.frozen_keys == ["trunk.weight", "trunk.bias"]
    assert split.frozen_dtype == "bfloat16"
    assert split.frozen_max_abs_diff == 0.0
    # The fingerprints describe the trunk exactly as stored in the checkpoint.
    stored = tensor_fingerprints({k: ckpt[k] for k in split.frozen_keys})
    assert fingerprint_mismatches(split.frozen_fingerprints, stored) == []


def test_select_refuses_changed_trunk():
    task = ToyTask()
    ckpt = _trained_state(task)
    ckpt["trunk.weight"] = ckpt["trunk.weight"] + 1  # trained, or another base model
    with pytest.raises(ValueError, match="frozen tensor"):
        select_release_state(task, ckpt)


def test_select_tolerance_records_fresh_build():
    task = ToyTask()
    ckpt = _trained_state(task)
    ckpt["trunk.bias"] = ckpt["trunk.bias"] + 0.25
    split = select_release_state(task, ckpt, frozen_atol=0.5)
    assert split.frozen_max_abs_diff == pytest.approx(0.25, abs=1e-2)
    fresh = {k: task.state_dict()[k].to(torch.bfloat16) for k in split.frozen_keys}
    assert fingerprint_mismatches(split.frozen_fingerprints, tensor_fingerprints(fresh)) == []


def test_select_refuses_key_and_shape_mismatch():
    task = ToyTask()
    ckpt = _trained_state(task)
    extra = dict(ckpt, **{"other.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="unexpected"):
        select_release_state(task, extra)
    missing = {k: v for k, v in ckpt.items() if k != "head.bias"}
    with pytest.raises(ValueError, match="missing"):
        select_release_state(task, missing)
    reshaped = dict(ckpt, **{"head.bias": torch.zeros(5)})
    with pytest.raises(ValueError, match="shape"):
        select_release_state(task, reshaped)


# ---------------------------------------------------------------------------
# export_release
# ---------------------------------------------------------------------------

def _export(tmp_path: Path, task: ToyTask, ckpt_dir: Path, **kw):
    kw.setdefault("recipe", "toy_recipe")
    kw.setdefault("config_yaml", "models:\n  default_backbone: toy\n")
    return export_release(task, ckpt_dir, tmp_path / "release", **kw)


def test_export_round_trip(tmp_path: Path):
    task = ToyTask()
    ckpt = _trained_state(task)
    ckpt_dir = _write_ckpt(tmp_path, ckpt, step=7)
    meta = _export(tmp_path, task, ckpt_dir, expected_step=7, metadata={"backbone": {"alias": "toy"}})
    out = tmp_path / "release"

    assert sorted(p.name for p in out.iterdir()) == sorted(
        [RELEASE_MARKER_FILE, RELEASE_WEIGHTS_FILE, RELEASE_CONFIG_FILE]
    )
    on_disk = json.loads((out / RELEASE_MARKER_FILE).read_text())
    assert on_disk == json.loads(json.dumps(meta))
    assert on_disk["format"] == RELEASE_FORMAT and on_disk["step"] == 7
    assert on_disk["source_checkpoint"] == "run_a/best"
    assert on_disk["backbone"] == {"alias": "toy"}
    assert on_disk["kept"]["keys"] == ["running", "head.weight", "head.bias"]
    # A release folder is not a full checkpoint for the existing loaders.
    assert not (out / FULL_WEIGHTS_FILE).exists()

    # Loading as a loader would: fresh build, trunk cast to the stored dtype and
    # verified, kept tensors loaded. The result equals the full checkpoint.
    weights = load_file(str(out / RELEASE_WEIGHTS_FILE))
    fresh = ToyTask()
    frozen_dtype = getattr(torch, on_disk["frozen"]["dtype"])
    rebuilt = {k: fresh.state_dict()[k].to(frozen_dtype) for k in on_disk["frozen"]["fingerprints"]}
    assert fingerprint_mismatches(on_disk["frozen"]["fingerprints"], tensor_fingerprints(rebuilt)) == []
    with torch.no_grad():
        for k, v in rebuilt.items():
            fresh.state_dict()[k].copy_(v)
    result = fresh.load_state_dict(weights, strict=False)
    assert result.missing_keys == ["trunk.weight", "trunk.bias"] and not result.unexpected_keys

    full = ToyTask()
    full.load_state_dict(ckpt)
    for k, v in full.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v), k


def test_export_checks_step(tmp_path: Path):
    task = ToyTask()
    ckpt_dir = _write_ckpt(tmp_path, _trained_state(task), step=7)
    with pytest.raises(ValueError, match="step 7, expected 8"):
        _export(tmp_path, task, ckpt_dir, expected_step=8)
    assert not (tmp_path / "release").exists()


def test_export_unknown_step(tmp_path: Path):
    task = ToyTask()
    ckpt_dir = _write_ckpt(tmp_path, _trained_state(task), step=None)
    with pytest.raises(ValueError, match="could not be read"):
        _export(tmp_path, task, ckpt_dir, expected_step=7)
    assert _export(tmp_path, task, ckpt_dir)["step"] is None


def test_export_refuses_lean_checkpoint(tmp_path: Path):
    task = ToyTask()
    ckpt_dir = tmp_path / "run_a" / "last"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "lean_checkpoint.json").write_text("{}")
    assert checkpoint_format(ckpt_dir) == "lean"
    with pytest.raises(ValueError, match="lean"):
        _export(tmp_path, task, ckpt_dir)


def test_export_out_dir_protection(tmp_path: Path):
    task = ToyTask()
    ckpt_dir = _write_ckpt(tmp_path, _trained_state(task))
    _export(tmp_path, task, ckpt_dir)
    with pytest.raises(FileExistsError, match="overwrite"):
        _export(tmp_path, task, ckpt_dir)
    _export(tmp_path, task, ckpt_dir, overwrite=True)

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="does not look like a release"):
        export_release(task, ckpt_dir, unrelated, recipe="r", config_yaml="", overwrite=True)
    assert (unrelated / "notes.txt").read_text() == "keep me"

    with pytest.raises(ValueError, match="checkpoint directory"):
        export_release(task, ckpt_dir, ckpt_dir, recipe="r", config_yaml="")


def test_export_refuses_changed_trunk_without_writing(tmp_path: Path):
    task = ToyTask()
    ckpt = _trained_state(task)
    ckpt["trunk.weight"] = ckpt["trunk.weight"] * 2
    ckpt_dir = _write_ckpt(tmp_path, ckpt)
    with pytest.raises(ValueError, match="Nothing was written"):
        _export(tmp_path, task, ckpt_dir)
    assert not (tmp_path / "release").exists()


def test_metadata_cannot_override_release_fields(tmp_path: Path):
    task = ToyTask()
    ckpt_dir = _write_ckpt(tmp_path, _trained_state(task))
    with pytest.raises(ValueError, match="overwrite a release field"):
        _export(tmp_path, task, ckpt_dir, metadata={"step": 1})


# ---------------------------------------------------------------------------
# release_config_yaml
# ---------------------------------------------------------------------------

def test_config_drops_path_and_keeps_interpolations():
    cfg = OmegaConf.create({
        "path": {"ckpt": "/mnt/data/somewhere"},
        "out": "${path.ckpt}/finetune",
        "models": {"default_backbone": "siglip2_large_384"},
    })
    text = release_config_yaml(cfg)
    loaded = OmegaConf.create(text)
    assert "path" not in loaded
    assert "/mnt/data" not in text
    assert OmegaConf.to_container(loaded, resolve=False)["out"] == "${path.ckpt}/finetune"


# ---------------------------------------------------------------------------
# Config and registry wiring
# ---------------------------------------------------------------------------

def test_export_config_composes():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(_ROOT / "conf")):
        cfg = compose(
            config_name="release/export",
            overrides=["recipe=aaai_s1_qwen_large_hn", "ckpt_dir=/tmp/x"],
        )
        recipe = compose(config_name="finetune/aaai_s1_qwen_large_hn")
    assert cfg.recipe == "aaai_s1_qwen_large_hn"
    assert cfg.frozen_atol == 0.0 and cfg.overwrite is False
    assert recipe.models.default_backbone == "siglip2_large_384"


def test_backbone_spec():
    from models import backbone_spec

    alias, wrapper, kwargs = backbone_spec("siglip2-large-384")
    assert (alias, wrapper) == ("siglip2_large_384", "SigLIP2")
    assert kwargs == {"model_id": "google/siglip2-large-patch16-384"}
    kwargs["model_id"] = "changed"
    assert backbone_spec("siglip2_large_384")[2]["model_id"] == "google/siglip2-large-patch16-384"
    with pytest.raises(ValueError, match="Unknown backbone"):
        backbone_spec("nope")
