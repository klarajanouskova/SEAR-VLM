"""Tests for :mod:`finetune.build`, the one recipe -> backbone -> adapter ->
resolution -> task -> checkpoint chain shared by training and both eval loaders.

- The training build is bit-identical to the inline sequence the training
  script ran before the chain was shared (kept below as the reference), for the
  fp32 and the bf16-preload branch, with and without a resolution override.
- Each of the three callers goes through the shared functions.
- Both eval weight readers load a full checkpoint exactly, apply WiSE-FT the
  same way, and refuse a lean ``last/`` before anything is built.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import finetune.build as build_mod  # noqa: E402
from finetune.heads.contrastive_scaler import ContrastiveScaler  # noqa: E402
from finetune.optim import trainable_params  # noqa: E402
from finetune.wise_ft import interpolate_state, snapshot_state  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes: a tiny backbone / adapter / task whose construction consumes the
# global RNG and whose head is sized from the adapter grid, like the real ones.
# ---------------------------------------------------------------------------

class _FakeVLM(nn.Module):
    def __init__(self, dtype: torch.dtype | None):
        super().__init__()
        self.trunk = nn.Linear(4, 8)
        self.pool = nn.Linear(8, 8)
        if dtype is not None:
            self.to(dtype)


class _FakeAdapter(nn.Module):
    def __init__(self, vlm: _FakeVLM, events: list):
        super().__init__()
        self.vlm = vlm
        self.grid_size = 2
        self.image_size = 32
        self._events = events

    def set_input_resolution(self, resolution):
        self._events.append(("set_input_resolution", resolution))
        if resolution is not None:
            self.image_size = int(resolution)
            self.grid_size = int(resolution) // 16

    def to(self, *args, **kwargs):
        # Record the bf16-preload move instead of performing it (CPU-only test).
        if kwargs.get("device") == "cuda":
            self._events.append(("adapter.to", "cuda"))
            return self
        return super().to(*args, **kwargs)


class _FakeTask(nn.Module):
    def __init__(self, adapter: _FakeAdapter):
        super().__init__()
        self.adapter = adapter
        # Sized from the grid at construction, like a detection head.
        self.head = nn.Linear(8, adapter.grid_size)
        self.lora_A = nn.Parameter(torch.randn(3, 8))
        self.scaler = ContrastiveScaler(10.0, -5.0)
        # Strategy: freeze the trunk, train the pool (bf16 under the preload).
        for p in adapter.vlm.trunk.parameters():
            p.requires_grad = False


@pytest.fixture
def fakes(monkeypatch):
    """Patch the three construction calls inside finetune.build; record calls."""
    events: list = []

    def load_model(backbone, cfg=None, torch_dtype=None, **kwargs):
        events.append(("load_model", backbone, torch_dtype, tuple(sorted(kwargs.items()))))
        return _FakeVLM(torch_dtype)

    def build_finetune_adapter(vlm):
        events.append(("build_finetune_adapter",))
        return _FakeAdapter(vlm, events)

    def build_task(cfg, adapter):
        events.append(("build_task", adapter.grid_size))
        return _FakeTask(adapter)

    monkeypatch.setattr(build_mod, "load_model", load_model)
    monkeypatch.setattr(build_mod, "build_finetune_adapter", build_finetune_adapter)
    monkeypatch.setattr(build_mod, "build_task", build_task)
    return events, load_model, build_finetune_adapter, build_task


def _recipe(input_resolution=None):
    return OmegaConf.create({
        "models": {"default_backbone": "fake_backbone", "device": "cpu",
                   "input_resolution": input_resolution},
        "task": {"name": "fake"},
    })


def _reference_training_build(cfg, preload_dtype, load_model, build_finetune_adapter, build_task):
    """The training script's inline build before it moved to finetune.build."""
    vlm = load_model(cfg.models.default_backbone, cfg=cfg, torch_dtype=preload_dtype)
    adapter = build_finetune_adapter(vlm)
    adapter.set_input_resolution(cfg.models.get("input_resolution"))
    if preload_dtype is not None:
        adapter.to(device="cuda")
    task = build_task(cfg, adapter)
    if preload_dtype is not None:
        for p in trainable_params(task):
            if p.dtype != torch.float32:
                p.data = p.data.float()
    return adapter, task


def _param_table(module: nn.Module) -> dict:
    return {
        name: (t.detach().clone(), t.dtype, getattr(t, "requires_grad", False))
        for name, t in module.state_dict(keep_vars=True).items()
    }


# ---------------------------------------------------------------------------
# Training path: bit-identical to the reference sequence.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preload_dtype", [None, torch.bfloat16])
@pytest.mark.parametrize("input_resolution", [None, 64])
def test_training_build_matches_reference_sequence(fakes, preload_dtype, input_resolution):
    events, load_model, build_finetune_adapter, build_task = fakes
    cfg = _recipe(input_resolution)

    torch.manual_seed(1234)
    _, ref_task = _reference_training_build(
        cfg, preload_dtype, load_model, build_finetune_adapter, build_task
    )
    ref_events = list(events)
    ref_rng = torch.get_rng_state()
    events.clear()

    torch.manual_seed(1234)
    built = build_mod.build_task_from_recipe(cfg, preload_dtype=preload_dtype, for_training=True)
    assert events == ref_events
    # Training passes no device= to load_model.
    assert events[0] == ("load_model", "fake_backbone", preload_dtype, ())
    assert torch.equal(torch.get_rng_state(), ref_rng)

    ref, new = _param_table(ref_task), _param_table(built.task)
    assert ref.keys() == new.keys()
    for name, (ref_t, ref_dtype, ref_grad) in ref.items():
        new_t, new_dtype, new_grad = new[name]
        assert new_dtype == ref_dtype, name
        assert new_grad == ref_grad, name
        assert torch.equal(new_t, ref_t), name
    if preload_dtype is not None:
        # The trainable pool was upcast to fp32 masters; the frozen trunk stays bf16.
        assert built.task.adapter.vlm.pool.weight.dtype == torch.float32
        assert built.task.adapter.vlm.trunk.weight.dtype == torch.bfloat16
    assert built.adapter is built.task.adapter


def test_resolution_is_applied_before_the_task_is_built(fakes):
    events, *_ = fakes
    built = build_mod.build_task_from_recipe(_recipe(64), preload_dtype=None, for_training=True)
    names = [e[0] for e in events]
    assert names.index("set_input_resolution") < names.index("build_task")
    assert ("build_task", 4) in events
    assert built.task.head.out_features == 4


def test_eval_build_skips_training_only_steps(fakes):
    events, *_ = fakes
    built = build_mod.build_task_from_recipe(
        _recipe(), preload_dtype=torch.bfloat16, for_training=False, device=torch.device("cpu")
    )
    assert events[0] == ("load_model", "fake_backbone", torch.bfloat16, (("device", "cpu"),))
    assert ("adapter.to", "cuda") not in events
    assert built.task.adapter.vlm.pool.weight.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Checkpoint fixtures: a full Accelerate checkpoint and a lean last/.
# ---------------------------------------------------------------------------

class _TrainStateLike:
    """Stands in for the trainer's registered TrainState custom checkpoint."""

    def state_dict(self):
        return {"step": 7}

    def load_state_dict(self, state):
        return None


def _fresh_build(seed: int) -> build_mod.RecipeBuild:
    torch.manual_seed(seed)
    adapter = _FakeAdapter(_FakeVLM(None), [])
    return build_mod.RecipeBuild(adapter=adapter, task=_FakeTask(adapter))


def _save_full_checkpoint(ckpt_dir: Path) -> dict:
    """Save a "trained" task the way the trainer does; return its state."""
    from accelerate import Accelerator

    accelerator = Accelerator(cpu=True)
    task = accelerator.prepare(_fresh_build(seed=2).task)
    accelerator.register_for_checkpointing(_TrainStateLike())
    accelerator.save_state(str(ckpt_dir))
    return snapshot_state(accelerator.unwrap_model(task))


def _make_lean_dir(ckpt_dir: Path) -> Path:
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "trainable_state.safetensors").write_bytes(b"")
    (ckpt_dir / "lean_checkpoint.json").write_text(json.dumps({"format": "lean"}))
    return ckpt_dir


def _assert_state(module: nn.Module, expected: dict):
    got = snapshot_state(module)
    assert got.keys() == expected.keys()
    for k, v in expected.items():
        assert torch.equal(got[k], v), k


@pytest.mark.parametrize("reader", ["safetensors", "accelerate"])
@pytest.mark.parametrize("alpha", [None, 0.5])
def test_load_checkpoint_weights(tmp_path, reader, alpha):
    ft_state = _save_full_checkpoint(tmp_path / "best")
    task = _fresh_build(seed=1).task
    base_state = snapshot_state(task)
    dtypes = {k: v.dtype for k, v in task.state_dict().items()}

    loaded = build_mod.load_checkpoint_weights(
        task, tmp_path / "best", reader=reader, wise_ft_alpha=alpha,
        device=torch.device("cpu"),
    )
    assert loaded is task
    expected = ft_state if alpha is None else interpolate_state(base_state, ft_state, alpha, dtypes)
    _assert_state(loaded, expected)
    if alpha is not None:
        # The LoRA-A rule: lora_A keeps its finetuned value.
        assert torch.equal(loaded.lora_A.detach(), ft_state["lora_A"])


@pytest.mark.parametrize("reader", ["safetensors", "accelerate"])
def test_lean_checkpoint_is_refused(tmp_path, reader):
    lean = _make_lean_dir(tmp_path / "last")
    with pytest.raises(ValueError, match="lean training checkpoint"):
        build_mod.load_checkpoint_weights(
            _fresh_build(seed=1).task, lean, reader=reader, wise_ft_alpha=None,
            device=torch.device("cpu"),
        )


def test_missing_weights_file_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        build_mod.full_weights_file(tmp_path / "empty")


# ---------------------------------------------------------------------------
# The three callers go through the shared functions.
# ---------------------------------------------------------------------------

class _Spy:
    """Records calls; returns a fresh fake build (or raises ``stop``)."""

    def __init__(self, result=None, stop: bool = False):
        self.calls: list = []
        self._result = result
        self._stop = stop

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self._stop:
            raise _Stop()
        return self._result() if callable(self._result) else self._result


class _Stop(Exception):
    pass


def _load_training_script():
    spec = importlib.util.spec_from_file_location(
        "finetune_entry_under_test", _ROOT / "scripts" / "finetune" / "finetune.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_entry_point_uses_shared_build(monkeypatch):
    script = _load_training_script()
    spy = _Spy(stop=True)
    monkeypatch.setattr(script, "setup", lambda cfg, root: None)
    monkeypatch.setattr(script, "cuda_usable", lambda: False)
    monkeypatch.setattr(script, "build_task_from_recipe", spy)
    cfg = OmegaConf.create({"seed": 0, "mixed_precision": "no", "repro": {}})
    with pytest.raises(_Stop):
        script.main(cfg)  # hydra.main passes an explicit cfg straight through
    (args, kwargs), = spy.calls
    assert args == (cfg,)
    assert kwargs == {"preload_dtype": None, "for_training": True}


def _eval_cfg(ckpt_dir: Path, alpha=None):
    return OmegaConf.create({
        "model": {
            "kind": "checkpoint", "recipe": "fake_recipe", "ckpt_dir": str(ckpt_dir),
            "label": "run", "recipe_overrides": ["a=1"],
            "wise_ft": None if alpha is None else {"alpha": alpha},
        },
        "models": {"device": "cpu"},
        "path": {"data": "/data"},
        "mixed_precision": "no",
        "resize_mode": "squash",
    })


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_eval_loader_uses_shared_build_and_loader(monkeypatch, tmp_path, alpha):
    import evaluation.model_loading as ml

    ft_state = _save_full_checkpoint(tmp_path / "best")
    compose_spy = _Spy(result=_recipe())
    build_spy = _Spy(result=lambda: _fresh_build(seed=1))
    monkeypatch.setattr(ml, "compose_recipe", compose_spy)
    monkeypatch.setattr(ml, "build_task_from_recipe", build_spy)
    monkeypatch.setattr(ml, "build_eval_transform_for_vlm", lambda vlm, **kw: None)

    model = ml.load_eval_model(_eval_cfg(tmp_path / "best", alpha))

    (args, kwargs), = compose_spy.calls
    assert args == ("finetune/fake_recipe",)
    assert kwargs["overrides"] == ["a=1"] and kwargs["path_cfg"].data == "/data"
    (args, kwargs), = build_spy.calls
    assert kwargs == {"preload_dtype": None, "for_training": False,
                      "device": torch.device("cpu")}
    base = snapshot_state(_fresh_build(seed=1).task)
    dtypes = {k: v.dtype for k, v in model._task.state_dict().items()}
    expected = ft_state if alpha is None else interpolate_state(base, ft_state, alpha, dtypes)
    _assert_state(model._task, expected)
    assert model.calibration == (
        float(model._task.scaler.logit_scale), float(model._task.scaler.logit_bias)
    )
    assert not model._task.training


def test_eval_loader_refuses_lean_before_building(monkeypatch, tmp_path):
    import evaluation.model_loading as ml

    build_spy = _Spy(stop=True)
    monkeypatch.setattr(ml, "compose_recipe", _Spy(result=_recipe()))
    monkeypatch.setattr(ml, "build_task_from_recipe", build_spy)
    with pytest.raises(ValueError, match="lean training checkpoint"):
        ml.load_eval_model(_eval_cfg(_make_lean_dir(tmp_path / "last")))
    assert build_spy.calls == []


@pytest.mark.parametrize("alpha", [None, 0.5])
def test_dense_encoder_uses_shared_build_and_loader(monkeypatch, tmp_path, alpha):
    import evaluation.dense.encoders as enc

    ft_state = _save_full_checkpoint(tmp_path / "best")
    build_spy = _Spy(result=lambda: _fresh_build(seed=1))
    monkeypatch.setattr(enc, "build_task_from_recipe", build_spy)
    ft_cfg = _recipe()

    encoder = enc.build_finetuned_encoder(
        ft_cfg, tmp_path / "best", torch.device("cpu"), label="col", wise_ft_alpha=alpha
    )

    (args, kwargs), = build_spy.calls
    assert args == (ft_cfg,)
    assert kwargs == {"preload_dtype": None, "for_training": False}
    fresh = _fresh_build(seed=1).task
    dtypes = {k: v.dtype for k, v in fresh.state_dict().items()}
    expected = (
        ft_state if alpha is None
        else interpolate_state(snapshot_state(fresh), ft_state, alpha, dtypes)
    )
    # The encoder exposes the loaded task's adapter and scaler.
    adapter_expected = {
        k[len("adapter."):]: v for k, v in expected.items() if k.startswith("adapter.")
    }
    _assert_state(encoder.adapter, adapter_expected)
    assert torch.equal(encoder.scaler.logit_scale.detach(), expected["scaler.logit_scale"])
    assert encoder.vlm is encoder.adapter.vlm
    assert encoder.has_detection is False


def test_dense_encoder_refuses_lean_before_building(monkeypatch, tmp_path):
    import evaluation.dense.encoders as enc

    build_spy = _Spy(stop=True)
    monkeypatch.setattr(enc, "build_task_from_recipe", build_spy)
    with pytest.raises(ValueError, match="lean training checkpoint"):
        enc.build_finetuned_encoder(
            _recipe(), _make_lean_dir(tmp_path / "last"), torch.device("cpu"), label="col"
        )
    assert build_spy.calls == []


def test_dense_recipe_compose_goes_through_shared_helper(monkeypatch, tmp_path):
    import evaluation.dense.encoders as enc

    spy = _Spy(result=lambda: OmegaConf.create({"models": {}}))
    monkeypatch.setattr(enc, "compose_recipe", spy)
    (tmp_path / "conf").mkdir()
    path_cfg = OmegaConf.create({"data": "/data"})
    cfg = enc.load_finetune_cfg(tmp_path / "conf", "finetune/x", path_cfg, overrides=["b=2"])
    (args, kwargs), = spy.calls
    assert args == ("finetune/x",)
    assert kwargs == {"path_cfg": path_cfg, "overrides": ["b=2"]}
    assert OmegaConf.is_struct(cfg) is False


def test_compose_recipe_attaches_path_in_struct_mode(tmp_path):
    from hydra import initialize_config_dir

    conf = tmp_path / "conf"
    (conf / "finetune").mkdir(parents=True)
    (conf / "finetune" / "r.yaml").write_text(
        "# @package _global_\nmodels:\n  default_backbone: x\nlr: 1\n"
    )
    with initialize_config_dir(version_base=None, config_dir=str(conf)):
        cfg = build_mod.compose_recipe(
            "finetune/r", path_cfg=OmegaConf.create({"data": "/d"}), overrides=["lr=2"]
        )
    assert cfg.path.data == "/d" and cfg.lr == 2
    assert OmegaConf.is_struct(cfg)
