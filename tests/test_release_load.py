"""Tests for loading a release folder (:mod:`finetune.release`, :mod:`sear_vlm`).

The toy tests cover the checks. The ``weights`` tests build real recipes on small
backbones, perturb the trainable tensors as training would, export the result and
require that every way of loading the release equals loading the full checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file, save_file

import finetune.release as release
from finetune.build import full_weights_file, load_checkpoint_weights
from finetune.licensing import LICENSE_DIR, WEIGHTS_LICENSES
from finetune.trainer import FULL_WEIGHTS_FILE
from tests.test_release_export import ToyTask, _export, _trained_state, _write_ckpt

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def exported(tmp_path):
    ckpt = _trained_state(ToyTask())
    ckpt_dir = _write_ckpt(tmp_path, ckpt)
    _export(tmp_path, ToyTask(), ckpt_dir, wrapper="SigLIP2")
    return tmp_path / "release", ckpt_dir


def _state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("reader", ["safetensors", "accelerate"])
@pytest.mark.parametrize("alpha", [None, 0.5])
def test_release_equals_full_checkpoint(exported, reader, alpha):
    folder, ckpt_dir = exported
    kw = dict(wise_ft_alpha=alpha, device=torch.device("cpu"))
    full = load_checkpoint_weights(ToyTask(), ckpt_dir, reader="safetensors", **kw)
    lean = load_checkpoint_weights(ToyTask(), folder, reader=reader, **kw)
    _assert_same(_state(full), _state(lean))


def test_changed_trunk_is_refused_and_task_untouched(exported):
    task = ToyTask(seed=1)  # another "pretrained" model
    before = _state(task)
    with pytest.raises(ValueError, match="pretrained tensor"):
        release.load_release_weights(task, exported[0])
    _assert_same(before, _state(task))


def test_mismatched_files_and_tasks_are_refused(exported):
    folder, _ = exported
    task = ToyTask()
    task.register_buffer("extra", torch.zeros(1))
    with pytest.raises(ValueError, match="does not match the task"):
        release.load_release_weights(task, folder)

    path = folder / release.RELEASE_WEIGHTS_FILE
    weights = load_file(str(path))
    save_file({k: (v[:2].clone() if k == "head.bias" else v) for k, v in weights.items()}, str(path))
    with pytest.raises(ValueError, match="another shape"):
        release.load_release_weights(ToyTask(), folder)
    save_file({k: v for k, v in weights.items() if k != "head.bias"}, str(path))
    with pytest.raises(ValueError, match="does not hold the tensors"):
        release.load_release_weights(ToyTask(), folder)


def test_load_release_turns_on_the_attention_guard_first(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(release, "configure_sdpa_backends", lambda: calls.append(1))
    with pytest.raises(FileNotFoundError):
        release.load_release(tmp_path)
    assert calls == [1]


def test_unknown_format_version_is_refused(exported):
    marker = exported[0] / release.RELEASE_MARKER_FILE
    meta = json.loads(marker.read_text())
    marker.write_text(json.dumps({**meta, "format_version": 99}))
    with pytest.raises(ValueError, match="99"):
        release.read_release_metadata(exported[0])


def test_resolve_checkpoint(exported, tmp_path, monkeypatch):
    folder, ckpt_dir = exported
    run = ckpt_dir.parent
    assert release.resolve_checkpoint(run, "best") == ckpt_dir
    assert release.resolve_checkpoint(ckpt_dir) == ckpt_dir
    assert release.resolve_checkpoint(folder, "best") == folder  # one checkpoint, no subdir
    with pytest.raises(ValueError, match="release folder"):
        full_weights_file(folder)

    calls = []

    def fake_download(repo, **kw):
        calls.append((repo, kw))
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    assert release.resolve_checkpoint("hf://org/repo/release@v1", "best") == folder
    (repo, kw), = calls
    assert repo == "org/repo" and kw["revision"] == "v1"
    assert "release/sear_weights.safetensors" in kw["allow_patterns"]
    with pytest.raises(ValueError, match="not a Hub release"):
        release.resolve_checkpoint("hf://repo")
    with pytest.raises(FileNotFoundError, match="not a SEAR release"):
        release.resolve_checkpoint("hf://org/repo")


def test_eval_runner_names_the_right_recipe(exported, monkeypatch):
    import evaluation.model_loading as ml

    monkeypatch.setattr(ml, "compose_recipe", lambda *a, **k: OmegaConf.create({}))
    cfg = OmegaConf.create({
        "model": {"ckpt_dir": str(exported[0]), "label": "x", "recipe": "other"}, "path": {},
    })
    with pytest.raises(ValueError, match="model.recipe=toy_recipe"):
        ml.build_recipe_task(cfg, device="cpu", preload_dtype=None)


def test_license_files(tmp_path):
    ckpt_dir = _write_ckpt(tmp_path, _trained_state(ToyTask()))
    for wrapper, lic in WEIGHTS_LICENSES.items():
        meta = _export(tmp_path, ToyTask(), ckpt_dir, wrapper=wrapper, overwrite=True)
        out = tmp_path / "release"
        assert meta["license"] == lic.license_id
        assert (out / "LICENSE").read_bytes() == (LICENSE_DIR / lic.file).read_bytes()
        assert ("Built with DINOv3" in (out / "NOTICE").read_text()) == (wrapper == "DINOv3Txt")
    with pytest.raises(ValueError, match="No release license"):
        _export(tmp_path, ToyTask(), ckpt_dir, wrapper="Other", overwrite=True)


def test_every_paper_recipe_has_a_license():
    from hydra import compose, initialize_config_dir

    from models import backbone_spec

    recipes = sorted(p.stem for p in (ROOT / "conf/finetune").glob("aaai_s1_qwen_*.yaml"))
    assert recipes
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "conf")):
        for recipe in recipes:
            cfg = compose(config_name=f"finetune/{recipe}")
            assert backbone_spec(cfg.models.default_backbone)[1] in WEIGHTS_LICENSES, recipe


# ---------------------------------------------------------------------------
# Real recipes on small backbones
# ---------------------------------------------------------------------------

@pytest.mark.weights
@pytest.mark.parametrize("recipe,backbone,lora_layers", [
    # LoRA recipes adapt all blocks of the large towers; the base towers have 12.
    ("aaai_s1_qwen_large_hn", "siglip2_base", None),
    ("aaai_s1_qwen_large_loraall_hn", "siglip2_base", 12),
    ("aaai_s1_qwen_clip_hn", "clip_base_16", None),
    ("aaai_s1_qwen_clip_loraall_hn", "clip_base_16", 11),
    ("aaai_s1_qwen_eva02_hn", "eva02_clip_base_16_224", None),
    ("aaai_s1_qwen_eva02_loraall_hn", "eva02_clip_base_16_224", 11),
])
def test_real_recipe_round_trip(tmp_path, recipe, backbone, lora_layers):
    from hydra import initialize_config_dir

    from finetune.build import build_task_from_recipe, compose_recipe
    from models import backbone_spec
    from sear_vlm import SEAR

    path = OmegaConf.create({"data": "/d", "out": "/o", "ckpt": None, "report": "/r",
                             "predictions": "/p"})
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "conf")):
        overrides = [f"models.default_backbone={backbone}"]
        if lora_layers is not None:
            overrides.append(f"adapter.kwargs.num_last_layers={lora_layers}")
        cfg = compose_recipe(f"finetune/{recipe}", path_cfg=path, overrides=overrides)

    def build():
        return build_task_from_recipe(cfg, preload_dtype=None, for_training=False, device="cpu").task

    # "Training": move every trainable tensor, store the frozen trunk in bf16.
    fresh = build()
    kept, frozen, _ = release.partition_state_keys(fresh)
    trainable = {n for n, p in fresh.named_parameters() if p.requires_grad}
    assert trainable and frozen
    g = torch.Generator().manual_seed(0)
    state = {}
    for k, v in fresh.state_dict().items():
        v = v.detach().clone()
        if k in trainable:
            v += 0.02 * v.abs().mean().clamp(min=1e-3) * torch.randn(v.shape, generator=g)
        elif k in frozen and v.is_floating_point():
            v = v.to(torch.bfloat16)
        state[k] = v.contiguous()
    ckpt_dir = tmp_path / recipe / "best"
    ckpt_dir.mkdir(parents=True)
    save_file(state, str(ckpt_dir / FULL_WEIGHTS_FILE))
    folder = tmp_path / "release"
    release.export_release(
        fresh, ckpt_dir, folder, recipe=recipe, config_yaml=release.release_config_yaml(cfg),
        wrapper=backbone_spec(backbone)[1],
    )
    del fresh
    assert (folder / release.RELEASE_WEIGHTS_FILE).stat().st_size < (
        ckpt_dir / FULL_WEIGHTS_FILE).stat().st_size
    (ckpt_dir / FULL_WEIGHTS_FILE).unlink()  # several hundred MB

    full = build()
    full.load_state_dict(state)
    full.eval()
    expected = _state(full)
    model = SEAR.from_pretrained(folder)  # from config.yaml alone, no Hydra
    task = model.encoder.adapter
    prefix = "adapter."
    _assert_same({k[len(prefix):]: v for k, v in expected.items() if k.startswith(prefix)},
                 _state(task))
    assert torch.equal(model.encoder.scaler.logit_scale, full.scaler.logit_scale)

    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (90, 120, 3), dtype=np.uint8))
    encoded = model.encode_image(image)
    boxes = [(0, 0, 60, 45), (30, 20, 118, 88), (5, 5, 6, 6)]
    masks = np.zeros((3, 90, 120), dtype=bool)
    masks[0, :45, :60] = masks[1, 20:88, 30:118] = masks[2, 5, 5] = True
    from_boxes, from_masks = model.encode_boxes(encoded, boxes), model.encode_masks(encoded, masks)
    assert from_boxes.shape == from_masks.shape == (3, model.encoder.embed_dim)
    assert torch.allclose(from_boxes.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert not torch.allclose(from_boxes[0], from_boxes[1], atol=1e-3)
    assert torch.allclose(from_boxes[0], from_masks[0], atol=1e-5)  # same patches

    # Same embeddings as the full checkpoint through the training-side adapter.
    from evaluation.dense.geometry import indices_to_bags
    pixels = model._transform(image).unsqueeze(0)
    bags = indices_to_bags([model._box_patches(b, image.size) for b in boxes], [0] * 3,
                           torch.device("cpu"))
    with torch.no_grad():
        ref = full.adapter.pool_regions_from_tokens(full.adapter.patch_tokens(pixels), *bags)
    assert torch.allclose(from_boxes, torch.nn.functional.normalize(ref, dim=-1), atol=1e-6)

    texts = model.encode_texts(["a photo of a dog", "a photo of a cat"])
    assert model.logits(from_boxes, texts).shape == (3, 2)
    with pytest.raises(ValueError, match="empty"):
        model.encode_boxes(encoded, [(200, 10, 220, 20)])
    with pytest.raises(ValueError, match="shape"):
        model.encode_masks(encoded, [np.ones((10, 10))])
