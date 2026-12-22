"""One model façade for offline evaluation.

Replaces the four checkpoint-loading spellings the old eval scripts grew
(``ckpt_dir`` / ``out``+``run_name``+``eval.ckpt_subdir`` / ``wise_ft.ckpt_dir``
/ ``ckpt_state``) with a single ``model`` config group:

``kind: backbone``
    A base VLM by factory name (``models.load_model``), wrapped in its
    :class:`~models.finetune_adapter.FinetuneAdapter` for batched encoding.

``kind: checkpoint``
    A finetune checkpoint. The training recipe (``conf/finetune/<recipe>.yaml``)
    is composed in-code and the exact training task is rebuilt with
    :func:`finetune.build.build_task_from_recipe` (the build training uses) so
    the strict ``model.safetensors`` load matches key-for-key. Calibration comes
    from the checkpoint's trained ``ContrastiveScaler``.

Task runners only ever see the :class:`EvalModel`: batched image/text encoders
returning raw (un-normalized) features, a ``(scale, bias)`` calibration, and
the eval transform.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from omegaconf import DictConfig
from torch import Tensor

from datasets.transforms import build_eval_transform_for_vlm
from finetune.build import (
    build_task_from_recipe,
    compose_recipe,
    full_weights_file,
    load_checkpoint_weights,
)
from finetune.release import is_release_dir, read_release_metadata, resolve_checkpoint
from models import load_model
from models.finetune_adapter import build_finetune_adapter


@dataclass
class EvalModel:
    """What a task runner needs from any evaluated model."""

    label: str
    adapter: object                       # FinetuneAdapter: batched encoders
    calibration: tuple[float | None, float | None]   # (logit_scale, logit_bias)
    transform: Callable                   # eval image transform
    device: torch.device
    autocast_dtype: torch.dtype | None
    _task: object = field(default=None, repr=False)  # keeps ckpt task alive

    @torch.no_grad()
    def encode_images(self, pixel_values: Tensor) -> Tensor:
        """``(B, 3, H, W) -> (B, D)`` raw image features."""
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype is not None,
        ):
            return self.adapter(pixel_values.to(self.device))

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> Tensor:
        """``list[str] -> (C, D)`` raw text features (frozen text tower)."""
        return self.adapter.encode_class_prompts(list(texts))


def _compose_recipe(model_cfg: DictConfig, path_cfg: DictConfig) -> DictConfig:
    """Compose ``conf/finetune/<recipe>.yaml`` inside the running Hydra app."""
    overrides = [str(o) for o in (model_cfg.get("recipe_overrides") or [])]
    return compose_recipe(
        f"finetune/{model_cfg.recipe}", path_cfg=path_cfg, overrides=overrides
    )


def resolve_device(cfg: DictConfig):
    """``(device, preload_dtype, autocast_dtype)`` for an eval run.

    Shared with the WiSE-FT sweep driver, which used to carry a copy.
    """
    from util.cuda import cuda_usable

    use_gpu = cuda_usable() and str(cfg.models.device).startswith("cuda")
    device = torch.device(cfg.models.device if use_gpu else "cpu")
    bf16 = str(cfg.mixed_precision) == "bf16" and use_gpu
    preload_dtype = torch.bfloat16 if bf16 else None
    autocast_dtype = torch.bfloat16 if bf16 else None
    return device, preload_dtype, autocast_dtype


@dataclass
class RecipeTask:
    """A rebuilt training task, ready for its checkpoint weights."""

    task: object
    adapter: object
    recipe_cfg: DictConfig
    ckpt_dir: Path


def build_recipe_task(cfg: DictConfig, *, device, preload_dtype) -> RecipeTask:
    """Rebuild the exact training task a checkpoint was saved from.

    Validates the ``model`` entry, composes the recipe with the eval run's
    ``path`` node, locates the checkpoint or release (a lean checkpoint is refused)
    and builds the task with :func:`finetune.build.build_task_from_recipe`, the
    same build training uses, then moves it to ``device`` in eval mode. The
    weights are not loaded here: :func:`load_eval_model` loads them through
    :func:`finetune.build.load_checkpoint_weights`.
    """
    mc = cfg.model
    if not mc.get("ckpt_dir"):
        raise ValueError("model.kind=checkpoint requires model.ckpt_dir.")
    if not mc.get("label"):
        raise ValueError(
            "model.kind=checkpoint requires an explicit model.label "
            "(the results subdir, e.g. the run name)."
        )

    recipe_cfg = _compose_recipe(mc, cfg.path)
    ckpt_dir = resolve_checkpoint(mc.ckpt_dir)
    if not is_release_dir(ckpt_dir):
        full_weights_file(ckpt_dir)  # refuses a lean or missing checkpoint
    else:
        released = read_release_metadata(ckpt_dir)["recipe"]
        if released != str(mc.recipe):
            raise ValueError(
                f"{mc.ckpt_dir} was trained with recipe {released!r}, but model.recipe is "
                f"{str(mc.recipe)!r}. Set model.recipe={released}."
            )
    built = build_task_from_recipe(
        recipe_cfg, preload_dtype=preload_dtype, for_training=False, device=device
    )
    task = built.task.to(device)
    task.eval()
    return RecipeTask(task=task, adapter=built.adapter, recipe_cfg=recipe_cfg, ckpt_dir=ckpt_dir)


def load_eval_model(cfg: DictConfig) -> EvalModel:
    """Build the :class:`EvalModel` selected by ``cfg.model``.

    ``cfg`` is the eval run config: ``cfg.model`` (the group), ``cfg.models``
    (device/cache plumbing for ``load_model``), ``cfg.path`` (injected by
    ``util.path_config.setup``) and ``cfg.mixed_precision``.
    """
    device, preload_dtype, autocast_dtype = resolve_device(cfg)

    kind = str(cfg.model.kind)
    label = cfg.model.get("label")
    if kind == "backbone":
        label = label or str(cfg.model.backbone)
        vlm = load_model(
            str(cfg.model.backbone), cfg=cfg, torch_dtype=preload_dtype, device=str(device)
        )
        try:
            adapter = build_finetune_adapter(vlm)
            scale, bias = vlm.logit_calibration()
        except NotImplementedError as err:
            # build_finetune_adapter / logit_calibration are SigLIP-only today.
            # The old multilabel bench scored CLIP via a per-image cosine
            # fallback; restoring CLIP here needs a CLIP FinetuneAdapter
            # (models/finetune_adapter.py names it as a planned follow-up).
            raise NotImplementedError(
                f"backbone {cfg.model.backbone!r} is not supported by the eval "
                "runner yet — it needs a FinetuneAdapter (batched encoders) and "
                "a logit_calibration in models/. Currently SigLIP/SigLIP2 only."
            ) from err
        # Same knob as the checkpoint branch, but explicit here: a base backbone
        # has no recipe to read `models.input_resolution` from, so the resolution
        # must be stated on the model entry. It matters whenever the base column
        # is compared against a finetune trained at a non-native size — the
        # DINOv3.txt family trains at 384 while the backbone's native size is 224,
        # and a base row at 224 is not the alpha=0 limit of a sweep run at 384.
        adapter.set_input_resolution(cfg.model.get("input_resolution"))
        adapter.eval()
        task = None
    elif kind == "checkpoint":
        built = build_recipe_task(cfg, device=device, preload_dtype=preload_dtype)
        task, adapter = built.task, built.adapter
        # WiSE-FT: `model.wise_ft.alpha` (null = plain finetuned load) gives a
        # weight-space interpolation toward the pretrained backbone the task
        # was built from. alpha=1 is this checkpoint; alpha=0 the base weights
        # through the same trained head/scaler, so a WiSE-FT point is just this
        # entry with an alpha.
        wise_ft = cfg.model.get("wise_ft")
        alpha = None if wise_ft is None else wise_ft.get("alpha")
        load_checkpoint_weights(
            task, built.ckpt_dir, reader="safetensors", wise_ft_alpha=alpha
        )
        scale = float(task.scaler.logit_scale)
        bias = (
            float(task.scaler.logit_bias)
            if getattr(task.scaler, "logit_bias", None) is not None
            else None
        )
    else:
        raise ValueError(f"Unknown model.kind {kind!r}; use 'backbone' or 'checkpoint'.")

    return EvalModel(
        label=str(label),
        adapter=adapter,
        calibration=(scale, bias),
        # NOT build_transform(adapter.vlm.processor, ...): DINOv3.txt has no HF
        # processor, so reaching for it here crashed every dinov3txt eval with
        # AttributeError before any work was done. build_eval_transform_for_vlm
        # is the backbone-agnostic entry point (HF processor when there is one,
        # vlm_norm_stats otherwise) — the same contract the dense/region path
        # already honours via build_region_transform_for_vlm. image_size comes
        # from the adapter so a models.input_resolution override is respected.
        transform=build_eval_transform_for_vlm(
            adapter.vlm, image_size=adapter.image_size, resize_mode=str(cfg.resize_mode)
        ),
        device=device,
        autocast_dtype=autocast_dtype,
        _task=task,
    )
