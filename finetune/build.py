"""Build a finetune task from its training recipe, and load checkpoint weights into it.

Training, the task-based eval loader (:mod:`evaluation.model_loading`) and the
dense benchmark (:mod:`evaluation.dense.encoders`) all need the same chain::

    recipe config -> backbone -> finetune adapter -> input resolution -> task

and the two eval paths then load a checkpoint into the task, optionally as a
WiSE-FT interpolation. That chain lives here once. A checkpoint's state dict
only maps onto a task built exactly as in training, so any step added to one
caller and not the others makes evaluation silently disagree with training.
Add new build steps here, not in a caller.

The two eval paths read weights differently and keep doing so:

- ``"safetensors"``: a strict ``load_state_dict`` of ``model.safetensors``.
- ``"accelerate"``: ``Accelerator.prepare`` + ``accelerator.load_state`` on the
  whole checkpoint directory. Besides the weights this also restores the RNG
  state saved with the checkpoint, so the two are not interchangeable.

Both also read a release folder (:mod:`finetune.release`), which holds only the
learned tensors: the pretrained trunk of the freshly built task is verified and the
learned tensors are loaded on top. The weights are the same as a full checkpoint's
under either reader; a release carries no RNG state.

Otherwise both need a full Accelerate checkpoint. A lean ``last/`` directory (see
:func:`finetune.trainer.checkpoint_format`) stores only the trainable tensors
and is refused with an explicit error.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from hydra import compose
from omegaconf import DictConfig, open_dict

from finetune.optim import trainable_params
from finetune.release import is_release_dir, load_release_weights
from finetune.tasks import build_task
from finetune.tasks.base import TrainingTask
from finetune.trainer import FULL_WEIGHTS_FILE, LEAN_MARKER_FILE, checkpoint_format
from finetune.wise_ft import apply_wise_ft, snapshot_state
from models import load_model
from models.finetune_adapter import build_finetune_adapter

WeightReader = Literal["safetensors", "accelerate"]


def compose_recipe(config_name: str, *, path_cfg: DictConfig, overrides: list[str]) -> DictConfig:
    """Compose a training recipe in the current Hydra context and attach ``path``.

    ``config_name`` is relative to the config root the active Hydra context was
    initialised with (for example ``finetune/<recipe>`` under ``conf/``). The
    recipe needs the runtime ``path`` node (host-specific data / output /
    checkpoint roots) for its path interpolations; training receives it from
    ``util.path_config.setup``, evaluation passes in its own run's node here.
    The composed config is in struct mode and has no ``path`` key, hence
    ``open_dict`` for the insert. The result stays in struct mode.
    """
    recipe_cfg = compose(config_name=config_name, overrides=list(overrides))
    with open_dict(recipe_cfg):
        recipe_cfg.path = path_cfg
    return recipe_cfg


@dataclass
class RecipeBuild:
    """The adapter and task built from a recipe (``adapter.vlm`` is the backbone)."""

    adapter: torch.nn.Module
    task: TrainingTask


def build_task_from_recipe(
    recipe_cfg: DictConfig,
    *,
    preload_dtype: torch.dtype | None,
    for_training: bool,
    device: str | torch.device | None = None,
) -> RecipeBuild:
    """Build the backbone, its finetune adapter and the task a recipe describes.

    Args:
        recipe_cfg: the training recipe (``models``, ``task``, ... and ``path``).
        preload_dtype: dtype the backbone weights are loaded in (``None`` = the
            backbone's default, fp32).
        for_training: ``True`` only for the training entry point. With a bf16
            ``preload_dtype`` it moves the adapter to CUDA before the task is
            built and upcasts the trainable parameters to fp32 afterwards (see
            below). Evaluation passes ``False``: it never optimises, and the
            upcast would change the dtype the loaded weights are evaluated in.
        device: passed to ``load_model`` as ``device=``. ``None`` lets
            ``load_model`` read ``recipe_cfg.models.device``.

    The order of the steps is part of the contract. Random initialisation
    (new heads, LoRA layers) draws from the global RNG, so a training run is
    reproducible only if every construction step happens in this order after
    seeding, and a checkpoint loads key-for-key only into a task built the same
    way.
    """
    load_kwargs = {} if device is None else {"device": str(device)}
    vlm = load_model(
        str(recipe_cfg.models.default_backbone),
        cfg=recipe_cfg, torch_dtype=preload_dtype, **load_kwargs,
    )
    adapter = build_finetune_adapter(vlm)
    # Optional high-resolution finetuning: run the backbone at a non-native
    # resolution with position embeddings interpolated to the new patch grid.
    # Evaluation must apply the resolution the checkpoint was TRAINED at, or the
    # model is scored on the wrong grid: DINOv3.txt recipes train at 384 px
    # while the backbone's native size is 224, i.e. a 24x24 versus a 14x14 grid.
    # This MUST precede build_task: a detection head is sized from
    # adapter.grid_size / adapter.image_size when it is constructed.
    adapter.set_input_resolution(recipe_cfg.models.get("input_resolution"))

    bf16_training = for_training and preload_dtype is not None
    if bf16_training:
        # The bf16 preload exists so the model is never materialised in fp32
        # (unified-memory GPUs): move the bf16 CPU model to CUDA in one step
        # (~400 MB peak versus ~1.2 GB for a post-load fp32->bf16 cast).
        adapter.to(device="cuda")

    # The task builds its head (which may need the live, not-yet-frozen text
    # tower) and then applies the adapter strategy (freezing / LoRA).
    task = build_task(recipe_cfg, adapter)

    if bf16_training:
        # The bf16 preload materialises every backbone weight in bf16, including
        # parameters the strategy later unfreezes (MAP head / pooler / probe).
        # With Accelerate, mixed_precision="bf16" is autocast-only, so AdamW
        # would update raw bf16 weights (relative eps ~4e-3) and quantise away
        # typical lr~1e-4 updates. Upcast trainable params to fp32 masters (LoRA
        # A/B already are; autocast re-casts per op, so the forward stays bf16).
        for p in trainable_params(task):
            if p.dtype != torch.float32:
                p.data = p.data.float()

    return RecipeBuild(adapter=adapter, task=task)


def require_full_checkpoint(ckpt_dir: Path) -> None:
    """Refuse a checkpoint directory that is not a full Accelerate checkpoint.

    A release folder passes: its loader rebuilds and verifies the frozen weights.
    A lean ``last/`` lacks the frozen pretrained weights, so loading it for
    evaluation would mix trained tensors with whatever the fresh build holds.
    Interrupted or ambiguous directories raise from
    :func:`finetune.trainer.checkpoint_format`.
    """
    if is_release_dir(ckpt_dir):
        return
    if checkpoint_format(ckpt_dir) == "lean":
        raise ValueError(
            f"{ckpt_dir} is a lean training checkpoint ({LEAN_MARKER_FILE}, no "
            f"{FULL_WEIGHTS_FILE}). It stores only the trainable tensors and can "
            "only resume training. Evaluate best/, or last/ after the final epoch, "
            "or train with last_checkpoint_format=full."
        )


def full_weights_file(ckpt_dir: Path) -> Path:
    """``<ckpt_dir>/model.safetensors`` of a full checkpoint, checked to exist."""
    if is_release_dir(ckpt_dir):
        raise ValueError(f"{ckpt_dir} is a release folder, not a full checkpoint.")
    require_full_checkpoint(ckpt_dir)
    model_file = ckpt_dir / FULL_WEIGHTS_FILE
    if not model_file.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {model_file}")
    return model_file


class _DiscardState:
    """Absorbs the trainer's registered ``TrainState`` custom checkpoint.

    ``accelerator.load_state`` errors when the number of ``custom_checkpoint_*``
    files on disk does not match the number of registered objects. The trainer
    registers one (step / epoch / best bookkeeping) that evaluation does not
    need, so a no-op sink is registered to make the counts match.
    """

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state) -> None:
        return None


def load_checkpoint_weights(
    task: torch.nn.Module,
    ckpt_dir: Path,
    *,
    reader: WeightReader,
    wise_ft_alpha: float | None,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Load a full checkpoint or a release into ``task``, optionally as a WiSE-FT point.

    ``reader`` selects how the weights are read (see the module docstring);
    ``device`` is required for ``"accelerate"`` (CPU vs. GPU accelerator).
    Returns the loaded module: ``task`` itself for ``"safetensors"``, the
    unwrapped prepared module for ``"accelerate"``.

    WiSE-FT (``wise_ft_alpha`` not ``None``): the task still holds the
    pretrained weights it was built from, so they are snapshotted before the
    checkpoint overwrites them and the two are interpolated afterwards
    (:func:`finetune.wise_ft.apply_wise_ft`). ``alpha=1`` is the checkpoint,
    ``alpha=0`` the base backbone through the same trained head and scaler.
    """
    require_full_checkpoint(ckpt_dir)
    if reader == "accelerate" and device is None:
        raise ValueError("reader='accelerate' requires device.")
    if reader not in ("safetensors", "accelerate"):
        raise ValueError(f"Unknown weight reader {reader!r}; use 'safetensors' or 'accelerate'.")
    if is_release_dir(ckpt_dir):
        if device is not None:
            task.to(device)

        def _module() -> torch.nn.Module:
            return task

        def _load() -> None:
            load_release_weights(task, ckpt_dir)
    elif reader == "safetensors":
        from safetensors.torch import load_file

        model_file = full_weights_file(ckpt_dir)

        def _module() -> torch.nn.Module:
            return task

        def _load() -> None:
            task.load_state_dict(load_file(str(model_file)))
    else:
        from accelerate import Accelerator

        accelerator = Accelerator(cpu=(device.type == "cpu"))
        prepared = accelerator.prepare(task)
        accelerator.register_for_checkpointing(_DiscardState())

        # unwrap_model returns the same underlying module before and after
        # load_state, so a snapshot taken before the load is the base of the
        # interpolation applied after it.
        def _module() -> torch.nn.Module:
            return accelerator.unwrap_model(prepared)

        def _load() -> None:
            accelerator.load_state(str(ckpt_dir))

    base_state = snapshot_state(_module()) if wise_ft_alpha is not None else None
    _load()
    module = _module()
    if wise_ft_alpha is not None:
        apply_wise_ft(module, base_state, float(wise_ft_alpha))
    return module
