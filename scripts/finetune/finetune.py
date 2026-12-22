"""VLM finetuning entry point — thin Hydra assembly.

Builds the backbone, its adapter and the paradigm-specific ``TrainingTask``
with :func:`finetune.build.build_task_from_recipe` (the same build the eval
loaders use) and runs it with :class:`~finetune.trainer.Trainer`.

The same script drives every paradigm — classification, in-batch
contrastive, region contrastive — selected by ``cfg.task.name``.

Run::

    python scripts/finetune/finetune.py --config-name finetune/aaai_s1_qwen_large_hn
    python scripts/finetune/finetune.py --config-name finetune/aaai_s1_qwen_large_loraall_hn

For multi-GPU::

    accelerate launch --multi_gpu --num_processes 4 \\
        scripts/finetune/finetune.py --config-name finetune/aaai_s1_qwen_large_hn

(``accelerate config`` once per machine to set defaults — DDP, FSDP, etc.)
"""
from __future__ import annotations

import sys
from pathlib import Path

# Script lives in scripts/finetune/ → project root is parents[2].
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
import torch
from omegaconf import DictConfig

from finetune.build import build_task_from_recipe
from finetune.repro import make_generator, seed_everything, worker_init_fn
from finetune.trainer import Trainer
from util.cuda import cuda_usable
from util.path_config import get_base_path, setup


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"), config_name="finetune/aaai_s1_qwen_large_hn")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    # Seed before any model / dataset construction so random init (e.g. new
    # nn.Linear head, LoRA layers, dataset internal RNGs) draws from the
    # configured seed. The trainer calls seed_everything again (idempotent)
    # to be safe for callers that construct it directly.
    repro_cfg = cfg.get("repro", {}) or {}
    seed_everything(
        int(cfg.get("seed", 0)),
        workers=True,
        deterministic=bool(repro_cfg.get("deterministic", False)),
        device_specific=bool(repro_cfg.get("device_specific_seed", True)),
    )

    # Unified-memory GPU workaround (e.g. GB10): load directly in bf16 via
    # from_pretrained so the model is never materialised in fp32. When
    # mixed_precision is not bf16 (or CUDA is absent), the backbone is loaded in
    # fp32 on the CPU. The build order and the bf16 handling are documented in
    # finetune.build.build_task_from_recipe, shared with the eval loaders.
    mixed_precision = cfg.get("mixed_precision", "no")
    use_gpu = cuda_usable()
    preload_dtype = torch.bfloat16 if mixed_precision == "bf16" and use_gpu else None

    built = build_task_from_recipe(cfg, preload_dtype=preload_dtype, for_training=True)
    adapter, task = built.adapter, built.task

    # Each task owns its dataloader contract (collation, val-set kwargs,
    # drop_last semantics). Default (classification) goes through the
    # factory with ``collate_image_label``; contrastive tasks override.
    train_loader, val_loader = type(task).build_dataloaders(
        cfg, adapter,
        worker_init_fn=worker_init_fn,
        generator=make_generator(),
    )

    ckpt_dir = get_base_path(cfg, _PROJECT_ROOT) / cfg.get("out", "finetune") / cfg.run_name
    trainer = Trainer(
        cfg,
        task=task,
        train_loader=train_loader,
        val_loader=val_loader,
        ckpt_dir=ckpt_dir,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
