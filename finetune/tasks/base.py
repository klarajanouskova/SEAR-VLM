"""Abstract base for training tasks.

A task is one ``nn.Module`` that owns every trainable submodule for one
paradigm and implements two entry points:

- ``forward(batch) -> loss`` — DDP-wrapped by ``accelerator.prepare(task)``,
  so calling ``task(batch)`` from the loop goes through DDP's ``forward``
  hook and gradient sync fires correctly. This is why ``forward`` *is* the
  training step rather than a separate ``train_step`` method.
- ``evaluate(loader, accelerator)`` — full validation pass. ``@torch.no_grad``
  decoration is the implementer's job (see :mod:`finetune.evaluator` for
  DDP-correct helpers that handle cross-rank metric aggregation).

Subclasses also declare ``monitor`` and ``monitor_mode`` so the trainer
knows which metric drives best-checkpoint selection.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader


class TrainingTask(nn.Module, ABC):
    """One finetuning paradigm.

    Subclasses hold all trainable modules as children — the adapter, the
    head/scaler, anything else. This guarantees that:

    - ``accelerator.prepare(task)`` wraps every trainable parameter,
    - ``trainable_params(task)`` returns the right set,
    - ``accelerator.save_state()`` / ``load_state()`` round-trip everything.
    """

    #: Metric key under which the task's ``evaluate`` reports the value used
    #: for best-checkpoint selection (e.g. ``"val/top1"``, ``"val/loss"``).
    monitor: str = ""
    #: ``"max"`` or ``"min"`` — whether ``monitor`` should be maximised or
    #: minimised when picking the best checkpoint.
    monitor_mode: str = "max"
    #: When True and running multi-process, the trainer does NOT shard the val
    #: loader through ``accelerator.prepare``; every rank iterates the same,
    #: full val set (device moves only) and the task's ``evaluate`` must run
    #: collective-free on it (see CropContrastiveTask._group_retrieval). Tasks
    #: whose ``evaluate`` relies on a sharded loader + gather_for_metrics
    #: (classification) keep the default False.
    replicated_val_loader_under_ddp: bool = False

    @classmethod
    @abstractmethod
    def from_config(cls, cfg: DictConfig, adapter) -> "TrainingTask":
        """Build the task from a Hydra config and a constructed adapter.

        The adapter is built once at the script's top level (it depends on
        the backbone, and head construction may need to query its frozen
        text tower); the task then takes ownership.
        """

    @abstractmethod
    def forward(self, batch: dict) -> torch.Tensor:
        """One training step: forward pass + scalar loss.

        Args:
            batch: dict produced by the task's dataloader (the task owns the
                collation contract — see concrete subclasses).

        Returns:
            Scalar loss tensor with ``requires_grad=True``.
        """

    @abstractmethod
    def evaluate(
        self,
        loader: DataLoader,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        """Run a full validation pass.

        Implementations must decorate themselves with ``@torch.no_grad()``
        (a decorator here would not apply to overrides).

        Args:
            loader: validation dataloader, already ``accelerator.prepare``-d.
            accelerator: the Accelerator owning the run.

        Returns:
            Flat ``{metric_name: value}`` dict. Every key the trainer should
            log goes here — including the ``monitor`` key declared on the
            class.
        """

    #: When True the trainer constructs DDP with ``find_unused_parameters=True``.
    #: Only tasks whose ``forward`` has branches that leave trainable params
    #: without gradients on some steps (and cannot cheaply connect them) opt in
    #: — globally forcing it silences genuinely-unused-parameter bugs and adds
    #: a per-backward graph traversal.
    needs_find_unused_parameters: bool = False

    def step_logs(self) -> dict[str, float]:
        """Optional extra logs emitted alongside ``train/loss`` each step.

        Tasks can override to surface paradigm-specific diagnostics
        (e.g. regions-per-batch). Default returns an empty dict.
        """
        return {}

    def in1k_metrics(self, accelerator: Accelerator, *, default_enabled: bool = False) -> dict[str, float]:
        """Gated ImageNet-train zero-shot top-1/5 (``val/in1k_*``).

        The shared backbone-health check (same 10k-image train subset across
        the repo). Reads the top-level ``cfg.eval.in1k`` block from
        ``self._cfg``; returns ``{}`` when absent or disabled so unit-test
        configs without it are undisturbed. The loader + prompt classifier are
        built once and cached on the task (``self._in1k_cache``) across epochs.
        ``default_enabled`` is the task's gate when the config says nothing
        (the crop-family tasks default on; region/OWL default off).
        """
        cfg = getattr(self, "_cfg", None)
        if cfg is None:
            return {}
        ev = cfg.get("eval") or {}
        in1k = ev.get("in1k") or {}
        if not bool(in1k.get("enabled", default_enabled)):
            return {}
        if getattr(self, "_in1k_cache", None) is None:
            self._in1k_cache = {}
        from finetune.in1k_zeroshot import evaluate_in1k_zeroshot

        return evaluate_in1k_zeroshot(self.adapter, cfg, accelerator, cache=self._in1k_cache)

    def dense_val_metrics(self, accelerator: Accelerator) -> dict[str, float]:
        """Gated dev validation on the downstream dense benchmark (``val/dev/*``).

        Runs the real benchmark in miniature on the live weights — the same task
        runners and metric code the offline report uses — so checkpoint selection
        is driven by the metric we actually care about rather than by fit to the
        annotation store (see :mod:`finetune.dense_val` for why that inverts).

        Reads ``cfg.eval.dense_val``; returns ``{}`` when absent or disabled, so
        configs that predate it are undisturbed. Samples are loaded once and
        cached on the task (``self._dense_val_cache``) across evals.

        Requires the task to expose ``adapter`` and ``scaler`` — every contrastive
        task does. Tasks without them (plain classification) will not have a
        region-pooling surface to probe anyway.
        """
        cfg = getattr(self, "_cfg", None)
        if cfg is None:
            return {}
        dense = (cfg.get("eval") or {}).get("dense_val") or {}
        if not bool(dense.get("enabled", False)):
            return {}
        if getattr(self, "_dense_val_cache", None) is None:
            self._dense_val_cache = {}
        from finetune.dense_val import evaluate_dense_val

        return evaluate_dense_val(
            self.adapter, self.scaler, cfg, accelerator, cache=self._dense_val_cache,
        )

    def connect_all_trainable(self, loss: torch.Tensor | None = None) -> torch.Tensor:
        """``loss + 0·sum(trainable params)`` — the DDP connector.

        Used on steps where a forward branch leaves some trainable params
        without gradients (empty batch, skipped classification branch):
        without it DDP's backward all-reduce hangs/aborts. A no-op on the
        loss value. ``loss=None`` returns the bare zero-connected scalar.
        """
        if loss is None:
            loss = torch.zeros((), device=next(self.parameters()).device)
        extra = torch.zeros((), device=loss.device)
        for p in self.parameters():
            if p.requires_grad:
                extra = extra + 0.0 * p.float().sum()
        return loss + extra

    def on_save(self, ckpt_subdir: Path, accelerator: Accelerator) -> None:
        """Optional sidecar checkpoint hook.

        Called by the trainer after ``accelerator.save_state(...)`` on
        rank 0 only. The default writes the ``pool_head.pt`` sidecar for
        SigLIP-style backbones when the task owns an ``adapter`` — with any
        PEFT LoRA layers (``map_head="lora_mlp"``) merged into plain weights
        and keys flattened to the vanilla head's naming, so downstream
        ``head.load_state_dict(torch.load(...))`` consumers work for every
        ``map_head`` mode. Backbones without a pool head (or tasks without
        an adapter) skip the sidecar.
        """
        adapter = getattr(self, "adapter", None)
        if adapter is None:
            return None
        raw = accelerator.unwrap_model(adapter)
        pool_head = raw.vlm.pooling_head()
        if pool_head is None:
            return None
        from finetune.adapters import merged_plain_state_dict

        torch.save(merged_plain_state_dict(pool_head), str(ckpt_subdir / "pool_head.pt"))
        return None

    @classmethod
    def build_dataloaders(
        cls,
        cfg: DictConfig,
        adapter: Any,
        *,
        worker_init_fn=None,
        generator=None,
    ) -> tuple[DataLoader, DataLoader]:
        """Build the (train, val) dataloaders this task expects.

        Default = the classification recipe: factory ``get_dataset`` for
        train (with train transforms) and the ``cfg.data.val_split`` for
        val (with eval transforms), using the default
        ``collate_image_label``. Tasks with task-specific data needs
        (open-world contrastive batches, region batches, etc.) override
        this and may pass custom collates or factory kwargs.

        ``worker_init_fn`` / ``generator`` come from :mod:`finetune.repro`
        and propagate the seeding scheme into the loaders.
        """
        # Imported lazily to keep the task-base module dependency-free.
        from datasets.factory import get_dataset
        from datasets.transforms import build_transform
        from datasets.utils import make_dataloader

        proc = adapter.vlm.processor
        train_tf = build_transform(proc, train=True)
        eval_tf = build_transform(proc, train=False)

        train_set = get_dataset(cfg, split="train", transform=train_tf)
        val_split = cfg.data.get("val_split", "test")
        val_set = get_dataset(cfg, split=val_split, transform=eval_tf)

        train_loader = make_dataloader(
            train_set,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=True,
            worker_init_fn=worker_init_fn,
            generator=generator,
        )
        val_loader = make_dataloader(
            val_set,
            batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=False,
            worker_init_fn=worker_init_fn,
        )
        return train_loader, val_loader
