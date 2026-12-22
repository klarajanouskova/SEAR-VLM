"""In-batch image↔text contrastive task.

Pool-head finetuning with open-world API annotation supervision: the
attention-pooling head and a learnable logit_scale/bias are trained;
the image encoder and text tower stay frozen. The training step pulls
the per-image text label from each sample's ``meta["annotation"].label``
(a :class:`~datasets.api_schema.classify_ow.ClassifyOwAnnotation`), encodes
it with the frozen text tower, and applies SigLIP's sigmoid BCE on the
``(B, B)`` similarity matrix with identity-matrix targets.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from finetune.adapters import apply_strategy
from finetune.evaluator import inbatch_retrieval
from finetune.heads.contrastive_scaler import ContrastiveScaler
from finetune.losses import build_loss
from finetune.tasks.base import TrainingTask

if TYPE_CHECKING:
    from models.finetune_adapter import FinetuneAdapter


class InBatchContrastiveTask(TrainingTask):
    """Image ↔ open-world-text contrastive training.

    Submodules registered as children: ``adapter`` (frozen backbone with
    trainable pool head) and ``scaler`` (learnable logit_scale/bias). The
    loss is also registered as a child for state-dict completeness.
    """

    monitor = "val/loss"
    monitor_mode = "min"

    def __init__(
        self,
        adapter: "FinetuneAdapter",
        scaler: ContrastiveScaler,
        loss_fn: nn.Module,
    ):
        super().__init__()
        self.adapter = adapter
        self.scaler = scaler
        self.loss_fn = loss_fn

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter: "FinetuneAdapter") -> "InBatchContrastiveTask":
        """Build scaler + loss + apply adapter strategy.

        The strategy (typically ``pool_head``) is applied *after* the
        scaler is initialised from the backbone's calibration so the
        live ``logit_scale`` / ``logit_bias`` are still readable.
        """
        init_scale, init_bias = adapter.vlm.logit_calibration()
        scaler = ContrastiveScaler(init_scale, init_bias)
        loss_fn = build_loss(cfg.loss.name, **cfg.loss.get("kwargs", {}))
        apply_strategy(adapter, cfg.adapter.name, **cfg.adapter.get("kwargs", {}))
        return cls(adapter=adapter, scaler=scaler, loss_fn=loss_fn)

    # ------------------------------------------------------------------
    # Train / eval entry points
    # ------------------------------------------------------------------

    def forward(self, batch: dict) -> torch.Tensor:
        img_features = self._encode_image(batch)
        txt_features = self._encode_text(batch)
        logits = self.scaler(img_features, txt_features)
        return self.loss_fn(logits)

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        # accelerator.autocast() is the same wrap the classification task
        # uses — submodules (adapter, scaler) are children of self.task,
        # so Accelerate's bf16 autocast on the prepared top-level forward
        # doesn't reach them when we call them directly here.
        with accelerator.autocast():
            return inbatch_retrieval(
                encode_image=self._encode_image,
                encode_text=self._encode_text,
                scaler=self.scaler,
                loss_fn=self.loss_fn,
                dataloader=loader,
                accelerator=accelerator,
            )

    # ``pool_head.pt`` sidecar: inherited from TrainingTask.on_save (shared
    # LoRA-merging implementation).

    # ------------------------------------------------------------------
    # Forward subroutines (also reused by `evaluate`)
    # ------------------------------------------------------------------

    def _encode_image(self, batch: dict) -> torch.Tensor:
        """Image-feature path. Goes through the adapter so gradient flows
        (and DDP wraps it via ``forward`` when called as ``task(batch)``)."""
        return self.adapter(batch["pixel_values"])

    def _encode_text(self, batch: dict) -> torch.Tensor:
        """Text-feature path — frozen by default, grad-enabled when trained.

        With a frozen text tower (the default), ``frozen_text_features`` is
        ``@torch.no_grad`` and there's no DDP-wrapping concern — a plain
        method call on the adapter submodule. When the adapter strategy
        unfroze text params (``apply_lora(text_num_last_layers=...)``), the
        grad-enabled ``text_features`` path is used; it runs inside the
        task's ``forward``, so DDP-prepared runs still see those params. The
        flag is re-read per call (a cheap requires_grad scan) so it always
        reflects the strategy actually applied.
        """
        if self.adapter.text_tower_trainable:
            return self.adapter.text_features(batch["text_labels"])
        return self.adapter.frozen_text_features(batch["text_labels"])

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    @classmethod
    def build_dataloaders(
        cls,
        cfg: DictConfig,
        adapter: "FinetuneAdapter",
        *,
        worker_init_fn=None,
        generator=None,
    ) -> tuple[DataLoader, DataLoader]:
        """Train + val loaders for the open-world classify_ow recipe.

        Both splits go through ``datasets.factory.get_dataset`` (so the
        project's single dataset entry point is honoured); train and val
        point at different annotation roots via the
        ``api_annotations_root`` kwarg, so the user only needs one data
        config block. The eval loader uses ``drop_last=True`` so the
        gathered-global retrieval metric is not corrupted by
        ``DistributedSampler`` duplicate padding.
        """
        from datasets.factory import get_dataset
        from datasets.transforms import build_transform
        from datasets.utils import make_dataloader

        proc = adapter.vlm.processor
        train_tf = build_transform(proc, train=True)
        eval_tf = build_transform(proc, train=False)

        # Annotation-root subdirectories under cfg.path.data. Two are
        # required (train and val) because classify_ow keeps train and
        # val annotations in different directories.
        from pathlib import Path as _Path
        data_root = _Path(cfg.path.data)
        train_annot = data_root / cfg.data.train_annot_subdir
        val_annot = data_root / cfg.data.val_annot_subdir

        train_set = get_dataset(
            cfg,
            split=cfg.data.get("train_split", "train"),
            transform=train_tf,
            api_annotations_root=str(train_annot),
            api_annotations_required=True,
        )
        val_set = get_dataset(
            cfg,
            split=cfg.data.get("val_split", "test"),
            transform=eval_tf,
            api_annotations_root=str(val_annot),
            api_annotations_required=True,
        )

        train_loader = make_dataloader(
            train_set,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=True,
            collate_fn=collate_classify_ow,
            worker_init_fn=worker_init_fn,
            generator=generator,
        )
        val_loader = make_dataloader(
            val_set,
            batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(cfg.data.get("num_workers", 4)),
            # drop_last=True is required for DDP-correct in-batch retrieval:
            # DistributedSampler pads the last batch with duplicate samples,
            # which would distort the global retrieval matrix.
            drop_last=True,
            collate_fn=collate_classify_ow,
            worker_init_fn=worker_init_fn,
        )
        return train_loader, val_loader


# ---------------------------------------------------------------------------
# Collate (top-level so it pickles cleanly to DataLoader workers)
# ---------------------------------------------------------------------------

def collate_classify_ow(batch):
    """Collate ``BaseDataset.__getitem__`` tuples for the classify_ow task.

    Each sample is ``(img, int_label, meta)`` where ``meta["annotation"]``
    is a :class:`~datasets.api_schema.classify_ow.ClassifyOwAnnotation`
    (the open-world text label). We drop the integer ImageNet label and
    extract the text label.
    """
    pixel_values = torch.stack([b[0] for b in batch])
    text_labels: list[str] = []
    for _img, _label, meta in batch:
        ann = meta.get("annotation") if isinstance(meta, dict) else None
        if ann is None:
            raise ValueError(
                "collate_classify_ow received a sample with no annotation. "
                "Set api_annotations_only_annotated=true in the data config."
            )
        text_labels.append(ann.label)
    return {"pixel_values": pixel_values, "text_labels": text_labels}
