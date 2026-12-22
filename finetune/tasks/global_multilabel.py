"""Full-image multilabel contrastive task.

Aligns each whole image's **global embedding** to its full caption set — the API
global caption *and* every object caption — with a multi-positive sigmoid BCE
loss (SigLIP-style). Unlike :class:`CropContrastiveTask` (which encodes object
crops), crops are never encoded here; only their captions are used as the image's
labels. Identical caption strings across images are treated as positives
(soft-match), and the global caption is weighted higher than object captions.

Each batch image i is scored against every caption c in the batch:
``logit[i,c] = logit_scale * cos(img_i, txt_c) + logit_bias``. The target is
``target[i,c] = 1`` iff image i has a caption with the same string as c (its own
captions, plus shared labels across images). Loss is a column-weighted
``BCEWithLogits``; other images' captions are the in-batch negatives.

Validation reuses the whole-image ``val/mlc`` metric and the in1k zero-shot
monitor from :class:`CropContrastiveTask`.
"""
from __future__ import annotations

import logging
from functools import partial

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from datasets.hierarchy_crops.collate import is_skipped
from finetune.tasks.common import build_train_val_sets
from finetune.tasks.crop_contrastive import (
    CropContrastiveTask,
    _ns_val_dataset,
    _SkipBadImages,
)

logger = logging.getLogger(__name__)


def collate_global_multilabel(batch, transform) -> dict:
    """Collate ``HierarchyCrops`` items into full-image + caption-set batches.

    Per surviving image: the whole image plus its caption set — the global
    caption (``meta['global_caption']``) and the distinct per-object captions
    (``meta['crops'][i]['captions'][0]``). Crops are *not* encoded; only their
    captions are taken. Returns:

    ``pixel_values``    ``(B, 3, H, W)`` full images (transformed).
    ``texts``           ``list[str]`` length ``T`` — captions across the batch.
    ``text_image_idx``  ``(T,)`` long — which batch image each caption belongs to.
    ``text_is_global``  ``(T,)`` bool — caption is its image's global caption.
    """
    px, texts, text_image_idx, text_is_global = [], [], [], []
    slot = 0
    for global_img, _label, meta in batch:
        if not isinstance(meta, dict) or is_skipped(meta):
            continue
        gcap = (meta.get("global_caption") or "").strip()
        obj_caps = []
        for crop in (meta.get("crops") or []):
            caps = crop.get("captions") or []
            if caps:
                obj_caps.append(caps[0])
        obj_caps = list(dict.fromkeys(obj_caps))  # distinct, order-stable
        caps = ([(gcap, True)] if gcap else []) + [(c, False) for c in obj_caps]
        if not caps:
            continue
        px.append(transform(global_img))
        for cap, is_g in caps:
            texts.append(cap)
            text_image_idx.append(slot)
            text_is_global.append(is_g)
        slot += 1
    if not px:
        raise ValueError(
            "global_multilabel batch produced no image/caption pairs; check "
            "annotation coverage (global_caption / object captions)."
        )
    return {
        "pixel_values": torch.stack(px),
        "texts": texts,
        "text_image_idx": torch.tensor(text_image_idx, dtype=torch.long),
        "text_is_global": torch.tensor(text_is_global, dtype=torch.bool),
    }


class GlobalMultilabelContrastiveTask(CropContrastiveTask):
    """Full image ↔ {global caption ∪ object captions}, multi-positive BCE."""

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter) -> "GlobalMultilabelContrastiveTask":
        task = super().from_config(cfg, adapter)
        data_cfg = cfg.get("data", {}) or {}
        task._w_global = float(data_cfg.get("global_caption_weight", 2.0))
        task._w_obj = float(data_cfg.get("object_caption_weight", 1.0))
        return task

    def forward(self, batch: dict) -> torch.Tensor:
        img = self._encode_image({"pixel_values": batch["pixel_values"]})   # (B, D)
        txt = self._encode_text({"text_labels": batch["texts"]})            # (T, D)
        logits = self.scaler(img, txt).float()                              # (B, T)
        device = logits.device
        idx = batch["text_image_idx"].to(device)
        is_global = batch["text_is_global"].to(device)
        b = logits.shape[0]

        # Soft-match target: caption c is positive for image i iff image i has a
        # caption with the same string as c — covers each image's own captions
        # and shared labels across images (so a common "dog" is never a false
        # negative). Built via per-string ids.
        uniq: dict[str, int] = {}
        strid = torch.tensor(
            [uniq.setdefault(s, len(uniq)) for s in batch["texts"]],
            dtype=torch.long, device=device,
        )
        img_has = torch.zeros(b, len(uniq), dtype=torch.bool, device=device)
        img_has[idx, strid] = True
        target = img_has[:, strid].to(logits.dtype)                         # (B, T)

        # Column weights: emphasize the global-caption alignment over objects.
        col_w = torch.where(
            is_global,
            torch.tensor(self._w_global, device=device, dtype=logits.dtype),
            torch.tensor(self._w_obj, device=device, dtype=logits.dtype),
        )
        weight = col_w.unsqueeze(0).expand(b, -1)
        return F.binary_cross_entropy_with_logits(logits, target, weight=weight)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, accelerator) -> dict[str, float]:
        """Whole-image ``val/mlc`` (over the held-out val images) + in1k zero-shot.

        No crop/global in-batch retrieval — this task has no crop/global groups.
        """
        eval_cfg = self._cfg.get("eval", {}) or {}
        mlc_cfg = eval_cfg.get("val_metrics", {}) or {}
        cropval: dict[str, float] = {}
        if bool(mlc_cfg.get("enabled", True)):
            cropval.update(self._multilabel_scalars(loader, accelerator, mlc_cfg))
        metrics = _ns_val_dataset(cropval, self._val_name)
        metrics.update(self.in1k_metrics(accelerator, default_enabled=True))
        return metrics

    @classmethod
    def build_dataloaders(
        cls,
        cfg: DictConfig,
        adapter,
        *,
        worker_init_fn=None,
        generator=None,
    ) -> tuple[DataLoader, DataLoader]:
        """Image-level train/val loaders (batch_size counts whole images).

        Same ``HierarchyCrops`` datasets + held-out val split as the crop task
        (reuses ``build_train_val_sets``), but with the full-image multilabel collate.
        """
        from datasets.factory import get_dataset
        from datasets.transforms import build_transform
        from datasets.utils import make_dataloader

        proc = adapter.vlm.processor
        train_tf = build_transform(proc, train=True)
        eval_tf = build_transform(proc, train=False)

        def dataset_of(node):
            sub = OmegaConf.create({"data": node, "path": cfg.path})
            return _SkipBadImages(
                get_dataset(sub, split=node.get("split"), transform=None)
            )

        train_set, val_set = build_train_val_sets(cfg, dataset_of)

        train_loader = make_dataloader(
            train_set,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=True,
            collate_fn=partial(collate_global_multilabel, transform=train_tf),
            worker_init_fn=worker_init_fn,
            generator=generator,
        )
        val_loader = make_dataloader(
            val_set,
            batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=False,
            collate_fn=partial(collate_global_multilabel, transform=eval_tf),
        )
        return train_loader, val_loader
