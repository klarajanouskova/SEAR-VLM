"""
Dataset utilities.

Dataset construction lives in :mod:`datasets.factory` (``get_dataset``) — the
single registry-backed entry point.  This module only holds DataLoader-side
helpers used by the finetuning pipeline.
"""
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset


def collate_image_label(batch):
    """Collate ``(image, label, meta)`` tuples into a dict.

    BaseDataset.__getitem__ returns ``(img_tensor, label, meta_dict)``.
    The trainer wants ``{"pixel_values", "label"}``; we drop ``meta`` (paths,
    sizes) since it isn't tensor-friendly and isn't used during training.

    This collate is for *classification* datasets with integer labels
    (ImageNet1k, SACoGold).  Caption/VQA-style datasets (CocoCaptions, VQAv2,
    AOKVQA, DataComp, LaionMini, CC3M, VisualGenome) return ``label=None`` and
    need a custom ``collate_fn`` — passing them here raises a clear error
    rather than producing a cryptic tensor-construction failure.
    """
    labels = [item[1] for item in batch]
    if any(label is None for label in labels):
        raise ValueError(
            "collate_image_label expects integer class labels, but the batch "
            "contains None. Caption/VQA-style datasets have no class labels — "
            "pass a custom collate_fn to make_dataloader for those."
        )
    pixel_values = torch.stack([item[0] for item in batch], dim=0)
    return {
        "pixel_values": pixel_values,
        "label": torch.tensor(labels, dtype=torch.long),
    }


def collate_image_multihot(num_classes: int) -> Callable:
    """Collate factory for *multilabel* datasets whose label is a list of
    class indices (ImageNet1k ``test_reimagenet``, CocoInstances) — or a
    plain int, treated as a single-positive row (lets single-label datasets
    run multilabel diagnostics, e.g. the ImageNet top-score baseline).

    Returns a collate producing ``{"pixel_values": (B,3,H,W),
    "label_multihot": (B, num_classes) bool}`` where each row's set bits are
    the sample's labels. An empty label list yields an all-zero row (e.g.
    ReImageNet category-N images). Out-of-range indices are rejected — a
    negative index would silently wrap to the last class.
    """

    def collate(batch):
        pixel_values = torch.stack([item[0] for item in batch], dim=0)
        multihot = torch.zeros((len(batch), num_classes), dtype=torch.bool)
        for i, item in enumerate(batch):
            labels = item[1]
            if labels is None:
                raise ValueError(
                    "collate_image_multihot expects int or list-of-int labels, "
                    "got None — this dataset has no class labels."
                )
            if isinstance(labels, int):
                labels = [labels]
            if len(labels):
                idx = torch.tensor(list(labels), dtype=torch.long)
                if bool((idx < 0).any()) or bool((idx >= num_classes).any()):
                    raise ValueError(
                        f"label index out of range [0, {num_classes}): {sorted(labels)}"
                    )
                multihot[i, idx] = True
        return {"pixel_values": pixel_values, "label_multihot": multihot}

    return collate


def make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    persistent_workers: bool | None = None,
    collate_fn: Callable | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Build a plain ``DataLoader``.

    Distribution is handled by ``Accelerator.prepare(dataloader)`` — it wraps
    the loader with a ``DistributedSampler`` automatically. So we always pass
    ``shuffle=True/False`` directly here; do *not* pre-wire a sampler.

    ``persistent_workers`` defaults to True when ``num_workers > 0`` to avoid
    re-spawning workers each epoch.

    ``worker_init_fn`` and ``generator`` are optional reproducibility hooks
    used by the finetune pipeline (see :mod:`finetune.repro`). Defaults
    preserve the previous behaviour so non-finetune callers are unaffected.
    """
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn or collate_image_label,
        worker_init_fn=worker_init_fn,
        generator=generator,
    )
