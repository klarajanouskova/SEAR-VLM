"""HierarchyCrops — a composition wrapper for hierarchy/calibration finetuning.

Wraps any :class:`~datasets.base_dataset.BaseDataset` that has an
``objects_parts_structured`` annotation source attached (so each item's
``meta["annotation"]`` is a typed
:class:`~datasets.api_schema.objects_parts_structured.types.ImageAnnotation`)
and turns every image into a *hierarchy sample*: the global image + caption
plus up to ``n_crops`` region crops, each with hierarchy-augmented local
captions (see :mod:`datasets.hierarchy_crops.sample`).

It is **source-agnostic** — VisualGenome, an annotated ImageNet split, ilias,
etc. — because it only consumes the base dataset's per-item annotation, never
its gather logic. The factory builds the base with ``transform=None`` (crops
need raw pixels) and hands the user transform to this wrapper, which applies it
to the global image and to every crop.

``__getitem__`` keeps the repo-wide ``(img, label, meta)`` contract so the
shared smoke test and any image-level tooling keep working:

* ``img``   — the transformed **global** image.
* ``label`` — the base dataset's label (often ``None`` for caption datasets).
* ``meta``  — the base meta (``image_path``, ``image_name``, ``annotation``,
  …) plus ``global_caption``, ``scene_context`` and ``crops`` (a list of crop
  dicts whose ``image`` is the transformed crop). The training collator reads
  ``meta["crops"]``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from torch.utils.data import Dataset

from datasets.api_schema.objects_parts_structured.types import ImageAnnotation
from datasets.base_dataset import BaseDataset
from datasets.hierarchy_crops.sample import HierarchyConfig, build_sample

logger = logging.getLogger(__name__)


def _load_global_caption_override(path: str | None) -> dict[str, str] | None:
    """Load a caption_rewrite JSONL into ``{annotation_key: rewritten_caption}``.

    Returns ``None`` when ``path`` is falsy (override disabled). Records with an
    empty ``rewritten_caption`` are skipped so the original image_summary is kept
    for them. Fails fast if the file is missing.
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"global_caption_override file not found: {p}")
    mapping: dict[str, str] = {}
    with p.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key, cap = rec.get("annotation_key"), rec.get("rewritten_caption")
            if key and cap:
                mapping[key] = cap
    logger.info("HierarchyCrops: loaded %d global-caption overrides from %s",
                len(mapping), p)
    return mapping


class HierarchyCrops(Dataset):
    """Wrap a ``BaseDataset`` so each item becomes a hierarchy-crops sample.

    Args:
        base:      An already-constructed ``BaseDataset`` built with
                   ``transform=None`` and an ``objects_parts_structured``
                   annotation source.
        config:    :class:`HierarchyConfig` controlling crop selection, box
                   expansion, and caption augmentation.
        transform: Optional torchvision transform applied to the global image
                   and every crop (the wrapper owns the model input size).
    """

    def __init__(
        self,
        base: BaseDataset,
        config: HierarchyConfig,
        transform=None,
    ):
        if base.transform is not None:
            raise ValueError(
                "HierarchyCrops needs the base dataset built with transform=None "
                "(crops are taken from raw pixels); the transform belongs to "
                "HierarchyCrops."
            )
        if base._api_annotations is None:
            raise ValueError(
                "HierarchyCrops requires the base dataset to have an "
                "objects_parts_structured annotation source; got none."
            )
        self.base = base
        self.config = config
        self.transform = transform
        self._global_override = _load_global_caption_override(
            config.global_caption_override
        )
        if self._global_override is not None:
            # An override file whose keys match nothing in this dataset would
            # silently train on the original captions — the exact "silent
            # fallback" the override is supposed to replace. Fail fast.
            hits = sum(
                1 for p in base.paths
                if base._annotation_key(p) in self._global_override
            )
            if hits == 0:
                raise ValueError(
                    f"global_caption_override={config.global_caption_override!r} "
                    f"matched 0 of {len(base.paths)} images in {base.name}; check "
                    "that the override keys use the same <shard>/<stem> scheme as "
                    "the dataset's annotation keys."
                )
            logger.info(
                "HierarchyCrops: global-caption override covers %d/%d images.",
                hits, len(base.paths),
            )

    # ----- delegate the BaseDataset invariants so shared tooling works -----
    @property
    def paths(self):
        return self.base.paths

    @property
    def labels(self):
        return self.base.labels

    @property
    def _sample_meta(self):
        return self.base._sample_meta

    @property
    def name(self) -> str:
        return f"HierarchyCrops({self.base.name})"

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        img, label, meta = self.base[idx]   # base.transform is None → img is PIL
        ann = meta.get("annotation")
        if isinstance(ann, ImageAnnotation):
            sample = build_sample(img, ann, self.config, meta.get("refinement"))
        else:
            # No annotation for this image: emit an empty-crops sample rather
            # than crash, keeping the global pair usable.
            sample = {"global_caption": None, "scene_context": None, "crops": []}

        if self.transform is not None:
            for crop in sample["crops"]:
                crop["image"] = self.transform(crop["image"])
            img = self.transform(img)

        global_caption = sample["global_caption"]
        if self._global_override is not None:
            key = self.base._annotation_key(meta["image_path"])
            override = self._global_override.get(key)
            if override:
                global_caption = override

        # Spread into a new dict rather than mutating the base's returned meta,
        # so HierarchyCrops doesn't depend on BaseDataset handing back a fresh
        # dict each call (and never leaks crops/caption into a shared object).
        meta = {
            **meta,
            "global_caption": global_caption,
            "scene_context": sample["scene_context"],
            "crops": sample["crops"],
        }
        return img, label, meta
