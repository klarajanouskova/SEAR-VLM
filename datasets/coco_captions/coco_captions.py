"""COCO Captions (2017) dataset loader.

Layout under ``root`` (the standard COCO 2017 directory tree)::

    <root>/annotations/captions_{split}{year}.json
    <root>/{split}{year}/{image_id:012d}.jpg

One record per image is returned. All captions for that image (~5 per image
on train/val) are bundled as a list of strings in ``meta["captions"]``.

Splits
------
======== ============= ============= ====================
Split    Images        Captions      Image dir
======== ============= ============= ====================
train    118 287       591 753       train2017
val        5 000        25 014       val2017
======== ============= ============= ====================

The official test split has no released captions, so it is not exposed here.

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``    — PIL Image (RGB), transform applied if supplied
* ``label``  — always ``None``; COCO Captions has no class taxonomy
* ``meta``   — dict with keys:
    image_path, image_name, class_name (always None),
    image_id (int), split (str), year (int),
    captions (list[str])      — all captions for this image
    caption_ids (list[int])   — matching caption IDs

API annotations
---------------
API annotations are keyed by the image filename stem
(``f"{image_id:012d}"``), so the default ``BaseDataset._annotation_key``
already works.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from datasets.base_dataset import BaseDataset

_VALID_SPLITS = ("train", "val")


class CocoCaptions(BaseDataset):
    """COCO Captions dataset loader.

    Args:
        root:   Directory containing ``annotations/`` and the
                ``{split}{year}/`` image folders (typically
                ``<data_root>/COCO``).
        split:  ``"train"`` or ``"val"``.
        year:   Annotation/image year. Default ``2017``.
    """

    def __init__(
        self,
        root: str,
        split: str = "val",
        transform=None,
        year: int = 2017,
        **kwargs,
    ):
        if split not in _VALID_SPLITS:
            raise ValueError(
                f"Unknown COCO Captions split {split!r}. "
                f"Expected one of {_VALID_SPLITS}."
            )
        self.year = year
        super().__init__(root=root, split=split, transform=transform, **kwargs)

    def _gather_samples(self) -> list[tuple[str, None, dict]]:
        root = Path(self.root)
        split_tag = f"{self.split}{self.year}"

        ann_file = root / "annotations" / f"captions_{split_tag}.json"
        if not ann_file.is_file():
            raise FileNotFoundError(
                f"COCO Captions annotation file not found: {ann_file}"
            )
        img_dir = root / split_tag
        if not img_dir.is_dir():
            raise FileNotFoundError(
                f"COCO Captions image directory not found: {img_dir}"
            )

        with ann_file.open() as f:
            data = json.load(f)

        image_entries = {entry["id"]: entry for entry in data["images"]}

        captions_by_id: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for ann in data["annotations"]:
            captions_by_id[ann["image_id"]].append((ann["id"], ann["caption"]))

        samples: list[tuple[str, None, dict]] = []
        for image_id in sorted(image_entries):
            entry = image_entries[image_id]
            img_path = img_dir / entry["file_name"]
            anns = sorted(captions_by_id.get(image_id, []), key=lambda t: t[0])
            meta = {
                "image_id": image_id,
                "split": self.split,
                "year": self.year,
                "captions": [cap for _, cap in anns],
                "caption_ids": [cid for cid, _ in anns],
            }
            samples.append((str(img_path), None, meta))

        return samples
