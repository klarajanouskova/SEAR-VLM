"""COCO instance-category multilabel dataset.

Image-level multilabel view of COCO's ``instances_{split}{year}.json``: each
image's label is the sorted list of contiguous category indices (0..79 in
category-id order) of the instance categories present in it. Images with no
instance annotation are skipped — they carry no supervision for image-level
multilabel classification.

The class vocabulary is exposed as ``class_names`` (contiguous-index order),
matching the label indices; ``n_classes`` is its length.
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets.base_dataset import BaseDataset


class CocoInstances(BaseDataset):
    def __init__(self, *, year: int = 2017, **base_kwargs):
        """
        Args:
            year: annotation/image year (e.g. ``2017``).
            base_kwargs: see BaseDataset. ``split`` is ``train`` or ``val``.
        """
        self.year = int(year)
        if base_kwargs.get("split") not in ("train", "val"):
            raise ValueError(
                f"CocoInstances split must be 'train' or 'val'; got "
                f"{base_kwargs.get('split')!r}."
            )
        super().__init__(**base_kwargs)

    def _gather_samples(self):
        ann_path = (
            Path(self.root) / "annotations" / f"instances_{self.split}{self.year}.json"
        )
        if not ann_path.is_file():
            raise FileNotFoundError(f"COCO instances file not found: {ann_path}")
        images_dir = Path(self.root) / f"{self.split}{self.year}"

        with open(ann_path) as f:
            coco = json.load(f)

        categories = sorted(coco["categories"], key=lambda c: c["id"])
        self.class_names: list[str] = [c["name"] for c in categories]
        self.n_classes = len(self.class_names)
        cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}

        labels_by_image: dict[int, set[int]] = {}
        for ann in coco.get("annotations", []):
            labels_by_image.setdefault(ann["image_id"], set()).add(
                cat_id_to_idx[ann["category_id"]]
            )

        samples = []
        for entry in sorted(coco["images"], key=lambda e: e["id"]):
            present = labels_by_image.get(entry["id"])
            if not present:
                continue
            samples.append(
                (
                    str(images_dir / entry["file_name"]),
                    sorted(present),
                    {"image_id": entry["id"]},
                )
            )
        if not samples:
            raise ValueError(f"No annotated images found in {ann_path}")
        return samples

    def _get_metadata(self, img_path, img_size, label):
        meta = super()._get_metadata(img_path, img_size, label)
        labels = label if isinstance(label, list) else [label]
        meta["class_name"] = " / ".join(self.class_names[l] for l in labels)
        return meta
