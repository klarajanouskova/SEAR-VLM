"""COCO *instances* view: per-image GT geometry over the 80 categories.

Registered in ``datasets.factory`` as ``("coco", "instances")``. See
:mod:`datasets.instances` for the shared sample shapes and conventions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets.instances import (
    EvalSample,
    GTInstance,
    LazyMaskGTInstance,
    take_subset,
)


def load_coco_instances(
    root: Path,
    *,
    split: str = "val",
    year: int = 2017,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
) -> tuple[list[EvalSample], list[str]]:
    """Load COCO instance annotations.

    Returns ``(samples, category_names)`` where ``category_names`` is the full
    80-class vocabulary (used as the candidate set for recognition / multilabel).

    Args:
        root: ``<cfg.path.data>/COCO``.
        split: ``"val"`` or ``"train"``.
        year: dataset year (``2017``).
        limit / seed: deterministic subset (only images with instances kept).
        load_masks: decode polygon/RLE masks.
    """
    ann_path = root / "annotations" / f"instances_{split}{year}.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO instances file not found: {ann_path}")
    images_dir = root / f"{split}{year}"

    with open(ann_path) as f:
        coco: dict[str, Any] = json.load(f)

    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    category_names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    images_by_id = {e["id"]: e for e in coco["images"]}

    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    annotated_ids = [iid for iid in images_by_id if anns_by_image.get(iid)]
    chosen_ids = take_subset(sorted(annotated_ids), limit, seed)

    samples: list[EvalSample] = []
    for iid in chosen_ids:
        entry = images_by_id[iid]
        w, h = int(entry["width"]), int(entry["height"])
        instances: list[GTInstance] = []
        for ann in anns_by_image[iid]:
            x, y, bw, bh = ann["bbox"]  # pixel xywh
            box = (x / w, y / h, bw / w, bh / h)
            iscrowd = bool(ann.get("iscrowd", 0))
            if load_masks:
                # LAZY: hold the compressed polygon/RLE, decode on access — see
                # LazyMaskGTInstance (decoding a whole split up front is what
                # OOM-killed the mask-heavy shards).
                instances.append(LazyMaskGTInstance(
                    label=cat_name[ann["category_id"]], box_xywh_norm=box,
                    segmentation=ann.get("segmentation"), height=h, width=w,
                    image_id=iid, iscrowd=iscrowd,
                ))
            else:
                instances.append(GTInstance(
                    label=cat_name[ann["category_id"]], box_xywh_norm=box,
                    mask=None, iscrowd=iscrowd,
                ))
        samples.append(
            EvalSample(
                image_id=iid,
                image_path=str(images_dir / entry["file_name"]),
                width=w,
                height=h,
                instances=instances,
            )
        )
    return samples, category_names
