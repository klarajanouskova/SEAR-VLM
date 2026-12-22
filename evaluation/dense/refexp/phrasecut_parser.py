"""Direct parser for the PhraseCut annotation release (VG images + phrase masks).

Files under ``<data root>/PhraseCut`` (from ChenyunWu/PhraseCutDataset's
``download_dataset.py`` Google-Drive links; only the *evaluation* splits are
downloaded — see ``docs/datasets.md``):

- ``refer_{val,test}.json`` — list of *tasks*; each task is one phrase-region
  pair: ``task_id`` (``"<image_id>__<ann_id>"``), ``image_id``, ``phrase``,
  ``phrase_structure``, ``Polygons`` (list per *instance* of a list of rings,
  each ring a list of ``[x, y]`` pixel points), ``instance_boxes`` (pixel
  ``xywh`` per instance).
- ``image_data_split3000_100_slic.json`` — VG image info (width/height/split).

Images are Visual Genome; :func:`resolve_vg_image_path` maps an id onto the
existing ``visual_genome/images/{VG_100K,VG_100K_2}`` tree (no re-download).
Verified 2026-07-07: all 2,871 val + 2,545 test image ids resolve.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as coco_mask

PHRASECUT_SPLITS = frozenset({"train", "val", "test", "miniv"})

_VG_SUBDIRS = ("VG_100K", "VG_100K_2")


def load_phrasecut_tasks(root: Path, split: str) -> list[dict[str, Any]]:
    """Load one split's task list (``refer_<split>.json``), fail-fast."""
    if split not in PHRASECUT_SPLITS:
        raise ValueError(f"PhraseCut: unknown split {split!r}; allowed: {sorted(PHRASECUT_SPLITS)}")
    path = root / f"refer_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"PhraseCut annotation file not found: {path} — only val/test are "
            "downloaded by default (train deliberately deferred; see "
            "docs/datasets.md)."
        )
    with open(path) as f:
        return json.load(f)


def load_image_info(root: Path) -> dict[int, dict[str, Any]]:
    """VG image info keyed by image id (width/height/split per image)."""
    path = root / "image_data_split3000_100_slic.json"
    if not path.is_file():
        raise FileNotFoundError(f"PhraseCut image-info file not found: {path}")
    with open(path) as f:
        return {int(e["image_id"]): e for e in json.load(f)}


def resolve_vg_image_path(image_id: int, vg_images_root: Path) -> Path:
    """Map a VG image id onto the existing VG_100K / VG_100K_2 tree (fail-fast)."""
    for sub in _VG_SUBDIRS:
        p = vg_images_root / sub / f"{image_id}.jpg"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"VG image id {image_id} not found under {vg_images_root} ({'/'.join(_VG_SUBDIRS)})."
    )


def rasterize_task_polygons(polygons: list, height: int, width: int) -> np.ndarray | None:
    """Union boolean mask of one task's ``Polygons`` (all instances, all rings).

    PhraseCut stores ``list[instance] -> list[ring] -> list[[x, y]]`` float
    points; COCO RLE wants flat ``[x1, y1, x2, y2, ...]`` rings. Degenerate
    rings (< 3 points) are skipped — ``pycocotools`` cannot triangulate them.
    Returns ``None`` when nothing rasterizes (caller falls back to boxes).
    """
    flat_rings: list[list[float]] = []
    for instance in polygons:
        for ring in instance:
            if len(ring) < 3:
                continue
            flat_rings.append([float(v) for pt in ring for v in pt])
    if not flat_rings:
        return None
    rles = coco_mask.frPyObjects(flat_rings, height, width)
    return coco_mask.decode(coco_mask.merge(rles)).astype(bool)


def union_box_xywh(instance_boxes: list[list[float]]) -> tuple[float, float, float, float]:
    """Pixel ``xywh`` hull of a task's instance boxes (its box-level region)."""
    if not instance_boxes:
        raise ValueError("PhraseCut task with no instance_boxes")
    x0 = min(b[0] for b in instance_boxes)
    y0 = min(b[1] for b in instance_boxes)
    x1 = max(b[0] + b[2] for b in instance_boxes)
    y1 = max(b[1] + b[3] for b in instance_boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def eval_split_image_ids(root: Path, splits: tuple[str, ...] = ("val", "test")) -> set[int]:
    """All VG image ids of the given PhraseCut splits (contamination-check unit)."""
    ids: set[int] = set()
    for split in splits:
        ids |= {int(t["image_id"]) for t in load_phrasecut_tasks(root, split)}
    return ids
