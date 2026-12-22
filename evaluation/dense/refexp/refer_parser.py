"""Direct parser for the cleaned ``refer`` annotation releases (RefCOCO/+/g).

Each dataset directory (``<data root>/RefCOCO/<variant>/``) holds the two files
from the original UNC ``refer`` zips:

- ``refs(<split_by>).p`` — a pickled list of *references*; each ref carries
  ``ref_id / ann_id / image_id / category_id / split`` and its ``sentences``
  (list of ``{"sent": str, ...}``).
- ``instances.json`` — a COCO-format instance file over the 2014-train images
  (all annotated object boxes + polygon masks; the REC candidate pool).

We parse both directly with ``pickle`` + ``json`` — deliberately **no**
dependency on the py2-era ``refer`` API package. Split conventions:

- RefCOCO / RefCOCO+: ``split_by="unc"`` → splits ``train / val / testA
  (people) / testB (non-people)``.
- RefCOCOg: ``split_by="umd"`` → splits ``train / val / test``. The Google
  split (``refs(google).p``) is NOT used — its val images leak into train and
  published numbers are not comparable.

Images: the referenced COCO-2014-train files are served from the existing
2017 layout (2014-train ⊂ 2017-train, same ids: ``COCO_train2014_%012d.jpg``
↔ ``train2017/%012d.jpg``); :func:`resolve_coco_image_path` checks ``val2017``
as a fallback and fails fast when an id resolves nowhere. Verified empirically
2026-07-07: all 45,344 distinct image ids across all splits of all three
datasets resolve to ``train2017`` (0 needed the ``val2017`` fallback).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

# variant -> (refs pickle split_by, allowed eval splits)
REFEXP_VARIANTS: dict[str, tuple[str, frozenset[str]]] = {
    "refcoco": ("unc", frozenset({"train", "val", "testA", "testB"})),
    "refcoco+": ("unc", frozenset({"train", "val", "testA", "testB"})),
    "refcocog": ("umd", frozenset({"train", "val", "test"})),
}


def load_refs(dataset_dir: Path, variant: str) -> list[dict[str, Any]]:
    """Load the reference list of one variant (``refs(unc).p`` / ``refs(umd).p``)."""
    if variant not in REFEXP_VARIANTS:
        raise ValueError(f"unknown refexp variant {variant!r}; known: {sorted(REFEXP_VARIANTS)}")
    split_by = REFEXP_VARIANTS[variant][0]
    refs_path = dataset_dir / f"refs({split_by}).p"
    if not refs_path.is_file():
        raise FileNotFoundError(
            f"refs pickle not found: {refs_path} — download the cleaned refer "
            f"annotation zip for {variant!r} (see docs/datasets.md)."
        )
    with open(refs_path, "rb") as f:
        return pickle.load(f)


def load_instances(dataset_dir: Path) -> dict[str, Any]:
    """Load ``instances.json`` → indices used by the loaders.

    Returns a dict with:
    - ``anns_by_id``:    ann_id → annotation dict,
    - ``anns_by_image``: image_id → [annotation dicts] (file order),
    - ``images_by_id``:  image_id → image entry (width/height/file_name),
    - ``cat_name``:      category_id → category name.
    """
    inst_path = dataset_dir / "instances.json"
    if not inst_path.is_file():
        raise FileNotFoundError(f"instances.json not found: {inst_path}")
    with open(inst_path) as f:
        coco = json.load(f)
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return {
        "anns_by_id": {a["id"]: a for a in coco["annotations"]},
        "anns_by_image": anns_by_image,
        "images_by_id": {e["id"]: e for e in coco["images"]},
        "cat_name": {c["id"]: c["name"] for c in coco["categories"]},
    }


def refs_of_split(refs: list[dict], split: str, variant: str) -> list[dict]:
    """Filter refs to one split, validating the split name for the variant."""
    allowed = REFEXP_VARIANTS[variant][1]
    if split not in allowed:
        raise ValueError(
            f"{variant}: unknown split {split!r}; allowed: {sorted(allowed)} "
            f"(RefCOCOg uses the UMD split — val/test only)."
        )
    return [r for r in refs if r["split"] == split]


def eval_split_image_ids(root: Path, variant: str) -> set[int]:
    """All COCO image ids of the variant's *evaluation* splits (everything
    except ``train``) — the contamination-check unit."""
    refs = load_refs(root / variant, variant)
    return {r["image_id"] for r in refs if r["split"] != "train"}


def resolve_coco_image_path(image_id: int, coco_root: Path) -> Path:
    """Map a COCO image id to the existing 2017-layout file (train, then val).

    The refer releases name files ``COCO_train2014_%012d.jpg``; the same image
    lives at ``train2017/%012d.jpg`` (2014-train ⊂ 2017-train). Fail-fast when
    the id resolves to no existing file.
    """
    for split_dir in ("train2017", "val2017"):
        p = coco_root / split_dir / f"{image_id:012d}.jpg"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"COCO image id {image_id} not found under {coco_root}/train2017 or val2017."
    )


def load_reclip_dets(dets_path: Path) -> dict[int, list[tuple[float, float, float, float]]]:
    """Load a ReCLIP-lineage MAttNet detection file → image_id → pixel xywh boxes.

    Format (matches ``allenai/reclip`` ``main.py``): a JSON dict mapping
    ``str(image_id)`` → list of ``[x, y, w, h]`` pixel boxes. Fails fast with
    the download instructions when the file has not been fetched yet.
    """
    if not dets_path.is_file():
        raise FileNotFoundError(
            f"MAttNet detection file not found: {dets_path} — download ReCLIP's "
            "proposal archive (reclip_data.tar.gz) and extract it so the "
            "<variant>_dets_dict.json files sit in <path.data>/RefCOCO/reclip_data/ "
            "(see docs/datasets.md for the download links)."
        )
    with open(dets_path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{dets_path}: expected a dict image_id -> [boxes], got {type(raw).__name__}")
    return {
        int(image_id): [tuple(float(v) for v in box) for box in boxes]
        for image_id, boxes in raw.items()
    }
