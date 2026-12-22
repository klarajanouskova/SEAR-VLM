"""COCO caption retrieval samples: images + their captions.

Image-text retrieval is an IMAGE-LEVEL task — no regions — so it is the control
for the region finetunes: it answers "did teaching the pool head to isolate a
region cost the model its global image-text alignment?".

Returns the three things the task needs: the image paths, the flat caption list,
and the caption -> image index map (COCO gives ~5 captions per image).

SPLIT NOTE: this reads the ordinary COCO ``captions_{split}{year}.json``. With
``val`` / 2017 that is the 5,000-image val2017 set. It is NOT the Karpathy 5k test
split published COCO-retrieval numbers use, so treat these as internally
comparable (base vs finetune) rather than comparable to the literature.
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets.instances import take_subset


def load_coco_retrieval(
    root: Path, *, split: str = "val", year: int = 2017,
    limit: int = -1, seed: int = 0,
) -> tuple[list[str], list[str], list[int]]:
    """``(image_paths, captions, caption_to_image_index)``.

    Args:
        root: ``<cfg.path.data>/COCO``.
        split/year: which ``captions_{split}{year}.json`` to read.
        limit: keep at most this many IMAGES (``< 0`` = all); the deterministic
            subset is taken over sorted image ids, and captions follow their image.
        seed: subset seed.
    """
    ann = root / "annotations" / f"captions_{split}{year}.json"
    if not ann.is_file():
        raise FileNotFoundError(f"COCO caption annotations not found: {ann}")
    with open(ann) as f:
        blob = json.load(f)

    file_by_id = {int(im["id"]): im["file_name"] for im in blob["images"]}
    caps_by_id: dict[int, list[str]] = {}
    for a in blob.get("annotations", []):
        cap = str(a.get("caption", "")).strip()
        if cap:
            caps_by_id.setdefault(int(a["image_id"]), []).append(cap)

    # Only images that actually carry a caption; sorted for determinism.
    ids = take_subset(sorted(i for i in caps_by_id if i in file_by_id), limit, seed)

    images_dir = root / f"{split}{year}"
    image_paths, captions, cap2img = [], [], []
    for idx, iid in enumerate(ids):
        image_paths.append(str(images_dir / file_by_id[iid]))
        for cap in caps_by_id[iid]:
            captions.append(cap)
            cap2img.append(idx)
    return image_paths, captions, cap2img
