"""Build the shared COCO thing/stuff ground truth used by joint OVSeg."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from evaluation.dense.samples import decode_segmentation

IGNORE = 255
COCO_THING_CLASSES = 80
COCO_STUFF_CLASSES = 91


class CocoJointGroundTruth:
    """Decode COCO-Stuff sources into one 171-class thing/stuff label map.

    Stuff IDs 92..182 become joint IDs 80..170. COCO instance masks are
    painted over them as thing IDs 0..79, largest first so small instances
    remain visible. Derived maps are cached outside the read-only dataset tree.
    """

    def __init__(self, instances_path: Path, cache_root: Path):
        self.instances_path = Path(instances_path)
        self.cache_root = Path(cache_root)
        if not self.instances_path.is_file():
            raise FileNotFoundError(f"COCO instances file not found: {self.instances_path}")
        with self.instances_path.open() as handle:
            coco = json.load(handle)
        category_ids = sorted(int(category["id"]) for category in coco["categories"])
        if len(category_ids) != COCO_THING_CLASSES:
            raise ValueError(
                f"Expected {COCO_THING_CLASSES} COCO thing categories, "
                f"found {len(category_ids)} in {self.instances_path}"
            )
        self._thing_index = {
            category_id: index for index, category_id in enumerate(category_ids)
        }
        self._annotations: dict[int, list[dict]] = {}
        for annotation in coco["annotations"]:
            self._annotations.setdefault(int(annotation["image_id"]), []).append(annotation)

    def decode_joint(self, image_id: str, stuff_map_path: Path) -> np.ndarray:
        """Return ``(H,W) int32`` in joint IDs 0..170 plus ignore 255."""
        cache_path = self.cache_root / f"{image_id}.png"
        if cache_path.is_file():
            return np.asarray(Image.open(cache_path), dtype=np.int32)

        stuff_path = Path(stuff_map_path)
        if not stuff_path.is_file():
            raise FileNotFoundError(f"COCO-Stuff pixelmap not found: {stuff_path}")
        stuff = np.asarray(Image.open(stuff_path), dtype=np.int32)
        if stuff.ndim != 2:
            raise ValueError(f"Expected a 2D stuff pixelmap, got {stuff.shape}: {stuff_path}")
        height, width = stuff.shape
        joint = np.full((height, width), IGNORE, dtype=np.int32)
        is_stuff = (stuff >= 92) & (stuff <= 182)
        joint[is_stuff] = stuff[is_stuff] - 12

        annotations = sorted(
            self._annotations.get(int(image_id), []),
            key=lambda annotation: -float(annotation.get("area", 0.0)),
        )
        for annotation in annotations:
            mask = decode_segmentation(annotation.get("segmentation"), height, width)
            if mask is None:
                continue
            joint[mask] = self._thing_index[int(annotation["category_id"])]

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(
            f".{cache_path.stem}.{uuid4().hex}.tmp.png"
        )
        Image.fromarray(joint.astype(np.uint8)).save(temporary, "PNG")
        if cache_path.is_file():
            temporary.unlink()
        else:
            temporary.replace(cache_path)
        return joint


def joint_ground_truth_to_benchmark(joint: np.ndarray, benchmark: str) -> np.ndarray:
    """Map joint GT to COCO-Stuff-171 or COCO-Object-81 label space."""
    labels = np.asarray(joint)
    valid = labels != IGNORE
    if np.any((labels[valid] < 0) | (labels[valid] >= COCO_THING_CLASSES + COCO_STUFF_CLASSES)):
        raise ValueError("Joint ground truth contains a label outside [0, 171) + ignore")
    if benchmark == "cocostuff":
        return labels.astype(np.int32, copy=True)
    if benchmark == "coco_object":
        output = np.full(labels.shape, IGNORE, dtype=np.int32)
        output[valid & (labels >= COCO_THING_CLASSES)] = 0
        thing = valid & (labels < COCO_THING_CLASSES)
        output[thing] = labels[thing].astype(np.int32) + 1
        return output
    raise ValueError(f"Unsupported benchmark {benchmark!r}")
