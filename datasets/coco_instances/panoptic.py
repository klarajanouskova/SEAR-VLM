"""COCO *panoptic* view: per-image GT segments over the 133 panoptic categories.

Registered in ``evaluation.dense.samples`` as the ``coco_panoptic`` benchmark.
Exists to reproduce the zero-shot region-classification protocol of CLIPSelf
(Wu et al., ICLR'24, ``src/training/zero_shot.py``), which SFF-CLIP
(arXiv 2607.13661) and its baselines report as "Boxes / Masks Top-1/Top-5 mAcc
on COCO panoptic val2017". Protocol facts replicated here, each read from the
CLIPSelf code (their ``COCOPanopticDataset``):

- **Segments, not instances**: regions come from ``panoptic_{split}{year}.json``
  + the id-encoded PNGs — non-overlapping, crowds merged into single segments.
  Crowd segments are scored like any other (no ``iscrowd`` filtering).
- **133-class candidate vocabulary**: all panoptic categories (80 things + 53
  stuff), whatever ``things_only`` says — stuff names stay as distractors even
  when only thing regions are scored (SFF-CLIP's Table 1 quotes things only).
- **Thing boxes are enlarged 1.5x** around the segment's center (their
  ``cx±0.75w``), clamped to the image; stuff keeps its tight bbox. Applied to
  the *box* geometry only — masks are always the exact segment.
- **Size filter**: segments whose tight bbox area is outside
  ``[min_region_size², max_region_size²]`` px are skipped (their 8..1024).

The per-class macro Top-1/Top-5 ("mAcc") lives in
``evaluation.dense.region_recognition.metrics`` — the loader only provides the
regions. Differences that remain vs CLIPSelf and are NOT this loader's job:
text prompts (they ensemble ViLD's ~60 templates; our text pipeline uses the
repo-standard single template) and the dense-feature readout.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.instances import EvalSample, GTInstance, take_subset


@lru_cache(maxsize=8)
def _id_map(png_path: str) -> np.ndarray:
    """Decode one panoptic PNG to its ``(H, W) int32`` segment-id map.

    COCO panoptic encodes ``id = R + 256*G + 256²*B``. Cached small: the region
    tasks read instances image-by-image, so consecutive ``.mask`` accesses hit
    the same PNG; 8 maps ≈ a few MB resident.
    """
    rgb = np.array(Image.open(png_path), dtype=np.uint32)
    return (rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]).astype(np.int32)


class PanopticGTInstance(GTInstance):
    """A :class:`GTInstance` whose mask decodes ON ACCESS from the panoptic PNG.

    Same contract as :class:`datasets.instances.LazyMaskGTInstance` (plain
    ``instance.mask`` reads, pinnable, ``repr`` never decodes) — only the
    compressed source differs: ``(png_path, segment_id)`` instead of an RLE.
    """

    def __init__(self, label, box_xywh_norm, *, png_path, segment_id, iscrowd=False):
        self._png_path = str(png_path)
        self._segment_id = int(segment_id)
        super().__init__(label=label, box_xywh_norm=box_xywh_norm, mask=None,
                         iscrowd=iscrowd)

    @property
    def mask(self):
        pinned = self.__dict__.get("_pinned_mask")
        if pinned is not None:
            return pinned
        return _id_map(self._png_path) == self._segment_id

    @mask.setter
    def mask(self, value):
        # The dataclass __init__ assigns mask=None (a no-op here); a real array
        # means a caller deliberately pinned one — honour it and stop decoding.
        self.__dict__["_pinned_mask"] = value

    def __repr__(self) -> str:  # never decode just to log
        return (f"PanopticGTInstance(label={self.label!r}, "
                f"box_xywh_norm={self.box_xywh_norm!r}, iscrowd={self.iscrowd!r})")


def load_coco_panoptic(
    root: Path,
    *,
    split: str = "val",
    year: int = 2017,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
    things_only: bool = True,
    thing_box_scale: float = 1.5,
    min_region_size: int = 8,
    max_region_size: int = 1024,
) -> tuple[list[EvalSample], list[str]]:
    """Load COCO panoptic segments as :class:`EvalSample` regions.

    Returns ``(samples, category_names)`` where ``category_names`` is always the
    full 133-class panoptic vocabulary (the candidate set), independent of
    ``things_only`` (which filters only the scored *regions*).

    Args:
        root: ``<cfg.path.data>/COCO`` — needs ``annotations/panoptic_{split}{year}.json``
            and the extracted ``panoptic_{split}{year}/`` PNGs at the COCO root
            (``annotations/`` is a read-only mount here, so the zip is extracted
            beside it: ``unzip annotations/panoptic_val2017.zip -d <root>``).
        split / year: ``"val"`` / ``2017`` — the benchmark split.
        limit / seed: deterministic image subset (only images with kept regions).
        load_masks: attach lazily-decoded segment masks.
        things_only: keep only ``isthing`` segments (the SFF-CLIP/CLIPSelf
            "thing mAcc" protocol). Stuff-region rows would need a second pass
            with this off — do not mix the two in one benchmark cell.
        thing_box_scale: box-side enlargement for thing segments (CLIPSelf uses
            1.5; ``1.0`` = tight boxes). Stuff boxes are always tight.
        min_region_size / max_region_size: tight-bbox side bounds in px — a
            segment is kept iff ``min² <= w*h <= max²`` (CLIPSelf: 8 / 1024).
    """
    ann_path = root / "annotations" / f"panoptic_{split}{year}.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO panoptic file not found: {ann_path}")
    png_dir = root / f"panoptic_{split}{year}"
    if not png_dir.is_dir():
        raise FileNotFoundError(
            f"panoptic PNG dir not found: {png_dir} — extract it with "
            f"`unzip {ann_path.parent / f'panoptic_{split}{year}.zip'} -d {root}`"
        )
    images_dir = root / f"{split}{year}"

    with open(ann_path) as f:
        pan = json.load(f)

    cats = {c["id"]: c for c in pan["categories"]}
    category_names = [cats[cid]["name"] for cid in sorted(cats)]
    images_by_id = {e["id"]: e for e in pan["images"]}
    anns_by_image = {a["image_id"]: a for a in pan["annotations"]}

    min_area, max_area = float(min_region_size) ** 2, float(max_region_size) ** 2

    def _kept_segments(ann: dict) -> list[dict]:
        keep = []
        for seg in ann["segments_info"]:
            cat = cats[seg["category_id"]]
            if things_only and not cat["isthing"]:
                continue
            x, y, bw, bh = (float(v) for v in seg["bbox"])  # tight, pixel xywh
            if min_area <= bw * bh <= max_area:
                keep.append(seg)
        return keep

    # Filter BEFORE subsetting so `limit: N` yields N scoreable images (an image
    # whose segments are all stuff / out-of-size contributes nothing).
    kept_by_image = {
        iid: segs
        for iid in sorted(anns_by_image)
        if (segs := _kept_segments(anns_by_image[iid]))
    }

    samples: list[EvalSample] = []
    for iid in take_subset(sorted(kept_by_image), limit, seed):
        entry = images_by_id[iid]
        w, h = int(entry["width"]), int(entry["height"])
        png_path = png_dir / anns_by_image[iid]["file_name"]
        instances: list[GTInstance] = []
        for seg in kept_by_image[iid]:
            cat = cats[seg["category_id"]]
            x, y, bw, bh = (float(v) for v in seg["bbox"])
            if cat["isthing"] and thing_box_scale != 1.0:
                # CLIPSelf: cx ± (scale/2)·w, clamped to the image frame.
                cx, cy = x + bw / 2, y + bh / 2
                x0 = max(cx - bw * thing_box_scale / 2, 0.0)
                y0 = max(cy - bh * thing_box_scale / 2, 0.0)
                x1 = min(cx + bw * thing_box_scale / 2, w)
                y1 = min(cy + bh * thing_box_scale / 2, h)
                x, y, bw, bh = x0, y0, x1 - x0, y1 - y0
            box = (x / w, y / h, bw / w, bh / h)
            iscrowd = bool(seg.get("iscrowd", 0))
            if load_masks:
                instances.append(PanopticGTInstance(
                    label=cat["name"], box_xywh_norm=box,
                    png_path=png_path, segment_id=seg["id"], iscrowd=iscrowd,
                ))
            else:
                instances.append(GTInstance(
                    label=cat["name"], box_xywh_norm=box, mask=None, iscrowd=iscrowd,
                ))
        samples.append(EvalSample(
            image_id=iid,
            image_path=str(images_dir / entry["file_name"]),
            width=w,
            height=h,
            instances=instances,
        ))
    return samples, category_names
