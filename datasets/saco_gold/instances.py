"""SACo-Gold *instances* view: per-image GT geometry + hard-negative labels.

Registered in ``datasets.factory`` as ``("saco_gold", "instances")``. See
:mod:`datasets.instances` for the shared sample shapes and conventions.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from datasets.instances import (
    EvalSample,
    GTInstance,
    LazyMaskGTInstance,
    decode_segmentation,
    take_subset,
)
from datasets.saco_gold.saco_gold import _METACLIP_DOMAINS, _annotation_filename

# The three independent gold annotators. Protocol B (see `load_saco_gold` with a
# ``"<domain>_union"`` split) merges all three.
_ANNOTATORS: tuple[str, ...] = ("a", "b", "c")


def load_saco_gold(
    root: Path,
    split: str,
    *,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
    max_negatives: int | None = 30,
) -> tuple[list[EvalSample], list[str]]:
    """Load SACo-Gold grouped per *image*, with positives and hard negatives.

    Each underlying image file is queried with many prompts: a few **positive**
    (with exhaustive instance masks) and many **hard negatives** (verified absent,
    ``n_masks=0`` — plausible-but-not-present phrases). We group by ``file_name``
    so one :class:`EvalSample` carries all the image's positive instances *and*
    its hard-negative labels (the false-positive probes).

    Returns ``(samples, vocab)`` — ``vocab`` is the union of positive labels
    across the loaded split, the non-empty global fallback for images without
    hard negatives (an empty vocab silently drops them from every task).

    Args:
        root: ``<cfg.path.data>/SACoGold``.
        split: ``"<domain>_<a|b|c>"`` (e.g. ``"metaclip_a"``).
        limit: keep at most this many images (``< 0`` = all).
        seed: RNG seed for the deterministic subset + negative subsampling.
        load_masks: decode RLE masks (``False`` = labels only, no pycocotools).
        max_negatives: cap hard negatives per image (deterministic sample) to
            bound segmentation cost; ``None`` or a negative value keeps all.

    Protocol B (all-annotator): a ``split`` of ``"<domain>_union"`` merges the
    three annotators a/b/c instead of loading one — see
    :func:`_load_saco_gold_union`.
    """
    if split.endswith("_union"):
        return _load_saco_gold_union(
            root, split[: -len("_union")],
            limit=limit, seed=seed, load_masks=load_masks, max_negatives=max_negatives,
        )
    domain, annotator = split[:-2], split[-1]
    ann_path = root / "annotations" / _annotation_filename(domain, annotator)
    if not ann_path.is_file():
        raise FileNotFoundError(f"SACo-Gold annotation file not found: {ann_path}")
    images_dir = root / ("images_metaclip" if domain in _METACLIP_DOMAINS else "images_sa1b")

    with open(ann_path) as f:
        coco: dict[str, Any] = json.load(f)

    anns_by_entry: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        anns_by_entry.setdefault(ann["image_id"], []).append(ann)

    # Group prompt-entries by the underlying image file.
    by_file: dict[str, list[dict]] = {}
    for e in coco["images"]:
        by_file.setdefault(e["file_name"], []).append(e)

    # Keep only files with at least one positive prompt (so there are GT regions).
    files = [f for f, es in by_file.items() if any(anns_by_entry.get(e["id"]) for e in es)]
    chosen = take_subset(sorted(files), limit, seed)

    rng = random.Random(seed)
    samples: list[EvalSample] = []
    for file_name in chosen:
        entries = by_file[file_name]
        w, h = int(entries[0]["width"]), int(entries[0]["height"])
        instances: list[GTInstance] = []
        negatives: list[str] = []
        for e in entries:
            anns = anns_by_entry.get(e["id"], [])
            if anns:
                for ann in anns:
                    box = tuple(float(v) for v in ann["bbox"])   # already normalised
                    iscrowd = bool(ann.get("iscrowd", 0))
                    if load_masks:
                        # LAZY: keep the COMPRESSED RLE/polygon and decode on
                        # access. Decoding every mask up front kept a whole
                        # split's masks resident and OOM-killed the sa1b /
                        # fg_food shards (see LazyMaskGTInstance).
                        instances.append(LazyMaskGTInstance(
                            label=e["text_input"], box_xywh_norm=box,
                            segmentation=ann.get("segmentation"),
                            height=h, width=w, image_id=file_name, iscrowd=iscrowd,
                        ))
                    else:
                        instances.append(GTInstance(
                            label=e["text_input"], box_xywh_norm=box,
                            mask=None, iscrowd=iscrowd,
                        ))
            else:
                negatives.append(e["text_input"])  # hard negative (verified absent)
        # Drop any negative phrase that is also a positive label (rare overlap).
        pos_set = {ins.label for ins in instances}
        negatives = [n for n in dict.fromkeys(negatives) if n not in pos_set]
        if max_negatives is not None and max_negatives >= 0 and len(negatives) > max_negatives:
            negatives = sorted(rng.sample(negatives, max_negatives))
        samples.append(
            EvalSample(
                image_id=file_name,
                image_path=str(images_dir / file_name),
                width=w,
                height=h,
                instances=instances,
                negative_labels=negatives,
            )
        )
    vocab = sorted({label for s in samples for label in s.positive_labels})
    return samples, vocab


# --------------------------------------------------------------------------- #
# Protocol B — all-annotator union region-recognition eval.
#
# The default (protocol A) loads ONE annotator per split ("<domain>_a"); running
# a/b/c separately and averaging uses all three annotators but (i) double-counts a
# region masked by two annotators and (ii) penalises a label one annotator marked
# absent even though another marked it present. Protocol B fixes both by MERGING
# the three annotators per image, mirroring the official cgF1's oracle-over-
# annotators in the recognition setting:
#
#   * POSITIVES = the union of every annotator's masks for a present phrase, with
#     near-duplicate masks of the SAME phrase deduped by IoU (an object masked by
#     two annotators is one region, not two).
#   * HARD NEGATIVES = CONSENSUS: a phrase is a distractor only if NO annotator
#     found it present. A phrase present under any annotator is credited (removed
#     from the negatives), so cross-annotator label ambiguity never penalises.
# --------------------------------------------------------------------------- #

def _box_iou_xywh(a: tuple, b: tuple) -> float:
    """IoU of two normalised ``(x, y, w, h)`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _region_iou(a: tuple, b: tuple) -> float:
    """IoU of two ``(box, mask, iscrowd, seg)`` regions — mask IoU when both masks
    are present (the precise same-object test), else box IoU."""
    ma, mb = a[1], b[1]
    if ma is not None and mb is not None:
        inter = float(np.logical_and(ma, mb).sum())
        union = float(np.logical_or(ma, mb).sum())
        return inter / union if union > 0 else 0.0
    return _box_iou_xywh(a[0], b[0])


def _dedup_regions(cands: list[tuple], iou_thresh: float = 0.9) -> list[tuple]:
    """Greedily drop near-duplicate ``(box, mask, iscrowd, seg)`` regions (same phrase,
    different annotator masking the same object). Deterministic: annotators are
    visited a→b→c, so the earliest annotator's mask is the one kept."""
    kept: list[tuple] = []
    for c in cands:
        if all(_region_iou(c, k) < iou_thresh for k in kept):
            kept.append(c)
    return kept


def _load_saco_gold_union(
    root: Path,
    domain: str,
    *,
    limit: int,
    seed: int,
    load_masks: bool,
    max_negatives: int | None,
) -> tuple[list[EvalSample], list[str]]:
    """All-annotator (protocol B) SACo-Gold loader for one ``domain``. See the
    section banner above for the union/consensus semantics."""
    images_dir = root / ("images_metaclip" if domain in _METACLIP_DOMAINS else "images_sa1b")

    # (by_file, anns_by_entry) per annotator.
    per_ann: dict[str, tuple[dict[str, list[dict]], dict[int, list[dict]]]] = {}
    for ann in _ANNOTATORS:
        ann_path = root / "annotations" / _annotation_filename(domain, ann)
        if not ann_path.is_file():
            raise FileNotFoundError(f"SACo-Gold annotation file not found: {ann_path}")
        with open(ann_path) as f:
            coco: dict[str, Any] = json.load(f)
        anns_by_entry: dict[int, list[dict]] = {}
        for a in coco.get("annotations", []):
            anns_by_entry.setdefault(a["image_id"], []).append(a)
        by_file: dict[str, list[dict]] = {}
        for e in coco["images"]:
            by_file.setdefault(e["file_name"], []).append(e)
        per_ann[ann] = (by_file, anns_by_entry)

    # Files with >=1 positive under ANY annotator.
    files: set[str] = set()
    for by_file, anns_by_entry in per_ann.values():
        for fn, es in by_file.items():
            if any(anns_by_entry.get(e["id"]) for e in es):
                files.add(fn)
    chosen = take_subset(sorted(files), limit, seed)

    rng = random.Random(seed)
    samples: list[EvalSample] = []
    for file_name in chosen:
        w = h = None
        phrase_pos: dict[str, list[tuple]] = {}   # phrase -> [(box, mask, iscrowd, seg)]
        phrase_absent: set[str] = set()           # phrases some annotator marked absent
        phrase_present: set[str] = set()
        for ann in _ANNOTATORS:
            by_file, anns_by_entry = per_ann[ann]
            for e in by_file.get(file_name, []):
                if w is None:
                    w, h = int(e["width"]), int(e["height"])
                phrase = e["text_input"]
                anns = anns_by_entry.get(e["id"], [])
                if anns:
                    phrase_present.add(phrase)
                    for ann_obj in anns:
                        seg = ann_obj.get("segmentation")
                        # The IoU dedup below needs REAL masks, so decode here —
                        # but only for THIS image, and carry `seg` along so the
                        # surviving regions become lazy instances. The decoded
                        # arrays die with this loop iteration, so the resident
                        # cost is one image's masks, not the whole split's.
                        mask = (decode_segmentation(seg, h, w, image_id=file_name)
                                if load_masks else None)
                        phrase_pos.setdefault(phrase, []).append(
                            (tuple(float(v) for v in ann_obj["bbox"]), mask,
                             bool(ann_obj.get("iscrowd", 0)), seg)
                        )
                else:
                    phrase_absent.add(phrase)

        instances: list[GTInstance] = []
        for phrase, cand in phrase_pos.items():
            for box, _mask, iscrowd, seg in _dedup_regions(cand):
                if load_masks:
                    instances.append(LazyMaskGTInstance(
                        label=phrase, box_xywh_norm=box, segmentation=seg,
                        height=h, width=w, image_id=file_name, iscrowd=iscrowd,
                    ))
                else:
                    instances.append(GTInstance(
                        label=phrase, box_xywh_norm=box, mask=None, iscrowd=iscrowd))

        # Consensus negatives: probed absent by >=1 annotator and present under NONE.
        negatives = sorted(p for p in phrase_absent if p not in phrase_present)
        if max_negatives is not None and max_negatives >= 0 and len(negatives) > max_negatives:
            negatives = sorted(rng.sample(negatives, max_negatives))

        samples.append(
            EvalSample(
                image_id=file_name,
                image_path=str(images_dir / file_name),
                width=w,
                height=h,
                instances=instances,
                negative_labels=negatives,
            )
        )
    vocab = sorted({label for s in samples for label in s.positive_labels})
    return samples, vocab
