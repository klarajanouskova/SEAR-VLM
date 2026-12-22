"""Per-image multilabel grouping of SACo-Gold annotations.

The ``SACoGold`` loader yields one sample per (image, phrase) pair — the
promptable-segmentation view. Image-level multilabel evaluation instead needs
one entry per image carrying **all** its present phrases (positives) and its
verified-absent hard-negative phrases (the curated candidate set). This module
owns that dataset-specific regrouping; it returns plain dicts so evaluation
code stays decoupled.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from datasets.saco_gold.saco_gold import _METACLIP_DOMAINS, SACoGold, _annotation_filename


def saco_gold_multilabel_samples(
    root: Path,
    split: str,
    *,
    max_negatives: int | None = 30,
    seed: int = 0,
) -> list[dict]:
    """Group a SACo-Gold split into per-image multilabel candidate samples.

    Groups the split's COCO-format annotation file by ``file_name``: prompts
    with instance annotations are the image's positives, the rest its hard
    negatives (deduplicated, positives removed, capped at ``max_negatives``
    by a seeded deterministic sample). Images without any positive prompt are
    dropped — they carry no supervision.

    Returns a sorted-by-file list of
    ``{"image_id", "image_path", "positives", "negatives"}`` dicts.
    """
    domain, annotator = SACoGold._parse_split(split)
    root = Path(root)
    ann_path = root / "annotations" / _annotation_filename(domain, annotator)
    if not ann_path.is_file():
        raise FileNotFoundError(f"SACo-Gold annotation file not found: {ann_path}")
    images_dir = root / (
        "images_metaclip" if domain in _METACLIP_DOMAINS else "images_sa1b"
    )

    with open(ann_path) as f:
        coco = json.load(f)

    has_ann: set[int] = {ann["image_id"] for ann in coco.get("annotations", [])}
    by_file: dict[str, list[dict]] = {}
    for entry in coco["images"]:
        by_file.setdefault(entry["file_name"], []).append(entry)

    rng = random.Random(seed)
    samples: list[dict] = []
    for file_name in sorted(by_file):
        entries = by_file[file_name]
        if not any(e["id"] in has_ann for e in entries):
            continue
        positives: list[str] = []
        negatives: list[str] = []
        for e in entries:
            (positives if e["id"] in has_ann else negatives).append(e["text_input"])
        pos_set = set(positives)
        # Distinct, and drop any negative that is also a positive (rare overlap).
        negatives = [n for n in dict.fromkeys(negatives) if n not in pos_set]
        if max_negatives is not None and max_negatives >= 0 and len(negatives) > max_negatives:
            negatives = sorted(rng.sample(negatives, max_negatives))
        samples.append(
            {
                "image_id": file_name,
                "image_path": str(images_dir / file_name),
                "positives": sorted(pos_set),
                "negatives": negatives,
            }
        )
    if not samples:
        raise ValueError(f"No images with positive prompts in {ann_path}")
    return samples
