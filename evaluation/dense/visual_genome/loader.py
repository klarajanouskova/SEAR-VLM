"""Load the frozen Visual Genome dev-val shard → ``(samples, vocabulary)``.

Reads only the shard written by ``build.py`` (never the 2.3 GB of raw VG JSON),
so it is fast enough to run at every training eval. Everything stochastic was
decided and recorded at build time; nothing here samples, filters or re-derives.
That is deliberate — see ``schema.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from evaluation.dense.visual_genome.schema import (
    SHARD_VERSION,
    CaptionRegion,
    VGInstance,
    VGSample,
    VGVocabulary,
)

logger = logging.getLogger(__name__)


def shard_path(root: Path, folder: str, num_images: int) -> Path:
    """Canonical shard filename — ``<root>/vg_val_<folder>_<n>.json``.

    The image count is in the name because it is the one parameter people vary
    (a 500-image dev shard, a 5000-image test shard); the rest of the build
    parameters are recorded *inside* the shard and echoed by the loader.
    """
    return Path(root) / f"vg_val_{folder}_{num_images}.json"


def load_visual_genome(
    shard: Path,
    images_root: Path,
    *,
    limit: int = -1,
    seed: int = 0,
    load_masks: bool = False,
) -> tuple[list[VGSample], VGVocabulary]:
    """Load the VG dev-val shard.

    Args:
        shard: the JSON written by :func:`evaluation.dense.visual_genome.build.build_shard`.
        images_root: ``<data>/visual_genome/images`` — a sample's file resolves
            to ``images_root/VG_100K/<image_id>.jpg``.
        limit: keep at most this many images (``< 0`` = all). A **head slice of
            the shard's own order**, which is safe precisely because the shard's
            order was itself a seeded random sample of VG — not a head slice of
            the dataset (see ``datasets.sampling``).
        seed: accepted for loader-signature symmetry; the shard is already frozen,
            so nothing here consumes it.
        load_masks: accepted for loader-signature symmetry. VG ships **no masks** —
            passing ``True`` raises rather than silently returning box-only
            regions that a segmentation task would then score as if they were masks.

    Returns:
        ``(samples, vocabulary)`` — :class:`VGSample` per image (object instances,
        frozen negatives, caption regions) and the top-K :class:`VGVocabulary`.
    """
    shard = Path(shard)
    if not shard.is_file():
        raise FileNotFoundError(
            f"VG dev-val shard not found: {shard}\n"
            "Build it once from the raw VG annotations with "
            "scripts/preprocess/build_vg_val.py (see docs/evaluation.md#data)."
        )
    if load_masks:
        raise ValueError(
            "load_visual_genome(load_masks=True): Visual Genome has no segmentation "
            "masks — only boxes. Do not run mask-consuming tasks on it."
        )

    data = json.loads(shard.read_text())
    version = int(data.get("schema_version", -1))
    if version != SHARD_VERSION:
        raise ValueError(
            f"VG shard {shard} has schema_version={version}, expected {SHARD_VERSION}. "
            "Rebuild it with scripts/preprocess/build_vg_val.py."
        )

    vocab = VGVocabulary(
        [v["synset"] for v in data["vocab"]], [v["name"] for v in data["vocab"]],
    )
    images_root = Path(images_root)

    entries = data["images"]
    if limit is not None and 0 <= limit < len(entries):
        entries = entries[:limit]

    samples: list[VGSample] = []
    for e in entries:
        instances = [
            VGInstance(
                label=vocab.name_of[o["synset"]],   # prompt text (surface name)
                box_xywh_norm=tuple(float(v) for v in o["box"]),
                mask=None,                          # VG has boxes only
                # Co-present WordNet relatives ("person" for a "man" region) — not
                # fair distractors for THIS region; the recognition runner masks
                # them out of its row. Stored as synsets, prompted as names.
                excluded_labels=tuple(vocab.name_of[s] for s in o["excluded"]),
                synset=o["synset"],                 # the identity
                attributes=dict(o["attributes"]),
            )
            for o in e["objects"]
        ]
        samples.append(VGSample(
            image_id=int(e["image_id"]),
            image_path=str(images_root / e["file"]),
            width=int(e["width"]),
            height=int(e["height"]),
            instances=instances,
            negative_labels=[vocab.name_of[s] for s in e["negatives"]],
            caption_regions=[
                CaptionRegion(text=c["text"], box_xywh_norm=tuple(float(v) for v in c["box"]))
                for c in e["captions"]
            ],
        ))

    meta = data["meta"]
    logger.info(
        "VG dev-val %s: %d images | %d objects (%d with a masked co-present relative) "
        "| %d caption regions | vocab %d | %d frozen negatives/img (built seed=%d)",
        meta["folder"], len(samples), sum(len(s.instances) for s in samples),
        sum(1 for s in samples for i in s.instances if i.excluded_labels),
        sum(len(s.caption_regions) for s in samples), len(vocab),
        meta["n_negatives"], meta["seed"],
    )
    return samples, vocab
