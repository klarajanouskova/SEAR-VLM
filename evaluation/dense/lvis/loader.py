"""LVIS v1 ground-truth loader — direct JSON parsing, no ``lvis`` API package.

LVIS v1 is COCO-format with extras: per-category ``frequency`` ∈ {r, c, f},
``synonyms`` + ``synset``, per-image ``not_exhaustive_category_ids`` /
``neg_category_ids``, and a ``coco_url`` that encodes which COCO split the
image lives in (LVIS val spans BOTH ``train2017`` and ``val2017``). Images are
the existing COCO trees — nothing is downloaded here.

Deviations from :func:`evaluation.dense.samples.load_coco_instances` (the
structurally closest loader), each forced by LVIS scale (val: 19 809 images /
244 707 instances / 1203 classes):

- **Lazy masks.** Decoding every polygon eagerly would hold ~70 GB of boolean
  masks. :class:`LvisInstance` decodes its ``segmentation`` on *every*
  ``.mask`` access and caches nothing — the task touches each mask once per
  (encoder, source) pass, so re-decode beats residency.
- **Class-stratified image subsetting.** ``limit`` picks images round-robin
  over "rarest category present in the image" groups (never a head-slice, and
  better rare-class coverage than a uniform shuffle — the macro/rare metrics
  are the headline here). ``limit=-1`` keeps everything; the paper number
  should always use the full split.
- **Vocabulary carrier.** The loader contract returns ``(samples, vocab)``
  with ``vocab: list[str]``; :class:`LvisVocabulary` IS that list (raw unique
  LVIS names, category-id order) while additionally carrying the per-class
  synonyms/frequency metadata the task's text pipeline and macro metrics need.

Text-side normalization (:func:`normalize_lvis_name`) is defined here so the
loader, the task, and the tests share one implementation. Lowercasing is NOT
done here — every text path goes through ``SigLIP2.tokenize_text``, which
canonicalizes (lowercases) centrally.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from datasets.sampling import stratified_subset_indices
from evaluation.dense.samples import EvalSample, decode_segmentation

logger = logging.getLogger(__name__)

_PAREN_RE = re.compile(r"\([^)]*\)")
_WS_RE = re.compile(r"\s+")

# COCO splits a LVIS ``coco_url`` may point into (the resolver fails fast on
# anything else — e.g. the retired 2014 layouts).
_COCO_SPLITS = ("train2017", "val2017")


def normalize_lvis_name(name: str, *, keep_parenthetical: bool = False) -> str:
    """Normalize one LVIS class name / synonym for text embedding.

    LVIS names are WordNet-style: underscores for spaces and parenthetical
    disambiguation glosses (``"bow_(decorative_ribbons)"``). Frozen rule:
    underscores → spaces, then the parenthetical gloss is **stripped** for the
    primary number (``keep_parenthetical=True`` retains it as plain text — the
    recorded ablation), then whitespace is collapsed.

    Stripping makes a few *stripped strings* collide across classes (bow,
    fish, octopus, pan, salmon) — classification stays 1203-way over class
    indices; only those classes' text embeddings coincide up to their other
    synonyms. Lowercasing happens later, inside ``SigLIP2.tokenize_text``.
    """
    text = name.replace("_", " ")
    if not keep_parenthetical:
        text = _PAREN_RE.sub(" ", text)
    else:
        # "bow (decorative ribbons)" — make sure the paren block is spaced.
        text = text.replace("(", " (")
    return _WS_RE.sub(" ", text).strip()


@dataclass(frozen=True)
class LvisClass:
    """One LVIS category (text-side metadata for the fixed vocabulary)."""

    category_id: int
    name: str                      # raw LVIS name — the unique label key
    synonyms: tuple[str, ...]      # raw synonym strings (may include ``name``)
    frequency: str                 # "r" | "c" | "f" (train-frequency band)
    image_count: int               # train image count (rarity ordering)

    def prompt_names(self, *, keep_parenthetical: bool = False) -> list[str]:
        """Deduplicated normalized names to embed for this class.

        Union of the primary ``name`` and every synonym (one val category's
        name is missing from its own synonym list), each normalized, with
        order-preserving dedup — after paren-stripping several synonyms can
        collapse onto the same string.
        """
        seen: dict[str, None] = {}
        for raw in (self.name, *self.synonyms):
            seen.setdefault(normalize_lvis_name(raw, keep_parenthetical=keep_parenthetical))
        return list(seen)


class LvisVocabulary(list):
    """The 1203-class vocabulary: a ``list[str]`` of raw LVIS names (category-id
    order) that also carries the per-class metadata.

    Being a plain ``list`` subclass keeps the shared loader contract
    ``(samples, vocab: list[str])`` intact; the LVIS task fail-fast checks for
    this type to reach ``classes`` / ``index_of``.
    """

    def __init__(self, classes: list[LvisClass]):
        super().__init__(c.name for c in classes)
        self.classes: list[LvisClass] = classes
        self.index_of: dict[str, int] = {c.name: i for i, c in enumerate(classes)}
        if len(self.index_of) != len(classes):
            raise ValueError("LVIS category names are not unique — labels cannot key classes.")

    @property
    def frequencies(self) -> list[str]:
        """Per-class frequency band, index-aligned with the vocabulary."""
        return [c.frequency for c in self.classes]


class LvisInstance:
    """GT instance with a **lazily decoded** mask (GTInstance-compatible surface).

    Duck-types :class:`evaluation.dense.samples.GTInstance` (``label``,
    ``box_xywh_norm``, ``mask``, ``iscrowd``) and adds the LVIS extras the
    task's supplementary metrics need (``area`` — the annotation's mask area in
    original-image pixels — and ``category_id``). ``mask`` decodes the stored
    polygon/RLE on every access and caches nothing: at 244k val instances,
    resident boolean masks would need ~70 GB.
    """

    __slots__ = ("label", "box_xywh_norm", "iscrowd", "area", "category_id",
                 "_segmentation", "_height", "_width", "_load_masks")

    def __init__(
        self,
        label: str,
        box_xywh_norm: tuple[float, float, float, float],
        *,
        segmentation: Any,
        height: int,
        width: int,
        area: float,
        category_id: int,
        load_masks: bool = True,
    ):
        self.label = label
        self.box_xywh_norm = box_xywh_norm
        self.iscrowd = False  # LVIS v1 has no crowd annotations
        self.area = float(area)
        self.category_id = int(category_id)
        self._segmentation = segmentation
        self._height = int(height)
        self._width = int(width)
        self._load_masks = bool(load_masks)

    @property
    def mask(self) -> np.ndarray | None:
        """Bool ``(H, W)`` mask in the original image frame (fresh decode)."""
        if not self._load_masks or self._segmentation is None:
            return None
        return decode_segmentation(self._segmentation, self._height, self._width)


def resolve_coco_image_path(coco_url: str, coco_root: Path) -> Path:
    """Map a LVIS ``coco_url`` to the on-disk COCO image file (fail-fast).

    The URL's last two segments encode split and filename
    (``.../val2017/000000397133.jpg`` → ``<coco_root>/val2017/000000397133.jpg``).
    Raises on an unknown split or a missing file — a benchmark image that
    silently vanishes would skew the macro metrics.
    """
    parts = coco_url.rstrip("/").rsplit("/", 2)
    if len(parts) < 3:
        raise ValueError(f"Unparseable LVIS coco_url: {coco_url!r}")
    split, file_name = parts[-2], parts[-1]
    if split not in _COCO_SPLITS:
        raise ValueError(
            f"LVIS coco_url {coco_url!r} points to unknown COCO split {split!r}; "
            f"expected one of {_COCO_SPLITS}."
        )
    path = coco_root / split / file_name
    if not path.is_file():
        raise FileNotFoundError(
            f"LVIS image not on disk: {path} (from coco_url {coco_url!r}). "
            f"LVIS val spans both COCO train2017 and val2017 — check {coco_root}."
        )
    return path


def _stratified_image_ids(
    rarest_class_by_image: dict[int, int], limit: int, seed: int,
) -> list[int]:
    """Deterministic class-stratified image subset (never a head-slice).

    LVIS images are multi-label, so plain per-sample stratification is
    ill-defined; each image is keyed by the **rarest LVIS category present**
    (rare classes are the headline metric — a subset must reach them first)
    and the canonical :func:`datasets.sampling.stratified_subset_indices`
    round-robins over those groups.
    """
    ids = sorted(rarest_class_by_image)
    keep = stratified_subset_indices([rarest_class_by_image[i] for i in ids], limit, seed)
    return [ids[i] for i in keep]


def load_lvis(
    root: Path,
    coco_root: Path,
    *,
    split: str = "val",
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
) -> tuple[list[EvalSample], LvisVocabulary]:
    """Load LVIS v1 GT instances → ``(samples, vocabulary)``.

    Args:
        root: ``<cfg.path.data>/LVIS`` (holds ``lvis_v1_<split>.json``).
        coco_root: ``<cfg.path.data>/COCO`` (the existing image trees).
        split: only ``"val"`` is provisioned. ``lvis_v1_train.json`` (~1 GB)
            is deliberately NOT downloaded — this is an eval-only benchmark;
            its images are COCO train2017, already on disk.
        limit: number of images (``< 0`` = all); class-stratified subset by the
            rarest category present per image (see :func:`_stratified_image_ids`).
        seed: subset determinism.
        load_masks: ``False`` skips mask decode entirely (instances still carry
            boxes; ``.mask`` returns ``None``).

    Returns:
        ``samples`` — one :class:`EvalSample` per annotated image, instances
        are :class:`LvisInstance` (lazy masks, ``area``/``category_id`` extras),
        ``negative_labels`` empty (classification against the fixed global
        vocabulary needs no per-image negatives; the image-level
        ``neg_category_ids`` are a detection-eval device).
        ``vocabulary`` — the 1203-class :class:`LvisVocabulary`.
    """
    ann_path = root / f"lvis_v1_{split}.json"
    if split != "val":
        raise ValueError(
            f"LVIS split {split!r} is not provisioned (eval splits only). "
            f"lvis_v1_train.json exists upstream but is deliberately not downloaded."
        )
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"LVIS annotation file not found: {ann_path} — download "
            "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip and unzip there."
        )

    with open(ann_path) as f:
        lvis: dict[str, Any] = json.load(f)

    classes = [
        LvisClass(
            category_id=int(c["id"]),
            name=str(c["name"]),
            synonyms=tuple(str(s) for s in c["synonyms"]),
            frequency=str(c["frequency"]),
            image_count=int(c["image_count"]),
        )
        for c in sorted(lvis["categories"], key=lambda c: int(c["id"]))
    ]
    vocab = LvisVocabulary(classes)
    name_by_cat = {c.category_id: c.name for c in classes}
    rarity_by_cat = {c.category_id: (c.image_count, c.category_id) for c in classes}

    images_by_id = {int(e["id"]): e for e in lvis["images"]}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in lvis["annotations"]:
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    # Rarest category present per annotated image → stratification key.
    rarest_by_image = {
        iid: min((int(a["category_id"]) for a in anns), key=lambda c: rarity_by_cat[c])
        for iid, anns in anns_by_image.items()
    }
    chosen_ids = _stratified_image_ids(rarest_by_image, limit, seed)

    samples: list[EvalSample] = []
    for iid in chosen_ids:
        entry = images_by_id[iid]
        w, h = int(entry["width"]), int(entry["height"])
        path = resolve_coco_image_path(str(entry["coco_url"]), coco_root)
        instances = [
            LvisInstance(
                label=name_by_cat[int(ann["category_id"])],
                box_xywh_norm=(
                    float(ann["bbox"][0]) / w, float(ann["bbox"][1]) / h,
                    float(ann["bbox"][2]) / w, float(ann["bbox"][3]) / h,
                ),
                segmentation=ann.get("segmentation"),
                height=h, width=w,
                area=float(ann["area"]),
                category_id=int(ann["category_id"]),
                load_masks=load_masks,
            )
            for ann in anns_by_image[iid]
        ]
        samples.append(
            EvalSample(
                image_id=iid, image_path=str(path), width=w, height=h,
                instances=instances,
            )
        )
    logger.info(
        "LVIS %s: %d/%d annotated images, %d instances, %d classes",
        split, len(samples), len(anns_by_image),
        sum(len(s.instances) for s in samples), len(vocab),
    )
    return samples, vocab
