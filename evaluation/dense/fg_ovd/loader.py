"""FG-OVD (Fine-Grained Open-Vocabulary Detection) benchmark loader.

FG-OVD (Bianchi et al., CVPR 2024 — *"The Devil is in the Fine-Grained Details:
Evaluating Open-Vocabulary Object Detectors on Fine-Grained Attributes"*) probes
attribute-level open-vocabulary discrimination. Each object carries ONE positive
caption and up to ten HARD-NEGATIVE captions produced by substituting a single
attribute (colour / material / pattern / transparency / …). The benchmark ships
**8 tracks** in LVIS/COCO-detection JSON format over PACO-LVIS imagery (= COCO
2017 images):

    difficulty (fewer changed attributes ⇒ the negative is closer ⇒ HARDER):
        1_attributes.json      -> hard     (negative differs by 1 attribute)
        2_attributes.json      -> medium
        3_attributes.json      -> easy
        shuffle_negatives.json -> trivial  (negative is a shuffled caption)
    attribute type:
        color.json  material.json  pattern.json  transparency.json

Each ``annotations`` entry carries ``category_id`` (its positive caption — an id
into ``categories``) and ``neg_category_ids`` (this object's hard negatives). The
negative categories are **distinct per object** and have ``instance_count == 0``
— they are never ground truth anywhere. That is exactly why a COCO-detection mAP
is degenerate under GT boxes (every positive is a lone true positive ⇒ mAP≡1.0),
so this task reports per-object *ranking* metrics instead; see
:mod:`evaluation.dense.fg_ovd.metrics`.

Design choices that mirror the LVIS loader (its structural sibling):

- **Captions resolved to STRINGS at load time**, not carried as ids. Each track's
  JSON has its own category-id space, so a single object's positive/negatives are
  materialised as strings up-front — the runner encodes the union of caption
  strings per track and no cross-track id namespacing is needed.
- **Lazy masks.** :class:`FgOvdInstance` decodes its ``segmentation`` polygon on
  every ``.mask`` access (nothing cached); with ``sources=[box]`` the mask is
  never touched, so box-only runs pay no decode cost.
- **Images resolve onto the existing COCO trees** via the ``file_name`` split
  prefix (``val2017/000000239627.jpg``). PACO-LVIS spans both COCO ``val2017``
  and ``train2017`` — nothing is downloaded here except the 8 small benchmark
  JSONs (see ``scripts/eval/download_fg_ovd.py``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.dense.samples import EvalSample, _take, decode_segmentation

logger = logging.getLogger(__name__)

# COCO splits an FG-OVD ``file_name`` / ``coco_url`` may point into (the resolver
# fails fast on anything else — e.g. the retired 2014 layouts).
_COCO_SPLITS = ("train2017", "val2017")

# Track key -> benchmark JSON stem (the file under ``FG-OVD/benchmarks/``).
TRACK_FILES: dict[str, str] = {
    "hard": "1_attributes",
    "medium": "2_attributes",
    "easy": "3_attributes",
    "trivial": "shuffle_negatives",
    "color": "color",
    "material": "material",
    "pattern": "pattern",
    "transparency": "transparency",
}

# Canonical display label + report/aggregation order (difficulty then attribute).
TRACK_DISPLAY: dict[str, str] = {
    "hard": "Hard",
    "medium": "Medium",
    "easy": "Easy",
    "trivial": "Trivial",
    "color": "Color",
    "material": "Material",
    "pattern": "Pattern",
    "transparency": "Transparency",
}
TRACK_ORDER: tuple[str, ...] = tuple(TRACK_DISPLAY)


class FgOvdInstance:
    """GT object with a **lazily decoded** mask and its own hard-negative captions.

    Duck-types :class:`evaluation.dense.samples.GTInstance` (``label``,
    ``box_xywh_norm``, ``mask``, ``iscrowd``) so the shared region→patch geometry
    works unchanged, and adds the FG-OVD extras the task needs: ``negatives`` (the
    object's hard-negative caption strings, ranked against the positive
    ``label``) and ``area`` (the annotation's pixel area, for size reporting).
    ``mask`` decodes the stored polygon on every access and caches nothing.
    """

    __slots__ = ("label", "box_xywh_norm", "negatives", "iscrowd", "area",
                 "_segmentation", "_height", "_width", "_load_masks")

    def __init__(
        self,
        label: str,
        box_xywh_norm: tuple[float, float, float, float],
        *,
        negatives: list[str],
        segmentation: Any,
        height: int,
        width: int,
        area: float,
        load_masks: bool = True,
    ):
        self.label = label
        self.box_xywh_norm = box_xywh_norm
        self.negatives = list(negatives)
        self.iscrowd = False
        self.area = float(area)
        self._segmentation = segmentation
        self._height = int(height)
        self._width = int(width)
        self._load_masks = bool(load_masks)

    @property
    def mask(self):
        """Bool ``(H, W)`` mask in the original image frame (fresh decode)."""
        if not self._load_masks or self._segmentation is None:
            return None
        return decode_segmentation(self._segmentation, self._height, self._width)


@dataclass
class FgOvdSample(EvalSample):
    """One image's GT objects for a single track (``track`` tags the benchmark).

    Duck-compatible with :class:`~evaluation.dense.samples.EvalSample` (the same
    ``image_id`` / ``image_path`` / ``instances`` surface the feature cache and
    viz consume); ``track`` lets the runner group per-benchmark without a second
    parallel list. The same COCO image can appear across several tracks, so the
    ``image_id`` is namespaced ``"<track>:<coco_image_id>"`` to stay unique.
    """

    track: str = ""


def resolve_coco_image_path(file_name: str, coco_url: str, coco_root: Path) -> Path:
    """Map an FG-OVD image entry to the on-disk COCO file (fail-fast).

    Prefers the split-prefixed ``file_name`` (``val2017/000000239627.jpg``);
    falls back to the last two ``coco_url`` segments when ``file_name`` is bare.
    Raises on an unknown split or a missing file — a benchmark image that
    silently vanishes would bias the per-track ranking metrics.
    """
    parts = file_name.strip("/").rsplit("/", 1)
    if len(parts) == 2 and parts[0] in _COCO_SPLITS:
        split, base = parts
    else:
        url_parts = coco_url.rstrip("/").rsplit("/", 2)
        if len(url_parts) < 3:
            raise ValueError(
                f"Unresolvable FG-OVD image: file_name={file_name!r} coco_url={coco_url!r}"
            )
        split, base = url_parts[-2], url_parts[-1]
    if split not in _COCO_SPLITS:
        raise ValueError(
            f"FG-OVD image {file_name!r} points to unknown COCO split {split!r}; "
            f"expected one of {_COCO_SPLITS}."
        )
    path = coco_root / split / base
    if not path.is_file():
        raise FileNotFoundError(
            f"FG-OVD image not on disk: {path} (from file_name {file_name!r}). "
            f"PACO-LVIS spans both COCO train2017 and val2017 — check {coco_root}."
        )
    return path


def _load_track(
    root: Path,
    coco_root: Path,
    track: str,
    *,
    limit: int,
    seed: int,
    load_masks: bool,
    min_negatives: int,
) -> list[FgOvdSample]:
    """Load one FG-OVD track's benchmark JSON → ``list[FgOvdSample]``."""
    stem = TRACK_FILES[track]
    ann_path = root / "benchmarks" / f"{stem}.json"
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"FG-OVD benchmark not found: {ann_path} — run "
            f"`python scripts/eval/download_fg_ovd.py` to fetch the 8 track "
            f"JSONs into {root / 'benchmarks'}."
        )
    with open(ann_path) as f:
        data: dict[str, Any] = json.load(f)

    cat_name = {int(c["id"]): str(c["name"]) for c in data["categories"]}
    images_by_id = {int(e["id"]): e for e in data["images"]}

    # Group the object annotations by image, dropping objects with too few hard
    # negatives to rank (min_negatives; the object must expose >= 1 negative).
    anns_by_image: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        if len(ann.get("neg_category_ids", [])) < min_negatives:
            continue
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    chosen_ids = _take(sorted(anns_by_image), limit, seed)

    samples: list[FgOvdSample] = []
    for iid in chosen_ids:
        entry = images_by_id[iid]
        w, h = int(entry["width"]), int(entry["height"])
        path = resolve_coco_image_path(
            str(entry.get("file_name", "")), str(entry.get("coco_url", "")), coco_root,
        )
        instances = [
            FgOvdInstance(
                label=cat_name[int(ann["category_id"])],
                box_xywh_norm=(
                    float(ann["bbox"][0]) / w, float(ann["bbox"][1]) / h,
                    float(ann["bbox"][2]) / w, float(ann["bbox"][3]) / h,
                ),
                negatives=[cat_name[int(n)] for n in ann["neg_category_ids"]],
                segmentation=ann.get("segmentation"),
                height=h, width=w,
                area=float(ann.get("area", 0.0)),
                load_masks=load_masks,
            )
            for ann in anns_by_image[iid]
        ]
        samples.append(
            FgOvdSample(
                image_id=f"{track}:{iid}",
                image_path=str(path),
                width=w, height=h,
                instances=instances,
                track=track,
            )
        )
    logger.info(
        "FG-OVD %s (%s): %d/%d images, %d objects (min_negatives=%d)",
        track, stem, len(samples), len(anns_by_image),
        sum(len(s.instances) for s in samples), min_negatives,
    )
    return samples


def load_fg_ovd(
    root: Path,
    coco_root: Path,
    *,
    tracks: list[str],
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
    min_negatives: int = 1,
) -> tuple[list[FgOvdSample], list[str]]:
    """Load the requested FG-OVD tracks → ``(samples, caption_vocab)``.

    Args:
        root: ``<cfg.path.data>/FG-OVD`` (holds ``benchmarks/<stem>.json``).
        coco_root: ``<cfg.path.data>/COCO`` (the existing image trees).
        tracks: track keys to load, a subset of :data:`TRACK_FILES`
            (``hard``/``medium``/``easy``/``trivial`` + ``color``/``material``/
            ``pattern``/``transparency``); order is normalised to
            :data:`TRACK_ORDER` for stable report layout.
        limit: images per track (``< 0`` = all); deterministic shuffle+truncate.
            The paper number always uses ``limit=-1`` — a subset changes which
            objects contribute to a track's median rank.
        seed: subset determinism.
        load_masks: ``False`` skips mask decode entirely (``.mask`` → ``None``);
            box-conditioned runs never touch it either way (lazy decode).
        min_negatives: drop objects exposing fewer than this many hard negatives
            (must be ≥ 1 to be rankable).

    Returns:
        ``samples`` — :class:`FgOvdSample` per (track, annotated image), each
        instance a :class:`FgOvdInstance` carrying its positive ``label`` +
        ``negatives``; ``caption_vocab`` — the sorted unique caption strings
        across every loaded object (informational / non-empty loader contract;
        the runner re-gathers the per-track caption set from the samples).
    """
    if min_negatives < 1:
        raise ValueError(f"min_negatives must be >= 1 (rankable), got {min_negatives}")
    requested = [str(t) for t in tracks]
    unknown = [t for t in requested if t not in TRACK_FILES]
    if not requested or unknown:
        raise ValueError(
            f"tracks must be a non-empty subset of {sorted(TRACK_FILES)}; "
            f"unknown: {unknown}."
        )
    ordered = [t for t in TRACK_ORDER if t in set(requested)]

    samples: list[FgOvdSample] = []
    for track in ordered:
        samples.extend(_load_track(
            root, coco_root, track,
            limit=limit, seed=seed, load_masks=load_masks, min_negatives=min_negatives,
        ))
    vocab = sorted({
        c for s in samples for ins in s.instances
        for c in ([ins.label, *ins.negatives])
    })
    logger.info("FG-OVD: %d tracks, %d images, %d objects, %d unique captions",
                len(ordered), len(samples),
                sum(len(s.instances) for s in samples), len(vocab))
    return samples, vocab


__all__ = [
    "FgOvdInstance",
    "FgOvdSample",
    "TRACK_FILES",
    "TRACK_DISPLAY",
    "TRACK_ORDER",
    "load_fg_ovd",
    "resolve_coco_image_path",
]
