"""ImageNet-S (LUSSeg) validation ground truth for masked classification.

ImageNet-S annotates a 919-class subset of ImageNet-1k with **semantic** (not
instance) segmentation masks. This loader reads the *validation* split — 12,419
images with pixel-precise masks — and normalises it into the shared
:class:`~evaluation.dense.samples.EvalSample` shape, one sample per image with
exactly one :class:`~evaluation.dense.samples.GTInstance`: the merged
foreground of the image's own class.

Layout on disk (installed by ``scripts/eval/download_imagenet_s.py``)::

    <data root>/ImageNet-S/
      ImageNetS919/validation-segmentation/<wnid>/<stem>.png   (12,419 masks)
      meta/ImageNetS_categories_im919.txt      (919 wnids, sorted)
      meta/ImageNetS_im919_mapping_validation.txt  (src ImageNet-val path → dst)

Images are **not** copied: every mask pairs with an existing ImageNet val
JPEG, resolved through the official mapping file. The mapping is NOT the
identity — 1,652/12,419 images change wnid directory between ImageNet val and
ImageNet-S (the authors reassigned labels during mask annotation, e.g.
``n01496331`` ↔ ``n01498041`` swaps), so the ImageNet-S *destination* wnid is
the ground-truth class and the *source* path locates the pixels.

Mask encoding (per the LUSSeg README): masks are RGB PNGs with
``class_id = R + G*256``; ``0`` is "other" (background), ``1000`` is
"ignored". ``class_id`` for a wnid is ``1 + index`` in the **sorted**
919-category list. The foreground handed to the conditioning interface is
``ids == class_id`` — a single merged semantic mask that may consist of
several disconnected components (multi-instance images). Downstream
consumers (patch bags, crops) operate on this union transparently: the
attention pool attends over the union's patch set, crops take the union's
tight bounding box.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from datasets.imagenet.imagenet_prompts import get_imagenet_classnames
from datasets.sampling import stratified_subset_indices
from evaluation.dense.samples import EvalSample, GTInstance

logger = logging.getLogger(__name__)

# Sentinel ids in the ImageNet-S mask encoding (R + G*256).
OTHER_ID = 0        # unlabeled background ("other category")
IGNORE_ID = 1000    # explicitly ignored pixels — excluded from the foreground

N_CLASSES = 919

# Repo-local ImageNet class metadata (same sources as the ImageNet
# classification eval), resolved relative to this file so the loader works from any cwd.
_DATASETS_DIR = Path(__file__).resolve().parents[3] / "datasets"
_CLASS_TO_IDX = _DATASETS_DIR / "imagenet" / "class_to_idx.json"

# Default ImageNet val location relative to <data root> (never downloaded here;
# the images already exist in the shared dataset tree).
IMAGENET_VAL_RELPATH = Path("ImageNet") / "imagenet_pytorch" / "val"


def load_categories(root: Path) -> list[str]:
    """The 919 ImageNet-S wnids, index-aligned so ``class_id == index + 1``.

    The LUSSeg convention derives mask class ids from the **sorted** category
    list; the shipped file is already sorted, and we fail fast if a future
    copy is not (a silent re-sort would shift every mask id).
    """
    path = root / "meta" / "ImageNetS_categories_im919.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"ImageNet-S categories file not found: {path} — run "
            "scripts/eval/download_imagenet_s.py to install the annotations."
        )
    wnids = path.read_text().splitlines()
    if len(wnids) != N_CLASSES:
        raise ValueError(f"{path}: expected {N_CLASSES} wnids, got {len(wnids)}")
    if wnids != sorted(wnids):
        raise ValueError(f"{path}: categories must be sorted (class_id = 1 + index)")
    return wnids


def wordnet_lemma_names(wnids: list[str]) -> list[str]:
    """Alpha-CLIP's *own* ImageNet-S vocabulary: WordNet's first lemma per wnid.

    Their eval builds names straight from the synset offset and keeps the
    underscores (AlphaCLIP ``eval/imagenet_s_zs_test/imagenet_s.py``)::

        wordnet.synset_from_pos_and_offset('n', int(wnid[1:])).lemmas()[0].name()

    so the prompts read ``a photo of a African_grey.`` — undisambiguated, and
    387/919 carrying literal underscores into the BPE tokeniser. Reproducing
    their published number requires reproducing this vocabulary; ``"openai"``
    is the prompt-engineered list and scores materially higher.
    """
    try:
        from nltk.corpus import wordnet
    except ImportError as exc:  # only this repro path needs nltk
        raise ImportError(
            "classnames='wordnet' needs nltk (pip install nltk) — it reproduces "
            "Alpha-CLIP's own ImageNet-S names from WordNet synset offsets."
        ) from exc
    try:
        return [
            wordnet.synset_from_pos_and_offset("n", int(w[1:])).lemmas()[0].name()
            for w in wnids
        ]
    except LookupError as exc:  # corpus not downloaded
        raise LookupError(
            "the WordNet corpus is missing — run "
            "python -c \"import nltk; nltk.download('wordnet')\""
        ) from exc


def imagenet_s_class_names(root: Path, classnames: str) -> tuple[list[str], list[str]]:
    """``(wnids, display_names)``, both index-aligned to ``class_id - 1``.

    ``classnames`` selects the vocabulary the 919 display names come from:

    * ``"wordnet"`` — WordNet first lemmas, i.e. what Alpha-CLIP's *own* eval
      script uses, so this is the setting their published numbers correspond to
      (see :func:`wordnet_lemma_names`).
    * ``"openai"`` / ``"categories"`` / ``"typeof"`` — index-aligned IN-1k
      vocabularies via :func:`get_imagenet_classnames`. ``"openai"`` is the
      prompt-engineered CLIP list (``rooster``, not ``cock``); ``"categories"``
      is the repo's concise wording.

    NOTE: ``"openai"`` is *not* what Alpha-CLIP published against — 262/919 of
    its names differ materially from the WordNet lemmas and it scores several
    points higher. Use ``"wordnet"`` for like-for-like comparison with them.

    Explicit — the benchmark entry declares it, no hidden default (repo rule).
    """
    wnids = load_categories(root)
    if classnames == "wordnet":
        return wnids, wordnet_lemma_names(wnids)
    class_to_idx = json.loads(_CLASS_TO_IDX.read_text())
    all_names = get_imagenet_classnames(classnames)
    missing = [w for w in wnids if w not in class_to_idx]
    if missing:
        raise ValueError(
            f"{len(missing)} ImageNet-S wnid(s) missing from "
            f"{_CLASS_TO_IDX} (first: {missing[:3]})"
        )
    names = [all_names[int(class_to_idx[w])] for w in wnids]
    return wnids, names


def decode_class_ids(seg_rgb: np.ndarray) -> np.ndarray:
    """Decode an ImageNet-S mask PNG (H, W, 3 uint8) to per-pixel class ids."""
    arr = seg_rgb.astype(np.int32)
    return arr[..., 0] + arr[..., 1] * 256  # R + G*256 (official convention)


def foreground_mask(ids: np.ndarray, class_id: int) -> np.ndarray:
    """Boolean foreground of one class — the merged (possibly disconnected)
    semantic mask. ``OTHER_ID``/``IGNORE_ID``/co-occurring-class pixels are all
    excluded; the conditioning consumes the remaining union transparently."""
    return ids == class_id


def tight_box_xywh_norm(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Tight bounding box around a non-empty boolean mask, normalised xywh."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("tight_box_xywh_norm: empty mask")
    h, w = mask.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1  # +1: exclusive right/bottom edge
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)


def _read_mapping(root: Path, split: str) -> list[tuple[str, str]]:
    """``(src, dst)`` relative-path pairs of the official validation mapping."""
    if split != "validation":
        raise ValueError(
            f"ImageNet-S split {split!r} is not supported: only 'validation' has "
            "public masks (test masks live on the eval server; training masks "
            "are deliberately not installed)."
        )
    path = root / "meta" / f"ImageNetS_im919_mapping_{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"ImageNet-S mapping file not found: {path} — run "
            "scripts/eval/download_imagenet_s.py to install the annotations."
        )
    pairs = [tuple(line.split()) for line in path.read_text().splitlines() if line]
    bad = [p for p in pairs if len(p) != 2]
    if bad:
        raise ValueError(f"{path}: malformed line(s), e.g. {bad[0]!r}")
    return pairs  # type: ignore[return-value]


def load_imagenet_s(
    root: Path,
    split: str = "validation",
    *,
    classnames: str,
    imagenet_val_dir: Path | None = None,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
) -> tuple[list[EvalSample], list[str]]:
    """Load ImageNet-S validation → ``(samples, vocab)``.

    One :class:`EvalSample` per image with a single :class:`GTInstance`:
    ``label`` = the class's display name, ``mask`` = the merged
    foreground of the image's own class id, ``box_xywh_norm`` = the tight box
    around that mask. ``vocab`` is the 919 display names, index-aligned to
    ``class_id - 1`` (the runner recovers each sample's class index from the
    wnid in ``image_id``, so duplicate display names — ImageNet has a few,
    e.g. two "crane" classes under ``classnames="categories"`` — cannot
    corrupt the scoring).

    Args:
        root: ``<data root>/ImageNet-S``.
        split: only ``"validation"`` is supported (fail-fast otherwise).
        classnames: ImageNet vocabulary for the display names / text prompts
            (see :func:`imagenet_s_class_names`) — required, no hidden default.
        imagenet_val_dir: class-sorted ImageNet val root
            (``.../val/<wnid>/*.JPEG``); default resolves
            :data:`IMAGENET_VAL_RELPATH` against ``root.parent``.
        limit: images to keep (``< 0`` = all 12,419), subsampled **stratified
            by class** (never head-sliced — repo rule).
        seed: RNG seed for the stratified subset.
        load_masks: decode mask PNGs into boolean arrays. ``False`` skips the
            decode (labels + paths only; boxes/masks unavailable).
    """
    pairs = _read_mapping(root, split)  # validates the split first (fail-fast)
    if imagenet_val_dir is None:
        imagenet_val_dir = root.parent / IMAGENET_VAL_RELPATH
    if not imagenet_val_dir.is_dir():
        raise FileNotFoundError(f"ImageNet val dir not found: {imagenet_val_dir}")
    seg_dir = root / "ImageNetS919" / f"{split}-segmentation"
    if not seg_dir.is_dir():
        raise FileNotFoundError(
            f"ImageNet-S segmentation dir not found: {seg_dir} — run "
            "scripts/eval/download_imagenet_s.py to install the annotations."
        )

    wnids, names = imagenet_s_class_names(root, classnames)
    col = {w: i for i, w in enumerate(wnids)}  # wnid -> class index (id - 1)

    labels = [col[dst.split("/")[0]] for _, dst in pairs]
    keep = stratified_subset_indices(labels, limit, seed)

    samples: list[EvalSample] = []
    fallback_ids: list[str] = []  # label/mask-disagreement images (see below)
    for i in keep:
        src, dst = pairs[i]
        class_idx = labels[i]
        image_path = imagenet_val_dir / src
        mask_path = (seg_dir / dst).with_suffix(".png")
        if not mask_path.is_file():
            raise FileNotFoundError(f"ImageNet-S mask not found: {mask_path}")

        if load_masks:
            seg = np.asarray(Image.open(mask_path).convert("RGB"))
            h, w = seg.shape[:2]
            ids = decode_class_ids(seg)
            fg = foreground_mask(ids, class_idx + 1)
            if not fg.any():
                # 16/12,419 validation masks annotate the foreground as a
                # DIFFERENT class id than the directory label (ImageNet-S
                # label/mask disagreement, verified empirically; never
                # ignore-only). The mask is a *spatial* prior here, so fall
                # back to the union of all annotated foreground pixels and
                # keep the directory label as GT.
                fg = (ids != OTHER_ID) & (ids != IGNORE_ID)
                fallback_ids.append(dst)
            if not fg.any():
                raise ValueError(
                    f"{mask_path}: no annotated foreground pixel at all — "
                    "broken install or id-convention drift."
                )
            instance = GTInstance(
                label=names[class_idx],
                box_xywh_norm=tight_box_xywh_norm(fg),
                mask=fg,
            )
        else:
            # Header-only read: PIL lazily parses dimensions without decoding.
            with Image.open(image_path) as im:
                w, h = im.size
            instance = GTInstance(
                label=names[class_idx], box_xywh_norm=(0.0, 0.0, 1.0, 1.0)
            )

        samples.append(
            EvalSample(
                # image_id keeps the ImageNet-S (dst) wnid — the ground-truth
                # class — plus the unique val stem; the runner parses it back.
                image_id=dst.rsplit(".", 1)[0],
                image_path=str(image_path),
                width=w,
                height=h,
                instances=[instance],
            )
        )
    if fallback_ids:
        logger.warning(
            "%d/%d ImageNet-S masks carry no pixel of their own class id "
            "(label/mask disagreement); used the union of all annotated "
            "foreground pixels as the spatial prior (first: %s).",
            len(fallback_ids), len(samples), fallback_ids[:3],
        )
    return samples, names
