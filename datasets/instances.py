"""Shared shapes for dataset *instance views* — per-image GT geometry + labels.

An instance view is the second kind of dataset access next to the classic
``BaseDataset`` ``(path, label)`` contract: benchmarks that need raw
per-instance geometry — original-resolution boxes and decoded masks — plus the
candidate label vocabulary load through a view registered in
``datasets.factory`` (``get_dataset_view(dataset, "instances")``) instead of
forcing geometry into the tuple contract. Everything is normalised into the
same :class:`EvalSample` / :class:`GTInstance` shape so per-task eval loops
stay dataset-agnostic.

The per-dataset loaders live next to their datasets
(``datasets/saco_gold/instances.py``, ``datasets/coco_instances/instances.py``)
and return ``(samples, vocab)`` where ``vocab`` is the dataset-global
recognition vocabulary: COCO's 80 category names, and for SACo-Gold the union
of positive labels across the split (the fallback candidate set for images
without hard negatives). Image-level consumers load with ``load_masks=False``
— labels only, no ``pycocotools`` decode cost — and read ``positive_labels`` /
``negative_labels`` / ``candidate_labels``; geometry consumers get boxes and
masks from ``instances``.

Coordinate conventions:

- ``GTInstance.box_xywh_norm`` — ``(x, y, w, h)`` normalised to ``[0, 1]`` by the
  original image size. SACo-Gold boxes are already normalised; COCO boxes are
  pixel ``xywh`` and divided by ``(W, H)`` on load.
- ``GTInstance.mask`` — boolean ``(H, W)`` array in the *original* image frame
  (or ``None`` when no segmentation is present / ``load_masks=False``).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

logger = logging.getLogger(__name__)


@dataclass
class GTInstance:
    """One annotated object instance.

    ``label`` is the canonical/display label — what every existing consumer
    (detection, region_multilabel, viz) uses, and what must be in the candidate
    set for the instance to be scored at all. ``extra_labels`` holds *additional*
    admissible labels for the same physical region; only ``region_recognition``
    reads them, as the admissible set ``[label, *extra_labels]`` for its
    ReaL-style "any of these counts as correct" scoring. Every other task ignores
    ``extra_labels`` and keeps single-label semantics, so COCO / SACo-Gold (one
    true name per box, ``extra_labels=[]``) are completely unaffected.

    Two things populate it, both ReImageNet-only (see
    :func:`evaluation.dense.reimagenet_boxes.loader.load_reimagenet_boxes`):

    * **Co-occurring box labels.** ReImageNet annotates 434 boxes with several
      valid classes at once, and taking only ``labels[0]`` scored a model saying
      "tusker" WRONG on a box annotated ``[African elephant, tusker]`` (the
      classic un-listed ImageNet ambiguities: elephant/tusker 104x, dishrag/wool
      51x, monitor/screen 43x, tabby/tiger cat 42x).
    * **Equivalent classes (opt-in).** ImageNet-1k ships genuine duplicate ids
      that ReImageNet enumerates (``class_update_config.json`` -> ``eq_classes``:
      laptop=620/681, husky=248/250, ...); with the loader's ``expand_equivalents``
      flag, predicting the sibling id of the annotated one is credited too.
    """

    label: str                              # canonical/display class name
    box_xywh_norm: tuple[float, float, float, float]  # normalised xywh in [0, 1]
    mask: np.ndarray | None = None          # bool (H, W) in original image frame
    iscrowd: bool = False
    extra_labels: list[str] = field(default_factory=list)  # additional admissible names

    def masked_candidate_cols(self, cidx: dict[str, int]) -> list[int]:
        """Candidate columns to mask out of THIS region's score row (never the GT).

        A per-region extension point for candidates that are *not fair distractors*.
        The base masks nothing — SACo-Gold / COCO candidate sets are
        mutually exclusive by construction. Visual Genome overrides it (see
        :class:`evaluation.dense.visual_genome.schema.VGInstance`), whose candidate
        set includes the image's own co-present concepts. The region-recognition
        runner calls this per region, so a dataset with a different masking rule
        overrides one method instead of the shared runner growing a branch.

        Args:
            cidx: candidate label → column index for this image.

        Returns:
            Column indices to set to ``-inf`` before ranking (empty here).
        """
        return []


class LazyMaskGTInstance(GTInstance):
    """A :class:`GTInstance` that decodes its mask ON ACCESS and never retains it.

    WHY: the loaders used to decode every GT mask up front, so a whole split's
    decoded masks stayed resident for the entire run. SACo-Gold's ``sa1b`` and
    ``fg_food`` splits (~30k masks over high-res images) blew past a 64 GB job and
    the scheduler killed the shard — the maphead eval silently lost sa1b/fg_food/objectnet
    that way. Keeping the COMPRESSED source (an RLE string / polygon list) and
    decoding on demand makes the resident cost O(1 mask) instead of O(all masks).

    ``mask`` stays a plain attribute read (``instance.mask``), so every consumer —
    ``region_source.resolve_region``, the patch-bag builders, viz — is unchanged
    and ``isinstance(x, GTInstance)`` still holds.

    COST: one decode per access. That is fine for the region tasks, which read the
    mask once per instance to build its patch bag and then cache the bag
    (:meth:`evaluation.dense.cache.FeatureCache.region_indices`). Code that reads
    ``.mask`` repeatedly in a loop should bind it to a local first — and
    :meth:`__repr__` is overridden so logging an instance never decodes.
    """

    def __init__(self, label, box_xywh_norm, *, segmentation, height, width,
                 image_id=None, iscrowd=False, extra_labels=None):
        self._seg = segmentation
        self._h, self._w = int(height), int(width)
        self._image_id = image_id
        super().__init__(
            label=label, box_xywh_norm=box_xywh_norm, mask=None,
            iscrowd=iscrowd, extra_labels=list(extra_labels or []),
        )

    @property
    def mask(self):
        pinned = self.__dict__.get("_pinned_mask")
        if pinned is not None:
            return pinned
        if self._seg is None:
            return None
        return decode_segmentation(self._seg, self._h, self._w, image_id=self._image_id)

    @mask.setter
    def mask(self, value):
        # The dataclass __init__ assigns mask=None (a no-op here). A real array
        # means a caller deliberately pinned one — honour it and stop decoding.
        self.__dict__["_pinned_mask"] = value

    def __repr__(self) -> str:  # never decode just to log
        return (f"LazyMaskGTInstance(label={self.label!r}, "
                f"box_xywh_norm={self.box_xywh_norm!r}, iscrowd={self.iscrowd!r})")


@dataclass
class EvalSample:
    """One image with its ground-truth instances and hard-negative labels.

    ``negative_labels`` are concepts verified *absent* from the image (SACo-Gold
    hard negatives — plausible-but-not-present phrases). They carry no geometry;
    a model should *not* fire on them, so they drive the false-positive metrics.
    COCO has none (``negative_labels=[]``).
    """

    image_id: int | str
    image_path: str
    width: int
    height: int
    instances: list[GTInstance]
    negative_labels: list[str] = field(default_factory=list)

    @classmethod
    def image_level(
        cls,
        image_id: int | str,
        image_path: str,
        positive_labels: list[str],
        negative_labels: list[str] | None = None,
    ) -> "EvalSample":
        """Label-only sample (no geometry) for image-level consumers.

        Each positive label becomes a full-image instance so ``positive_labels``
        derives as usual; ``width``/``height`` are unset (only mask consumers
        need them, and there are no masks here).
        """
        instances = [
            GTInstance(label=lab, box_xywh_norm=(0.0, 0.0, 1.0, 1.0))
            for lab in positive_labels
        ]
        return cls(
            image_id=image_id, image_path=str(image_path), width=0, height=0,
            instances=instances, negative_labels=list(negative_labels or []),
        )

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    @property
    def uid(self) -> str:
        """THE identity of this sample — use it for every key, set and equality test.

        ``image_id`` is a *display* label and is dataset-local: SACo-Gold uses the
        bare file name (whose directory — ``images_metaclip/`` vs ``images_sa1b/`` —
        depends on the domain and is not in the name), COCO uses an integer from its
        own id space. Two datasets can therefore hand you the same ``image_id`` for
        different pictures. The path can't collide, and it is the equivalence the
        caches actually want: same file => same pixels => same tokens.
        """
        return self.image_path

    @property
    def positive_labels(self) -> list[str]:
        """Distinct GT (present) labels in this image (sorted, stable)."""
        return sorted({ins.label for ins in self.instances})

    # Back-compat alias: existing callers used ``.labels`` for present labels.
    labels = positive_labels

    def candidate_labels(
        self, global_vocab: list[str], *, allow_positive_only: bool = False,
    ) -> list[str]:
        """Per-image recognition/query candidate set.

        Three explicit branches (this used to diverge between two forked
        implementations — keep it single-sourced):

        1. The image carries hard negatives (SACo-Gold) → candidates are its
           present + absent phrases (a curated, genuinely hard set).
        2. Otherwise a non-empty ``global_vocab`` (COCO's 80 classes; SACo's
           union-of-positives) is the candidate set.
        3. With neither, ``allow_positive_only=True`` falls back to the image's
           own positives — only the image-level multilabel runner opts in
           (scoring positives-vs-positives is still a meaningful ranking
           there). Everywhere else this RAISES: an empty candidate set would
           silently drop the image from every task (a former silent-drop
           bug) — pass a non-empty vocabulary instead (both loaders return
           one).

        The result is DEDUPLICATED (order-preserving). ImageNet-1k has class ids
        that share a name — ``missile`` is both 657 and 744, ``sunglasses`` both
        836 and 837 — and this stack identifies a class by its NAME: the same
        string embeds to the same text feature, so two such columns are the same
        query twice. Left in, they tie on every image, and every task here maps a
        GT name back to a column through a ``{name: col}`` dict, which keeps only
        the LAST of them — so the argmax lands on the first twin while the GT
        points at the second and the model is scored WRONG on those classes no
        matter what it says. One column per distinct query is the only coherent
        reading; it makes ReImageNet a 998-way task, which is what it actually is.
        """
        if self.negative_labels:
            return sorted(set(self.positive_labels) | set(self.negative_labels))
        if global_vocab:
            return list(dict.fromkeys(global_vocab))   # dedup, order-preserving
        if allow_positive_only:
            return list(dict.fromkeys(self.positive_labels))
        raise ValueError(
            f"image {self.image_id!r}: no candidate labels — no hard negatives "
            "and an empty global vocabulary. Pass the loader-returned vocab "
            "(or opt in to allow_positive_only for rank-only consumers)."
        )

    def union_mask(self, label: str | None = None) -> np.ndarray | None:
        """Boolean OR of instance masks (optionally only those of ``label``)."""
        masks = [
            ins.mask
            for ins in self.instances
            if ins.mask is not None and (label is None or ins.label == label)
        ]
        if not masks:
            return None
        out = np.zeros((self.height, self.width), dtype=bool)
        for m in masks:
            out |= m
        return out


# A mask frame that is a *pure rescale* of the image frame keeps its aspect ratio;
# the 24 known SACo-Gold cases are exact rescales (e.g. 1200/795 = 1.509 vs
# 900/596 = 1.510). A width/height swap or a genuinely foreign frame lands far
# outside this tolerance and must fail rather than be silently stretched.
_MASK_ASPECT_TOL = 0.02


def _conform_mask(
    mask: np.ndarray, height: int, width: int, *, image_id: Any = None
) -> np.ndarray:
    """Resample a decoded mask onto the image's ``(height, width)`` frame.

    A compressed RLE carries its own ``size`` header and can only be decoded at
    that size, but a handful of SACo-Gold annotations were encoded against a
    *different* resolution of the same picture than the one their image entry
    declares (24 of 20 144 in ``metaclip_a`` — 0.12%, same aspect ratio, just a
    different scale). Their masks then came out at e.g. ``(795, 1200)`` while the
    image is ``(596, 900)``, and ``EvalSample.union_mask`` died OR-ing them
    together — the crash only surfaces on a full-split run, which is why the
    ``limit: 10`` default hid it.

    Only a *pure rescale* (matching aspect ratio) is a safe conform: nearest-
    neighbour keeps the result boolean and invents no label. A frame whose aspect
    ratio disagrees — a width/height swap, or a genuinely foreign annotation —
    would be anisotropically stretched into a spatially wrong mask that then flows
    into ``union_mask``/IoU as if it were valid GT, so it fails loudly instead.
    Every conform is logged (image id + both shapes) so a growing 0.12% cannot
    pass unnoticed.
    """
    if mask.shape == (height, width):
        return mask
    mh, mw = mask.shape
    ar_mask, ar_img = mw / mh, width / height
    if abs(ar_mask - ar_img) > _MASK_ASPECT_TOL * ar_img:
        raise ValueError(
            f"image {image_id!r}: mask frame {mask.shape} is not a pure rescale "
            f"of the image frame {(height, width)} (aspect {ar_mask:.3f} vs "
            f"{ar_img:.3f}); refusing to anisotropically stretch it into GT."
        )
    logger.warning(
        "conforming mask for image %r: %s -> %s (pure rescale, aspect %.3f)",
        image_id, mask.shape, (height, width), ar_img,
    )
    resized = Image.fromarray(mask).resize((width, height), Image.NEAREST)
    return np.array(resized, dtype=bool)


def decode_segmentation(
    seg: Any, height: int, width: int, *, image_id: Any = None
) -> np.ndarray | None:
    """Decode a COCO ``segmentation`` field (RLE dict or polygon list) to a mask.

    Handles the three forms found in the wild:
    - compressed RLE dict with a ``str`` ``counts`` (SACo-Gold, COCO crowds),
    - uncompressed RLE dict with a ``list`` ``counts``,
    - polygon list (standard COCO instance masks).

    The result is always ``(height, width)``: a compressed RLE decodes at its own
    ``size`` header, which a few annotations disagree with, so it is resampled onto
    the image frame (see :func:`_conform_mask`, which fails fast on a non-rescale
    frame rather than distort it). Every caller ORs, indexes and crops these against
    the image's own geometry, so a mask in a foreign frame is never usable — conform
    once here rather than defensively at each consumer. ``image_id`` is threaded
    only for the conform log / error message.
    """
    if seg is None:
        return None
    if isinstance(seg, dict):
        counts = seg.get("counts")
        if isinstance(counts, list):
            rle = coco_mask.frPyObjects(seg, height, width)
        else:
            # pycocotools wants bytes for the compressed counts string.
            counts_b = counts.encode("ascii") if isinstance(counts, str) else counts
            rle = {"size": [int(seg["size"][0]), int(seg["size"][1])], "counts": counts_b}
        return _conform_mask(
            coco_mask.decode(rle).astype(bool), height, width, image_id=image_id
        )
    if isinstance(seg, list) and seg:
        rles = coco_mask.frPyObjects(seg, height, width)
        return _conform_mask(
            coco_mask.decode(coco_mask.merge(rles)).astype(bool),
            height, width, image_id=image_id,
        )
    return None


def take_subset(items: list, limit: int, seed: int) -> list:
    """Deterministic shuffle-and-truncate (``limit < 0`` keeps everything)."""
    if limit is not None and limit >= 0 and len(items) > limit:
        rng = random.Random(seed)
        items = list(items)
        rng.shuffle(items)
        items = items[:limit]
    return items
