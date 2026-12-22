"""Hierarchy-crops sample construction.

The crop / caption / hierarchy logic lives here, separate from the dataset
wrapper and the collator: it depends only on PIL and the typed
``objects_parts_structured`` annotation — no torch, no dataset plumbing, no I/O.
:class:`~datasets.hierarchy_crops.hierarchy_crops.HierarchyCrops` calls
:func:`build_sample` per image; the training collator consumes the result.

A *sample* is a global image + caption plus up to ``n_crops`` region crops,
each carrying its hierarchy-augmented local captions and (optionally) hard
negatives and per-level confidences. See :func:`build_sample` for the dict.

This module owns config (:class:`HierarchyConfig`), object selection, and the
final sample assembly. The two sub-systems it orchestrates live alongside it and
are re-exported here for backward compatibility:

- :mod:`datasets.hierarchy_crops.sample_geometry` — box expand/clamp + pixel math.
- :mod:`datasets.hierarchy_crops.sample_captions` — hierarchy levels + caption
  rendering (``compose_attribute_caption``, ``captions_for``,
  ``normalize_label_level``, ...).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image

from datasets.api_schema.objects_parts_structured.types import (
    ImageAnnotation,
    ObjectAnnotation,
)
from datasets.hierarchy_crops.sample_captions import (
    _AUGMENT_MODE,
    _clean_kinded,
    captions_for,
    compose_attribute_caption,
    hard_negatives,
    hierarchy_levels,
    hierarchy_levels_kinded,
    normalize_label_level,
)
from datasets.hierarchy_crops.sample_geometry import box_to_pixels, expand_box_norm
from util.boxes import object_norm_box

# Re-exported so ``from datasets.hierarchy_crops.sample import ...`` keeps
# resolving the names that moved into the sub-modules.
__all__ = [
    "HierarchyConfig",
    "build_sample",
    "select_objects",
    "expand_box_norm",
    "box_to_pixels",
    "compose_attribute_caption",
    "captions_for",
    "normalize_label_level",
    "hierarchy_levels",
    "hierarchy_levels_kinded",
    "hard_negatives",
]

_CROP_SELECT = ("top", "random", "saliency_weighted")
_CAPTION_SOURCE = ("template", "brief", "attributes")
_SWAP_LEVELS = ("all", "coarser_basic", "basic_finer", "basic")
_BOX_SOURCE = ("annotation", "refined")


@dataclass
class HierarchyConfig:
    """Knobs for sample construction (mirrors the ``hierarchy:`` config block)."""

    # crop selection
    n_crops: int = 4                  # K: target crops/image; actual = min(N, K); <0 ⇒ all
    crop_select: str = "top"          # "top" | "random" | "saliency_weighted"
    min_salience: float = 0.0         # drop objects below this before selecting

    # crop box source + expansion (clamped to image bounds)
    box_source: str = "annotation"    # "annotation" (LLM box) | "refined" (SAM-refined
                                      #   box; needs data.refinement_root, falls back to
                                      #   the annotation box per-object when absent)
    box_expand: float = 1.2           # 1.0 = tight; >1 grows around the centre

    # local caption
    caption_template: str = "This is a photo of {article}{label}."
    caption_source: str = "brief"  # "template" | "brief" | "attributes"
    strip_brief_location: bool = False  # caption_source="brief": drop the brief's
                                        # image-location clause (datasets.brief_loc_postproc)
    augment_mode: str = "sample"      # "basic" | "all" | "sample"
    swap_levels: str = "all"          # "all" | "coarser_basic" | "basic_finer" | "basic"
    attr_field_prob: float = 0.5      # P(include each eligible field) when caption_source=attributes + augment_mode=sample
    sample_label_level: bool | str = False  # noun level: false/basic | true/sample | finer | finest

    # optional signals
    include_hard_negatives: bool = False
    include_confidence: bool = False

    # global (full-image) caption override: path to a caption_rewrite JSONL
    # ({"annotation_key": ..., "rewritten_caption": ...} per line). Loaded and
    # applied by HierarchyCrops (not build_sample); None = use the annotation's
    # own image_summary as the global caption.
    global_caption_override: str | None = None

    def __post_init__(self) -> None:
        self._validate_choices()

    def _validate_choices(self) -> None:
        """Fail fast on any out-of-range enum-style field."""
        for field, value, allowed in (
            ("crop_select", self.crop_select, _CROP_SELECT),
            ("augment_mode", self.augment_mode, _AUGMENT_MODE),
            ("caption_source", self.caption_source, _CAPTION_SOURCE),
            ("swap_levels", self.swap_levels, _SWAP_LEVELS),
            ("box_source", self.box_source, _BOX_SOURCE),
        ):
            if value not in allowed:
                raise ValueError(f"{field}={value!r} invalid; expected one of {allowed}")
        if not 0.0 <= self.attr_field_prob <= 1.0:
            raise ValueError(
                f"attr_field_prob={self.attr_field_prob!r} invalid; expected 0.0..1.0"
            )
        normalize_label_level(self.sample_label_level)  # fail fast on bad value


# --------------------------------------------------------------------------- #
# Object selection
# --------------------------------------------------------------------------- #
def select_objects(
    ann: ImageAnnotation, cfg: HierarchyConfig, rng: random.Random
) -> list[ObjectAnnotation]:
    """Pick min(N, K) objects per ``crop_select`` (``n_crops < 0`` ⇒ all)."""
    pool = [o for o in ann.objects if o.salience >= cfg.min_salience]
    k = len(pool) if cfg.n_crops < 0 else min(cfg.n_crops, len(pool))
    if k == 0:
        return []
    if cfg.crop_select == "top":
        return sorted(pool, key=lambda o: (-o.salience, o.id))[:k]
    if cfg.crop_select == "random":
        return rng.sample(pool, k)
    return _weighted_sample_no_replace(pool, [max(o.salience, 1e-6) for o in pool], k, rng)


def _weighted_sample_no_replace(items, weights, k, rng):
    items, weights, picked = list(items), list(weights), []
    for _ in range(k):
        chosen = rng.choices(range(len(items)), weights=weights, k=1)[0]
        picked.append(items.pop(chosen))
        weights.pop(chosen)
    return picked


# --------------------------------------------------------------------------- #
# Sample assembly
# --------------------------------------------------------------------------- #
# The refined-else-annotation box resolution is util.boxes.object_norm_box —
# the same source the OWL detection collator uses, so crops and the detector
# crop from the same boxes. Crops keep the raw (unclamped) box; the pixel-rect
# validity check below handles degenerate cases.
_object_norm_box = object_norm_box


def build_sample(
    image: Image.Image,
    ann: ImageAnnotation,
    cfg: HierarchyConfig,
    refinement=None,
) -> dict:
    """Assemble the {global image+caption, crops} sample for one image.

    Returns a dict::

        {
          "image":          PIL.Image (the global image, unmodified),
          "global_caption": str | None,
          "scene_context":  str | None,
          "crops": [
            {
              "object_id": int, "basic_label": str, "salience": float,
              "attributes": Attributes,   # typed API attributes (for reports)
              "brief_description": str,
              "bbox_tight_xyxy": (x0,y0,x1,y1), "bbox_xyxy": (x0,y0,x1,y1),
              "image": PIL.Image (crop of bbox_xyxy),
              "hierarchy": [(label, conf|None), ...],   # broadest -> finest
              "captions": [str, ...],                   # augmented local captions
              "hard_negatives": [{"label","reason","caption"}, ...],
            }, ...
          ],
        }

    The crop image is left as PIL here; the dataset wrapper applies any
    torchvision transform (it owns the model input size).

    Sampling (``crop_select=random``/``saliency_weighted`` or
    ``augment_mode=sample``) uses the global :mod:`random` module, so every call
    draws fresh — re-visiting an image during training yields different
    crops/captions. Run-level reproducibility comes from the global/worker RNG
    seed, as with torchvision transforms; eval is reproducible because eval
    configs (``top`` + ``all``/``basic``) don't sample at all.
    """
    rng = random
    w, h = image.size
    crops = []
    for obj in select_objects(ann, cfg, rng):
        norm_box = _object_norm_box(obj, refinement, cfg.box_source)
        tight = box_to_pixels(norm_box, w, h)
        expanded = box_to_pixels(expand_box_norm(norm_box, cfg.box_expand), w, h)
        ex0, ey0, ex1, ey1 = expanded
        if ex1 <= ex0 or ey1 <= ey0:
            continue
        levels = _clean_kinded(hierarchy_levels_kinded(obj))
        crops.append({
            "object_id": obj.id,
            "basic_label": obj.basic_label,
            "attributes": obj.attributes,
            "salience": obj.salience,
            "brief_description": obj.brief_description,
            "bbox_tight_xyxy": tight,
            "bbox_xyxy": expanded,
            "image": image.crop(expanded),
            "hierarchy": [(l, c if cfg.include_confidence else None) for l, c, _ in levels],
            "captions": captions_for(obj, cfg, rng, kinded=levels),
            "hard_negatives": hard_negatives(obj, cfg) if cfg.include_hard_negatives else [],
        })
    return {
        "image": image,
        "global_caption": ann.image_summary,
        "scene_context": ann.scene_context,
        "crops": crops,
    }
