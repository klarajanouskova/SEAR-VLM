"""Typed, serializable refinement artifact (one per image).

This is the on-disk schema written by the box-refinement export and read back by
:class:`datasets.refinement.RefinementSource`. Masks are stored as COCO RLE (see
:mod:`localization.mask_codec`) and decoded **lazily** — constructing a
``RefinedImage`` from JSON is cheap, and ``RefinedInstance.mask`` only runs the
RLE decode when a caller actually touches the pixels (a DataLoader attaching
hundreds of these per batch must not eagerly materialize every mask).

JSON shape::

    {"image_key": "...", "image_size": [w, h], "strategy": "basic",
     "refine_config": { ...thresholds/weights/sam_model_id... },
     "objects": [
       {"object_id": 12, "basic_label": "person", "source": "sam",
        "is_crowd": true, "count": 5, "prompt": "person", "level": "basic",
        "llm_box": [..], "anchor": [..], "box": [..],   # box = union if crowd
        "instances": [
          {"bbox": [..], "sam_score": 0.91, "iou": 0.7, "mask_precision": 0.95,
           "anchor_inside": true, "mask": {"size": [h, w], "counts": "<rle>"}}]}]}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from localization.mask_codec import decode_mask, encode_mask
from localization.refine import LocalizationResult


@dataclass(frozen=True, slots=True)
class RefinedInstance:
    """One segmented instance. ``mask`` decodes the RLE lazily on access."""
    bbox: tuple[int, int, int, int]
    sam_score: float
    iou: float
    mask_precision: float
    anchor_inside: bool
    rle: dict  # {"size": [h, w], "counts": "<base64>"}

    @property
    def mask(self) -> np.ndarray:
        """Boolean (H, W) mask, decoded from RLE on each access."""
        return decode_mask(self.rle)

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "sam_score": self.sam_score,
            "iou": self.iou,
            "mask_precision": self.mask_precision,
            "anchor_inside": self.anchor_inside,
            "mask": self.rle,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RefinedInstance":
        return cls(
            bbox=tuple(d["bbox"]),
            sam_score=float(d["sam_score"]),
            iou=float(d["iou"]),
            mask_precision=float(d["mask_precision"]),
            anchor_inside=bool(d["anchor_inside"]),
            rle=d["mask"],
        )


@dataclass(frozen=True, slots=True)
class RefinedObject:
    """Refinement for one annotation object.

    ``box`` is the refined extent: the union of instance boxes for a crowd
    (``is_crowd``), the primary instance box for a single object, or the LLM box
    when nothing was localized (``source == "llm_fallback"``, empty
    ``instances``).
    """
    object_id: int
    basic_label: str
    source: str               # "sam" | "sam_box" | "llm_fallback"
    is_crowd: bool
    count: int
    prompt: str
    level: str
    llm_box: tuple[int, int, int, int]
    anchor: tuple[int, int]
    box: tuple[int, int, int, int]
    instances: tuple[RefinedInstance, ...]
    # On an ``llm_fallback``, the best-scoring SAM candidate that was found but
    # not accepted (off-box / sub-threshold). Persisted for inspection/recovery;
    # ``None`` when a refinement was accepted. Optional in older sidecars.
    rejected: RefinedInstance | None = None

    def to_dict(self) -> dict:
        return {
            "object_id": self.object_id,
            "basic_label": self.basic_label,
            "source": self.source,
            "is_crowd": self.is_crowd,
            "count": self.count,
            "prompt": self.prompt,
            "level": self.level,
            "llm_box": list(self.llm_box),
            "anchor": list(self.anchor),
            "box": list(self.box),
            "instances": [inst.to_dict() for inst in self.instances],
            "rejected": self.rejected.to_dict() if self.rejected is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RefinedObject":
        rejected = d.get("rejected")
        return cls(
            object_id=int(d["object_id"]),
            basic_label=d["basic_label"],
            source=d["source"],
            is_crowd=bool(d["is_crowd"]),
            count=int(d["count"]),
            prompt=d["prompt"],
            level=d["level"],
            llm_box=tuple(d["llm_box"]),
            anchor=tuple(d["anchor"]),
            box=tuple(d["box"]),
            instances=tuple(RefinedInstance.from_dict(i) for i in d["instances"]),
            rejected=RefinedInstance.from_dict(rejected) if rejected else None,
        )

    @staticmethod
    def _instance_from_candidate(c) -> "RefinedInstance":
        return RefinedInstance(
            bbox=tuple(int(v) for v in c.bbox),
            sam_score=c.sam_score,
            iou=c.iou,
            mask_precision=c.mask_precision,
            anchor_inside=c.anchor_inside,
            rle=encode_mask(c.mask),
        )

    @classmethod
    def from_result(cls, res: LocalizationResult) -> "RefinedObject":
        """Build from a :class:`~localization.refine.LocalizationResult`,
        encoding each kept instance mask (and any rejected candidate) to RLE."""
        chosen = res.chosen
        instances = tuple(cls._instance_from_candidate(c) for c in res.instances)
        return cls(
            object_id=res.object_id,
            basic_label=res.basic_label,
            source=res.source,
            is_crowd=res.is_crowd,
            count=res.count,
            prompt=chosen.prompt if chosen is not None else "",
            level=chosen.level if chosen is not None else "",
            llm_box=tuple(int(v) for v in res.llm_box),
            anchor=tuple(int(v) for v in res.anchor),
            box=tuple(int(v) for v in res.final_box),
            instances=instances,
            rejected=(cls._instance_from_candidate(res.rejected)
                      if res.rejected is not None else None),
        )


@dataclass(frozen=True, slots=True)
class RefinedImage:
    """Refinement artifact for a whole image."""
    image_key: str
    image_size: tuple[int, int]   # (w, h)
    strategy: str
    refine_config: dict
    objects: tuple[RefinedObject, ...]
    _by_id: dict[int, RefinedObject] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {o.object_id: o for o in self.objects})

    def __iter__(self) -> Iterator[RefinedObject]:
        return iter(self.objects)

    def __len__(self) -> int:
        return len(self.objects)

    def find(self, object_id: int) -> RefinedObject | None:
        """Refinement for *object_id*, or ``None`` if absent."""
        return self._by_id.get(object_id)

    def to_dict(self) -> dict:
        return {
            "image_key": self.image_key,
            "image_size": list(self.image_size),
            "strategy": self.strategy,
            "refine_config": self.refine_config,
            "objects": [o.to_dict() for o in self.objects],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RefinedImage":
        return cls(
            image_key=d["image_key"],
            image_size=tuple(d["image_size"]),
            strategy=d.get("strategy", ""),
            refine_config=d.get("refine_config", {}),
            objects=tuple(RefinedObject.from_dict(o) for o in d["objects"]),
        )
