"""Frozen dataclasses mirroring the ``objects_parts_structured`` JSON schema.

One dataclass per node in the schema. All collections are tuples (immutable).
The top-level :class:`ImageAnnotation` carries the original parsed dict on
``raw`` as an escape hatch for fields the typed surface does not yet expose.

Schema reference:
    strap/schema.json
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator


# ---------------------------------------------------------------------------
# Leaf / small composite types
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LabelConfidence:
    """A label with its visual-certainty score (used inside Hierarchy)."""
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Hierarchy:
    """Variable-depth naming hierarchy above and below the basic label."""
    coarser_levels: tuple[LabelConfidence, ...]
    basic_confidence: float
    finer_levels: tuple[LabelConfidence, ...]
    confidence_note: str | None


@dataclass(frozen=True, slots=True)
class Rendition:
    """Set when an object depicts something rather than being the real thing."""
    medium: str
    depicts: str


@dataclass(frozen=True, slots=True)
class Confusable:
    """Plausible alternative class with reasoning.

    Schema field ``class`` is exposed here as ``label`` (``class`` is a Python
    keyword); the original key is preserved on :attr:`ImageAnnotation.raw`.
    """
    label: str
    reason: str


@dataclass(frozen=True, slots=True)
class ContextTypicality:
    is_typical_context: bool
    context_note: str | None


@dataclass(frozen=True, slots=True)
class Location:
    anchor_point: tuple[float, float]
    bounding_box: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Attributes:
    colors: tuple[str, ...]
    materials: tuple[str, ...]
    pose_or_state: str | None
    size_cue: str | None
    expression: str | None
    markings: tuple[str, ...]
    clothing: tuple[str, ...]
    condition: str | None
    other: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AssociatedItem:
    """Item worn, carried, mounted, etc. on an object — not a structural part.

    ``relation`` is one of: ``worn_on``, ``carried_on``, ``carried_in_hand``,
    ``mounted_on``, ``attached_to``, ``tied_to``, ``held_by``.
    """
    item: str
    relation: str
    covers: tuple[str, ...]
    object_id: int | None


@dataclass(frozen=True, slots=True)
class ObjectTextSpan:
    """Readable text on a specific object."""
    text: str
    location_on_object: str | None
    legibility: str  # 'clear' | 'partial' | 'uncertain'


@dataclass(frozen=True, slots=True)
class GlobalTextSpan:
    """Readable text not tied to a specific object."""
    text: str
    location: str | None
    legibility: str


@dataclass(frozen=True, slots=True)
class Direction:
    from_object_id: int | None
    to_object_id: int | None
    is_directional: bool


@dataclass(frozen=True, slots=True)
class Interaction:
    object_ids: tuple[int, ...]
    kind: str
    direction: Direction
    note: str | None


@dataclass(frozen=True, slots=True)
class UncertainItem:
    description: str
    possible_classes: tuple[str, ...]
    reason: str | None


# ---------------------------------------------------------------------------
# Object
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ObjectAnnotation:
    """A single detected object."""
    id: int
    basic_label: str
    salience: float
    brief_description: str
    visibility: str
    location: Location
    bounding_description: str | None
    count: int
    group_id: int | None
    occluded_by_id: int | None
    rendition: Rendition | None
    hierarchy: Hierarchy | None
    confusable_with: tuple[Confusable, ...]
    context_typicality: ContextTypicality | None
    intrinsic_parts: tuple[str, ...]
    associated_items: tuple[AssociatedItem, ...]
    attributes: Attributes
    text_on_object: tuple[ObjectTextSpan, ...]
    recognition_requires_text: bool
    recognition_requires_context: bool
    #: Natural-order noun phrase for the region ("soothing shade of green
    #: paint"). Populated by the grounded-concepts converter (pipeline B);
    #: None for qwen/gpt object_parts records (pipeline A), which have no
    #: equivalent field.
    noun_phrase: str | None = None

    @property
    def bounding_box(self) -> tuple[float, float, float, float]:
        return self.location.bounding_box

    @property
    def anchor_point(self) -> tuple[float, float]:
        return self.location.anchor_point

    @property
    def is_salient(self) -> bool:
        """True when salience >= 0.5 (schema's salient-object threshold)."""
        return self.salience >= 0.5

    def box_pixels(self, image_w: int, image_h: int) -> tuple[int, int, int, int]:
        """Bounding box in pixel coordinates (rounded to int)."""
        x0, y0, x1, y1 = self.bounding_box
        return (
            round(x0 * image_w),
            round(y0 * image_h),
            round(x1 * image_w),
            round(y1 * image_h),
        )

    def anchor_pixels(self, image_w: int, image_h: int) -> tuple[int, int]:
        x, y = self.anchor_point
        return round(x * image_w), round(y * image_h)

    def all_labels(self) -> tuple[str, ...]:
        """Coarser labels + basic + finer labels, top-down (broadest → finest).

        Returns just ``(basic_label,)`` for low-salience objects (no hierarchy).
        """
        if self.hierarchy is None:
            return (self.basic_label,)
        coarser = tuple(lc.label for lc in reversed(self.hierarchy.coarser_levels))
        finer = tuple(lc.label for lc in self.hierarchy.finer_levels)
        return coarser + (self.basic_label,) + finer


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ImageAnnotation:
    """Top-level annotation for a single image."""
    image_summary: str | None
    scene_context: str | None
    objects: tuple[ObjectAnnotation, ...]
    interactions: tuple[Interaction, ...]
    global_text: tuple[GlobalTextSpan, ...]
    uncertain_items: tuple[UncertainItem, ...]
    raw: dict = field(repr=False, compare=False, default_factory=dict)
    _by_id: dict[int, ObjectAnnotation] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {o.id: o for o in self.objects})

    # ----- iteration / lookup -----

    def __iter__(self) -> Iterator[ObjectAnnotation]:
        return iter(self.objects)

    def __len__(self) -> int:
        return len(self.objects)

    def __contains__(self, object_id: object) -> bool:
        return object_id in self._by_id

    def get(self, object_id: int) -> ObjectAnnotation:
        """Return the object with this id, raising :class:`KeyError` if absent."""
        try:
            return self._by_id[object_id]
        except KeyError:
            raise KeyError(
                f"object_id {object_id} not in annotation "
                f"(known ids: {sorted(self._by_id)})"
            ) from None

    def find(self, object_id: int) -> ObjectAnnotation | None:
        """Soft variant of :meth:`get` — returns ``None`` when absent."""
        return self._by_id.get(object_id)

    # ----- bulk views -----

    def by_label(self, basic_label: str) -> tuple[ObjectAnnotation, ...]:
        """All objects whose ``basic_label`` matches exactly (case-sensitive)."""
        return tuple(o for o in self.objects if o.basic_label == basic_label)

    def salient(self, threshold: float = 0.5) -> tuple[ObjectAnnotation, ...]:
        """Objects with ``salience >= threshold`` (default 0.5, matches schema)."""
        return tuple(o for o in self.objects if o.salience >= threshold)

    def groups(self) -> dict[int, tuple[ObjectAnnotation, ...]]:
        """Map ``group_id`` → objects sharing that id (excludes ungrouped objects)."""
        grouped: dict[int, list[ObjectAnnotation]] = {}
        for o in self.objects:
            if o.group_id is not None:
                grouped.setdefault(o.group_id, []).append(o)
        return {gid: tuple(objs) for gid, objs in grouped.items()}

    def boxes_xyxy(
        self, *, image_size: tuple[int, int] | None = None
    ) -> dict[int, tuple[float, float, float, float] | tuple[int, int, int, int]]:
        """Map ``object_id`` → bounding box.

        Normalised (0–1) by default. When ``image_size=(w, h)`` is given,
        boxes are returned in pixel coordinates (int).
        """
        if image_size is None:
            return {o.id: o.bounding_box for o in self.objects}
        w, h = image_size
        return {o.id: o.box_pixels(w, h) for o in self.objects}

    # ----- relationships -----

    @property
    def relationships(self) -> tuple[Interaction, ...]:
        """Alias for :attr:`interactions` (familiar scene-graph term)."""
        return self.interactions

    def interactions_of(self, object_id: int) -> tuple[Interaction, ...]:
        """All interactions that include ``object_id``."""
        return tuple(i for i in self.interactions if object_id in i.object_ids)

    # ----- per-object convenience -----

    def get_parts(self, object_id: int) -> tuple[str, ...]:
        """``intrinsic_parts`` of the given object (empty for low-salience)."""
        return self.get(object_id).intrinsic_parts

    def get_attributes(self, object_id: int) -> Attributes:
        return self.get(object_id).attributes

    def get_associated_items(self, object_id: int) -> tuple[AssociatedItem, ...]:
        return self.get(object_id).associated_items
