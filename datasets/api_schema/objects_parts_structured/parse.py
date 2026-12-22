"""Parser: raw dict → typed :class:`ImageAnnotation`.

Behaviour
---------
* **Strict by default** (``strict=True``): missing required keys raise
  :class:`AnnotationSchemaError`. Matches the project's fail-fast principle.
* **Lenient mode** (``strict=False``): missing required keys are filled with
  sensible empty defaults and a single warning is emitted per (path, key).
  Useful when sweeping over millions of files for analysis.
* **Unknown extra keys** are *always* downgraded to a warning (once per
  (path, key) pair across the process). Their values are preserved on
  :attr:`ImageAnnotation.raw`.
"""
from __future__ import annotations

import warnings
from typing import Any, Iterable

from datasets.api_schema.objects_parts_structured.types import (
    AssociatedItem,
    Attributes,
    Confusable,
    ContextTypicality,
    Direction,
    GlobalTextSpan,
    Hierarchy,
    ImageAnnotation,
    Interaction,
    LabelConfidence,
    Location,
    ObjectAnnotation,
    ObjectTextSpan,
    Rendition,
    UncertainItem,
)


class AnnotationSchemaError(ValueError):
    """Raised when a required schema field is missing or has the wrong shape."""

    def __init__(self, message: str, *, path: str = "", image_key: str | None = None):
        self.path = path
        self.image_key = image_key
        prefix_parts = []
        if image_key:
            prefix_parts.append(f"[{image_key}]")
        if path:
            prefix_parts.append(f"at {path}")
        prefix = " ".join(prefix_parts)
        super().__init__(f"{prefix}: {message}" if prefix else message)


# Single process-lifetime memo so we warn about each (path, key) only once.
_warned_keys: set[tuple[str, str]] = set()


def _warn_once(category: str, path: str, key: str, image_key: str | None) -> None:
    sentinel = (category, f"{path}.{key}")
    if sentinel in _warned_keys:
        return
    _warned_keys.add(sentinel)
    where = f"[{image_key}] " if image_key else ""
    warnings.warn(
        f"{where}{category} at {path or '<root>'}: {key!r}",
        stacklevel=3,
    )


# ---------------------------------------------------------------------------
# Field readers
# ---------------------------------------------------------------------------

_MISSING = object()


def _req(d: dict, key: str, *, path: str, image_key: str | None, strict: bool, default: Any) -> Any:
    """Read a required field. Raise (strict) or warn-and-default (lenient) if absent."""
    val = d.get(key, _MISSING)
    if val is _MISSING:
        msg = f"missing required key {key!r}"
        if strict:
            raise AnnotationSchemaError(msg, path=path, image_key=image_key)
        _warn_once("missing required key", path, key, image_key)
        return default
    return val


def _opt(d: dict, key: str, default: Any = None) -> Any:
    """Read an optional field — silently default if absent."""
    return d.get(key, default)


def _check_unknown_keys(d: dict, known: Iterable[str], *, path: str, image_key: str | None) -> None:
    extras = set(d) - set(known)
    for key in extras:
        _warn_once("unknown schema key", path, key, image_key)


# ---------------------------------------------------------------------------
# Per-node parsers
# ---------------------------------------------------------------------------

_LC_KEYS = ("label", "confidence")
_HIER_KEYS = ("coarser_levels", "basic_confidence", "finer_levels", "confidence_note")
_REND_KEYS = ("medium", "depicts")
_CONF_KEYS = ("class", "reason")
_CTX_KEYS = ("is_typical_context", "context_note")
_LOC_KEYS = ("anchor_point", "bounding_box")
_ATTR_KEYS = (
    "colors", "materials", "pose_or_state", "size_cue",
    "expression", "markings", "clothing", "condition", "other",
)
_AI_KEYS = ("item", "relation", "covers", "object_id")
_OTS_KEYS = ("text", "location_on_object", "legibility")
_GTS_KEYS = ("text", "location", "legibility")
_DIR_KEYS = ("from_object_id", "to_object_id", "is_directional")
_INTER_KEYS = ("object_ids", "kind", "direction", "note")
_UNC_KEYS = ("description", "possible_classes", "reason")
_OBJ_KEYS = (
    "id", "brief_description", "count", "group_id", "salience", "basic_label",
    "rendition", "recognition_requires_text", "recognition_requires_context",
    "hierarchy", "confusable_with", "context_typicality", "location",
    "bounding_description", "visibility", "occluded_by_id", "intrinsic_parts",
    "associated_items", "attributes", "text_on_object", "noun_phrase",
)
_ROOT_KEYS = (
    "image_summary", "scene_context", "objects", "interactions",
    "global_text", "uncertain_or_ambiguous_items",
)


def _parse_label_confidence(d: dict, *, path: str, image_key, strict) -> LabelConfidence:
    _check_unknown_keys(d, _LC_KEYS, path=path, image_key=image_key)
    return LabelConfidence(
        label=_req(d, "label", path=path, image_key=image_key, strict=strict, default=""),
        confidence=_req(d, "confidence", path=path, image_key=image_key, strict=strict, default=0.0),
    )


def _parse_hierarchy(d: dict | None, *, path: str, image_key, strict) -> Hierarchy | None:
    if d is None:
        return None
    _check_unknown_keys(d, _HIER_KEYS, path=path, image_key=image_key)
    coarser = _req(d, "coarser_levels", path=path, image_key=image_key, strict=strict, default=[])
    finer = _req(d, "finer_levels", path=path, image_key=image_key, strict=strict, default=[])
    return Hierarchy(
        coarser_levels=tuple(
            _parse_label_confidence(x, path=f"{path}.coarser_levels[{i}]", image_key=image_key, strict=strict)
            for i, x in enumerate(coarser)
        ),
        basic_confidence=_req(d, "basic_confidence", path=path, image_key=image_key, strict=strict, default=0.0),
        finer_levels=tuple(
            _parse_label_confidence(x, path=f"{path}.finer_levels[{i}]", image_key=image_key, strict=strict)
            for i, x in enumerate(finer)
        ),
        confidence_note=_opt(d, "confidence_note"),
    )


def _parse_rendition(d: dict | None, *, path, image_key, strict) -> Rendition | None:
    if d is None:
        return None
    _check_unknown_keys(d, _REND_KEYS, path=path, image_key=image_key)
    return Rendition(
        medium=_req(d, "medium", path=path, image_key=image_key, strict=strict, default=""),
        depicts=_req(d, "depicts", path=path, image_key=image_key, strict=strict, default=""),
    )


def _parse_confusable(d: dict, *, path, image_key, strict) -> Confusable:
    _check_unknown_keys(d, _CONF_KEYS, path=path, image_key=image_key)
    return Confusable(
        label=_req(d, "class", path=path, image_key=image_key, strict=strict, default=""),
        reason=_req(d, "reason", path=path, image_key=image_key, strict=strict, default=""),
    )


def _parse_context_typicality(d: dict | None, *, path, image_key, strict) -> ContextTypicality | None:
    if d is None:
        return None
    _check_unknown_keys(d, _CTX_KEYS, path=path, image_key=image_key)
    return ContextTypicality(
        is_typical_context=_req(d, "is_typical_context", path=path, image_key=image_key, strict=strict, default=False),
        context_note=_opt(d, "context_note"),
    )


def _parse_location(d: dict, *, path, image_key, strict) -> Location:
    _check_unknown_keys(d, _LOC_KEYS, path=path, image_key=image_key)
    anchor = _req(d, "anchor_point", path=path, image_key=image_key, strict=strict, default=[0.0, 0.0])
    bbox = _req(d, "bounding_box", path=path, image_key=image_key, strict=strict, default=[0.0, 0.0, 0.0, 0.0])
    if len(anchor) != 2:
        if strict:
            raise AnnotationSchemaError(
                f"anchor_point must have 2 elements, got {len(anchor)}",
                path=path, image_key=image_key,
            )
        anchor = (list(anchor) + [0.0, 0.0])[:2]
    if len(bbox) != 4:
        if strict:
            raise AnnotationSchemaError(
                f"bounding_box must have 4 elements, got {len(bbox)}",
                path=path, image_key=image_key,
            )
        bbox = (list(bbox) + [0.0, 0.0, 0.0, 0.0])[:4]
    return Location(
        anchor_point=(float(anchor[0]), float(anchor[1])),
        bounding_box=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
    )


def _parse_attributes(d: dict, *, path, image_key, strict) -> Attributes:
    _check_unknown_keys(d, _ATTR_KEYS, path=path, image_key=image_key)
    return Attributes(
        colors=tuple(_req(d, "colors", path=path, image_key=image_key, strict=strict, default=[])),
        materials=tuple(_req(d, "materials", path=path, image_key=image_key, strict=strict, default=[])),
        pose_or_state=_req(d, "pose_or_state", path=path, image_key=image_key, strict=strict, default=None),
        size_cue=_req(d, "size_cue", path=path, image_key=image_key, strict=strict, default=None),
        expression=_req(d, "expression", path=path, image_key=image_key, strict=strict, default=None),
        markings=tuple(_req(d, "markings", path=path, image_key=image_key, strict=strict, default=[])),
        clothing=tuple(_req(d, "clothing", path=path, image_key=image_key, strict=strict, default=[])),
        condition=_req(d, "condition", path=path, image_key=image_key, strict=strict, default=None),
        other=tuple(_req(d, "other", path=path, image_key=image_key, strict=strict, default=[])),
    )


def _parse_associated_item(d: dict, *, path, image_key, strict) -> AssociatedItem:
    _check_unknown_keys(d, _AI_KEYS, path=path, image_key=image_key)
    return AssociatedItem(
        item=_req(d, "item", path=path, image_key=image_key, strict=strict, default=""),
        relation=_req(d, "relation", path=path, image_key=image_key, strict=strict, default=""),
        covers=tuple(_req(d, "covers", path=path, image_key=image_key, strict=strict, default=[])),
        object_id=_opt(d, "object_id"),
    )


def _parse_object_text_span(d: dict, *, path, image_key, strict) -> ObjectTextSpan:
    _check_unknown_keys(d, _OTS_KEYS, path=path, image_key=image_key)
    return ObjectTextSpan(
        text=_req(d, "text", path=path, image_key=image_key, strict=strict, default=""),
        location_on_object=_opt(d, "location_on_object"),
        legibility=_req(d, "legibility", path=path, image_key=image_key, strict=strict, default="uncertain"),
    )


def _parse_global_text_span(d: dict, *, path, image_key, strict) -> GlobalTextSpan:
    _check_unknown_keys(d, _GTS_KEYS, path=path, image_key=image_key)
    return GlobalTextSpan(
        text=_req(d, "text", path=path, image_key=image_key, strict=strict, default=""),
        location=_opt(d, "location"),
        legibility=_req(d, "legibility", path=path, image_key=image_key, strict=strict, default="uncertain"),
    )


def _parse_direction(d: dict, *, path, image_key, strict) -> Direction:
    _check_unknown_keys(d, _DIR_KEYS, path=path, image_key=image_key)
    return Direction(
        from_object_id=_opt(d, "from_object_id"),
        to_object_id=_opt(d, "to_object_id"),
        is_directional=_req(d, "is_directional", path=path, image_key=image_key, strict=strict, default=False),
    )


def _parse_interaction(d: dict, *, path, image_key, strict) -> Interaction:
    _check_unknown_keys(d, _INTER_KEYS, path=path, image_key=image_key)
    direction_raw = _req(d, "direction", path=path, image_key=image_key, strict=strict, default={})
    return Interaction(
        object_ids=tuple(_req(d, "object_ids", path=path, image_key=image_key, strict=strict, default=[])),
        kind=_req(d, "kind", path=path, image_key=image_key, strict=strict, default=""),
        direction=_parse_direction(direction_raw, path=f"{path}.direction", image_key=image_key, strict=strict),
        note=_opt(d, "note"),
    )


def _parse_uncertain_item(d: dict, *, path, image_key, strict) -> UncertainItem:
    _check_unknown_keys(d, _UNC_KEYS, path=path, image_key=image_key)
    return UncertainItem(
        description=_req(d, "description", path=path, image_key=image_key, strict=strict, default=""),
        possible_classes=tuple(_req(d, "possible_classes", path=path, image_key=image_key, strict=strict, default=[])),
        reason=_opt(d, "reason"),
    )


def _parse_object(d: dict, *, path, image_key, strict) -> ObjectAnnotation:
    _check_unknown_keys(d, _OBJ_KEYS, path=path, image_key=image_key)
    location_raw = _req(d, "location", path=path, image_key=image_key, strict=strict, default={})
    attributes_raw = _req(d, "attributes", path=path, image_key=image_key, strict=strict, default={})
    return ObjectAnnotation(
        id=_req(d, "id", path=path, image_key=image_key, strict=strict, default=0),
        basic_label=_req(d, "basic_label", path=path, image_key=image_key, strict=strict, default=""),
        salience=_req(d, "salience", path=path, image_key=image_key, strict=strict, default=0.0),
        brief_description=_req(d, "brief_description", path=path, image_key=image_key, strict=strict, default=""),
        visibility=_req(d, "visibility", path=path, image_key=image_key, strict=strict, default="fully_visible"),
        location=_parse_location(location_raw, path=f"{path}.location", image_key=image_key, strict=strict),
        bounding_description=_opt(d, "bounding_description"),
        count=_req(d, "count", path=path, image_key=image_key, strict=strict, default=1),
        group_id=_opt(d, "group_id"),
        occluded_by_id=_opt(d, "occluded_by_id"),
        rendition=_parse_rendition(_opt(d, "rendition"), path=f"{path}.rendition", image_key=image_key, strict=strict),
        hierarchy=_parse_hierarchy(_opt(d, "hierarchy"), path=f"{path}.hierarchy", image_key=image_key, strict=strict),
        confusable_with=tuple(
            _parse_confusable(x, path=f"{path}.confusable_with[{i}]", image_key=image_key, strict=strict)
            for i, x in enumerate(_req(d, "confusable_with", path=path, image_key=image_key, strict=strict, default=[]))
        ),
        context_typicality=_parse_context_typicality(
            _opt(d, "context_typicality"),
            path=f"{path}.context_typicality", image_key=image_key, strict=strict,
        ),
        intrinsic_parts=tuple(_req(d, "intrinsic_parts", path=path, image_key=image_key, strict=strict, default=[])),
        associated_items=tuple(
            _parse_associated_item(x, path=f"{path}.associated_items[{i}]", image_key=image_key, strict=strict)
            for i, x in enumerate(_req(d, "associated_items", path=path, image_key=image_key, strict=strict, default=[]))
        ),
        attributes=_parse_attributes(attributes_raw, path=f"{path}.attributes", image_key=image_key, strict=strict),
        text_on_object=tuple(
            _parse_object_text_span(x, path=f"{path}.text_on_object[{i}]", image_key=image_key, strict=strict)
            for i, x in enumerate(_req(d, "text_on_object", path=path, image_key=image_key, strict=strict, default=[]))
        ),
        recognition_requires_text=_req(d, "recognition_requires_text", path=path, image_key=image_key, strict=strict, default=False),
        recognition_requires_context=_req(d, "recognition_requires_context", path=path, image_key=image_key, strict=strict, default=False),
        noun_phrase=_opt(d, "noun_phrase"),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def from_dict(
    d: dict,
    *,
    strict: bool = True,
    image_key: str | None = None,
) -> ImageAnnotation:
    """Parse a raw annotation dict into a typed :class:`ImageAnnotation`.

    Args:
        d: Raw dict as produced by the API (matches ``schema.json``).
        strict: When True (default), missing required keys raise
            :class:`AnnotationSchemaError`. When False, missing keys produce a
            single warning per (path, key) pair and fall back to empty defaults.
        image_key: Optional identifier (e.g. the filename stem) included in
            error messages and warnings to make per-file issues debuggable.

    Returns:
        A frozen :class:`ImageAnnotation` with the original dict on ``raw``.
    """
    if not isinstance(d, dict):
        raise AnnotationSchemaError(
            f"expected a dict at root, got {type(d).__name__}",
            image_key=image_key,
        )
    _check_unknown_keys(d, _ROOT_KEYS, path="", image_key=image_key)
    objects = _req(d, "objects", path="", image_key=image_key, strict=strict, default=[])
    interactions = _req(d, "interactions", path="", image_key=image_key, strict=strict, default=[])
    global_text = _req(d, "global_text", path="", image_key=image_key, strict=strict, default=[])
    uncertain = _req(d, "uncertain_or_ambiguous_items", path="", image_key=image_key, strict=strict, default=[])
    return ImageAnnotation(
        image_summary=_req(d, "image_summary", path="", image_key=image_key, strict=strict, default=None),
        scene_context=_req(d, "scene_context", path="", image_key=image_key, strict=strict, default=None),
        objects=tuple(
            _parse_object(o, path=f"objects[{i}]", image_key=image_key, strict=strict)
            for i, o in enumerate(objects)
        ),
        interactions=tuple(
            _parse_interaction(it, path=f"interactions[{i}]", image_key=image_key, strict=strict)
            for i, it in enumerate(interactions)
        ),
        global_text=tuple(
            _parse_global_text_span(g, path=f"global_text[{i}]", image_key=image_key, strict=strict)
            for i, g in enumerate(global_text)
        ),
        uncertain_items=tuple(
            _parse_uncertain_item(u, path=f"uncertain_or_ambiguous_items[{i}]", image_key=image_key, strict=strict)
            for i, u in enumerate(uncertain)
        ),
        raw=d,
    )
