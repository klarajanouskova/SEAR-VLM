"""Typed access for ``objects_parts_structured`` API annotations.

Schema source:
    strap/schema.json

Quick start:
    >>> from datasets.api_schema.objects_parts_structured import ImageAnnotation, from_dict
    >>> ann = from_dict(raw_json_dict)
    >>> ann.objects                  # tuple[ObjectAnnotation, ...]
    >>> ann.get(3).intrinsic_parts   # ('head', 'torso', ...)
    >>> ann.salient()                # objects with salience >= 0.5
    >>> ann.interactions_of(3)       # tuple[Interaction, ...]
"""
from datasets.api_schema.objects_parts_structured.parse import (
    AnnotationSchemaError,
    from_dict,
)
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

__all__ = [
    "AnnotationSchemaError",
    "AssociatedItem",
    "Attributes",
    "Confusable",
    "ContextTypicality",
    "Direction",
    "GlobalTextSpan",
    "Hierarchy",
    "ImageAnnotation",
    "Interaction",
    "LabelConfidence",
    "Location",
    "ObjectAnnotation",
    "ObjectTextSpan",
    "Rendition",
    "UncertainItem",
    "from_dict",
]
