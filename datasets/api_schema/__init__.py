"""Typed wrappers for API-generated JSON annotations.

Each subpackage targets one prompt/schema combination. The folder name matches
the prompt name so that JSONs from different prompts can be
parsed by their own schema-specific package without colliding.

Existing schemas:
    objects_parts_structured  — objects, parts, attributes, interactions
    classify_ow               — single open-world class label string
"""
from __future__ import annotations

from typing import Any, Callable


def get_parser(schema_name: str) -> Callable[[dict], Any]:
    """Return the ``parse(raw_dict) -> annotation`` callable for *schema_name*.

    Raises ``ValueError`` for unknown names.  The ``classify_ow`` schema is
    intentionally excluded: its JSON files contain bare strings rather than
    dicts, so it requires :class:`~datasets.api_annotations.ClassifyOwAnnotationSource`
    rather than :class:`~datasets.api_annotations.ApiAnnotationSource`.
    """
    if schema_name == "objects_parts_structured":
        from datasets.api_schema.objects_parts_structured import from_dict
        return from_dict
    raise ValueError(
        f"Unknown annotation schema {schema_name!r}. "
        f"Supported via ApiAnnotationSource: 'objects_parts_structured'. "
        f"For 'classify_ow' use ClassifyOwAnnotationSource instead."
    )
