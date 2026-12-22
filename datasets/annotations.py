"""Pluggable per-image annotation sources.

An ``AnnotationSource`` attaches structured per-image annotations to dataset
samples without modifying the dataset class itself.  When passed as
``api_annotations`` to any :class:`~datasets.base_dataset.BaseDataset`
subclass, each sample's ``meta`` dict gains:

* ``meta["api_annotation"]`` — raw dict (or ``None``)
* ``meta["annotation"]``     — typed wrapper (or ``None``)

Concrete implementations live in :mod:`datasets.api_annotations`
(:class:`ApiAnnotationSource`, :class:`ClassifyOwAnnotationSource`).  Both
scan a directory of per-image JSON files at construction and key entries by
the image filename stem (or a nested ``<dir>/<stem>`` path for shard-style
layouts).

Optional ``parse(raw_dict) -> typed`` method on the source is honoured by
:meth:`BaseDataset._attach_api_annotation`; sources without it fall back to
the ``objects_parts_structured`` typed parser.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class AnnotationSource(Protocol):
    @property
    def annotated_keys(self) -> frozenset[str]:
        """All known annotation keys."""
        ...

    def lookup(self, key: str) -> dict | None:
        """Return the per-image annotation dict for *key*, or ``None`` if absent.

        Args:
            key: Annotation key — the image filename stem (flat layout) or
                 a relative path like ``"00000000/000000000003"`` (nested
                 shard layout).

        Returns:
            A dict with annotation data, or ``None`` when this source has no
            entry for the given key.
        """
        ...
