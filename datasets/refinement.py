"""Per-image SAM-refinement source backed by a directory.

Reader counterpart to :class:`localization.store.RefinementStore`. Mirrors
:class:`datasets.api_annotations.ApiAnnotationSource`: it scans a parallel tree
of per-image JSON files once at construction, builds a key index, and resolves
``lookup(key)`` to a typed :class:`~localization.schema.RefinedImage` (or
``None``). The keys are the dataset's own annotation keys, so the same
``_annotation_key`` mapping drives both the API annotation and the refinement
lookups.

    Flat:   <root>/abc123.json
    Nested: <root>/VG_100K_2/objects_parts_structured/1000.json

Files whose name starts with ``_`` are skipped (manifests, meta files).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from localization.schema import RefinedImage

_log = logging.getLogger(__name__)


class RefinementSource:
    """Loads per-image refinement artifacts from a directory.

    Args:
        root: Directory containing the per-image refinement ``.json`` files
              (the ``RefinementStore`` output tree).
    """

    def __init__(self, root: str | Path):
        self._root = Path(root)
        if not self._root.is_dir():
            raise FileNotFoundError(f"Refinement root not found: {self._root}")
        self._keys: frozenset[str] = frozenset(self._scan_keys())
        _log.info("RefinementSource: %d refinements indexed from %s", len(self._keys), self._root)

    def _scan_keys(self) -> set[str]:
        keys = set()
        for path in self._root.rglob("*.json"):
            if path.name.startswith("_"):
                continue
            keys.add(str(path.relative_to(self._root).with_suffix("")))
        return keys

    @property
    def refined_keys(self) -> frozenset[str]:
        """Set of all known refinement keys (used for fast coverage checks)."""
        return self._keys

    def lookup(self, key: str) -> RefinedImage | None:
        """Return the typed refinement for *key*, or ``None`` if absent."""
        if key not in self._keys:
            return None
        path = self._root / f"{key}.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed refinement at {path}: {exc.msg}", exc.doc, exc.pos
            ) from exc
        return RefinedImage.from_dict(raw)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(root={self._root}, n={len(self._keys):,})"
