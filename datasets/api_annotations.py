"""Per-image JSON annotation sources backed by a directory.

Two concrete sources are provided:

``ApiAnnotationSource``
    For structured schemas whose JSON files contain a dict
    (e.g. ``objects_parts_structured``).  Implements the ``AnnotationSource``
    protocol; ``lookup`` returns the raw dict.

``ClassifyOwAnnotationSource``
    For the ``classify_ow`` prompt whose JSON files contain a bare string
    (e.g. ``"cubed butternut squash"``).  Wraps the string in
    ``{"label": "..."}`` so the ``AnnotationSource`` protocol is satisfied,
    and exposes a ``parse`` method that returns a typed
    ``ClassifyOwAnnotation``.

Both sources build an in-memory key index at construction;
``only_annotated=True`` filtering uses a set lookup. Without a frozen key index
the whole root is scanned. With one, only the directories the index names are
listed, so a store of millions of files is not walked to load a subset of it.

Layouts supported by both sources:

    Flat:   <root>/abc123.json                   key → "abc123"
    Nested: <root>/00000000/000000000003.json    key → "00000000/000000000003"

Files whose name starts with ``_`` (manifests, meta files) are always skipped.

Frozen key index
----------------
An annotation store that is still being written to (e.g. a live MLLM
annotation pipeline) makes runs incomparable: two trainings a week apart see
different data. Passing ``key_index`` (a text file with one key per line, as
written by ``scripts/preprocess/freeze_annot_index.py``) pins the source to
exactly that snapshot — keys on disk but not in the index are ignored, and a
key in the index with no file on disk is an error (fail fast on a moved or
shrunken store).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from datasets.api_schema.classify_ow import ClassifyOwAnnotation

_log = logging.getLogger(__name__)


class ApiAnnotationSource:
    """Loads per-image JSON annotations from a directory.

    Scans ``root`` at construction to build an index of available annotation
    keys.  ``lookup`` uses this index so no per-call ``Path.exists()`` is
    needed.

    Args:
        root:        Directory containing per-image ``.json`` files.
        schema_name: Name of the annotation schema used to parse raw dicts.
                     Must be a key known to
                     :func:`~datasets.api_schema.get_parser`.
                     Defaults to ``"objects_parts_structured"``.
                     Use :class:`ClassifyOwAnnotationSource` for
                     ``"classify_ow"`` annotations (bare JSON strings).
        key_index:   Optional frozen-snapshot file (one key per line; blank
                     lines and ``#`` comments ignored). When set, the source
                     is restricted to exactly these keys: files added to the
                     store after the snapshot are ignored, and an indexed key
                     missing on disk raises ``FileNotFoundError``.
    """

    def __init__(
        self,
        root: str | Path,
        schema_name: str = "objects_parts_structured",
        *,
        include_stems: frozenset[str] | None = None,
        key_index: str | Path | None = None,
    ):
        self._root = Path(root)
        if not self._root.is_dir():
            raise FileNotFoundError(f"API annotations root not found: {self._root}")
        self.schema_name = schema_name
        # Optional stem allowlist: keep only keys whose basename (image id / stem) is
        # listed. Lets two stores with different key STRUCTURES be restricted to the
        # same IMAGE set (their stem intersection) — see factory._build_annotation_source.
        self._include_stems = include_stems
        if key_index is not None:
            # Frozen-snapshot restriction: pin the source to exactly the keys in the
            # index. Keys on disk but not in the index are dropped; an indexed key with
            # no file on disk fails fast (a moved/shrunken store, or a wrong root).
            frozen = self._load_key_index(Path(key_index))
            # With a stem allowlist the indexed keys must also pass it, which the
            # full scan checks. Without one, listing the indexed directories is
            # enough to tell which indexed keys exist.
            present = self._scan_keys() if include_stems is not None else self._present_keys(frozen)
            missing = frozen - present
            if missing:
                sample = sorted(missing)[:3]
                raise FileNotFoundError(
                    f"{len(missing)} of {len(frozen)} keys in the frozen index "
                    f"{key_index} have no annotation file under {self._root} "
                    f"(sample: {sample}). Either the index belongs to a different "
                    f"root or annotation files were removed."
                )
            _log.info(
                "%s: frozen index %s pins %d keys under %s",
                type(self).__name__, key_index, len(frozen), self._root,
            )
            self._keys: frozenset[str] = frozenset(frozen)
        elif include_stems is not None:
            scanned = self._scan_keys()
            self._keys = frozenset(scanned)
            _log.info(
                "%s: %d annotations indexed from %s (filtered to %d allowed stems)",
                type(self).__name__, len(self._keys), self._root, len(include_stems),
            )
        else:
            self._keys = frozenset(self._scan_keys())
            _log.info("%s: %d annotations indexed from %s", type(self).__name__, len(self._keys), self._root)

    @staticmethod
    def _load_key_index(path: Path) -> set[str]:
        """Read a frozen key-index file: one key per line, ``#``/blank skipped."""
        if not path.is_file():
            raise FileNotFoundError(f"Annotation key index not found: {path}")
        keys = set()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    keys.add(line)
        if not keys:
            raise ValueError(f"Annotation key index {path} contains no keys")
        return keys

    def _present_keys(self, wanted: set[str]) -> set[str]:
        """The subset of ``wanted`` keys that have an annotation file on disk.

        Lists each directory named by a wanted key once, instead of walking the
        whole root. A key counts as present under the same rules as
        :meth:`_scan_keys`: ``<root>/<key>.json`` exists, its name does not start
        with ``_``, and the key is spelled exactly as the scan would spell it
        (relative, normalised, no ``..``).
        """
        by_parent: dict[Path, list[str]] = {}
        for key in wanted:
            rel = Path(key)
            if rel.is_absolute() or ".." in rel.parts or str(rel) != key:
                continue  # the scan never produces such a key, so it is missing
            by_parent.setdefault(rel.parent, []).append(key)

        present = set()
        for parent, keys in by_parent.items():
            directory = self._root / parent
            if not directory.is_dir():
                continue
            stems = {
                entry.stem for entry in directory.iterdir()
                if entry.suffix == ".json" and not entry.name.startswith("_")
            }
            present.update(key for key in keys if Path(key).name in stems)
        return present

    def _scan_keys(self) -> set[str]:
        """Recursively collect all .json keys relative to root (without extension).

        Files whose name starts with '_' (manifests, meta files) are skipped. When an
        ``include_stems`` allowlist was given, keys whose basename is not in it are
        skipped too — so the source indexes only the allowed images.
        """
        keys = set()
        for path in self._root.rglob("*.json"):
            if path.name.startswith("_"):
                continue
            if self._include_stems is not None and path.stem not in self._include_stems:
                continue
            rel = path.relative_to(self._root).with_suffix("")
            keys.add(str(rel))
        return keys

    @property
    def annotated_keys(self) -> frozenset[str]:
        """Set of all known annotation keys (used for fast filtering)."""
        return self._keys

    def lookup(self, key: str) -> dict | None:
        """Return parsed annotation for *key*, or None if absent.

        Args:
            key: Relative path stem, e.g. ``"abc123"`` or ``"00000000/000000000003"``.
        """
        if key not in self._keys:
            return None
        path = self._root / f"{key}.json"
        try:
            with open(path) as f:
                value = json.load(f)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed annotation at {path}: {exc.msg}", exc.doc, exc.pos
            ) from exc
        if not isinstance(value, dict):
            # Raise rather than skip: a non-dict JSON for an objects_parts
            # schema annotation is a data bug, not "missing data". Silently
            # returning None makes a corrupted file indistinguishable from
            # a missing one downstream.
            raise ValueError(
                f"Annotation at {path} is not a dict (got {type(value).__name__}). "
                f"Either the file is corrupted or the schema is wrong — use "
                f"ClassifyOwAnnotationSource for the classify_ow prompt."
            )
        return value

    def parse(self, raw: dict):
        """Parse a raw annotation dict using this source's schema.

        Delegates to the parser registered for :attr:`schema_name` via
        :func:`~datasets.api_schema.get_parser`.
        """
        from datasets.api_schema import get_parser
        return get_parser(self.schema_name)(raw)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(root={self._root}, schema={self.schema_name!r}, n={len(self._keys):,})"


class ClassifyOwAnnotationSource(ApiAnnotationSource):
    """Annotation source for the ``classify_ow`` prompt.

    Each JSON file on disk contains a bare string (the open-world label), not
    a dict.  ``lookup`` wraps it as ``{"label": "..."}`` so the
    ``AnnotationSource`` protocol is satisfied.  ``parse`` converts that dict
    to a typed :class:`~datasets.api_schema.classify_ow.ClassifyOwAnnotation`.

    Usage::

        src = ClassifyOwAnnotationSource("/path/to/classify_ow/")
        raw = src.lookup("ILSVRC2012_val_00000001")
        # {"label": "cubed butternut squash"}
        ann = src.parse(raw)
        # ClassifyOwAnnotation(label="cubed butternut squash")
    """

    def lookup(self, key: str) -> dict | None:
        """Return ``{"label": <string>}`` for *key*, or ``None`` if absent."""
        if key not in self._keys:
            return None
        path = self._root / f"{key}.json"
        try:
            with open(path) as f:
                raw = json.load(f)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed annotation at {path}: {exc.msg}", exc.doc, exc.pos
            ) from exc
        if not isinstance(raw, str):
            raise ValueError(
                f"classify_ow annotation for {key!r} is not a string: {type(raw).__name__}"
            )
        return {"label": raw}

    def parse(self, raw: dict) -> ClassifyOwAnnotation:
        """Convert the ``{"label": ...}`` dict to a typed annotation."""
        return ClassifyOwAnnotation(label=raw["label"])
