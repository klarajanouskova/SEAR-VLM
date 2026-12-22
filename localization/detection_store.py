"""Persistent, shareable store of SAM3/OWLv2 text-prompted detector outputs.

The dense benchmarks re-run the same expensive detector forwards (SAM3's
1000-way candidate sweep is ~9.7 s/image) on the same images run after run.
:class:`evaluation.dense.region_source.PredictedRegionCache` already dedups
them *within* a run; this store is the layer *behind* it — one JSON per
``(image, candidate set, result-affecting thresholds)`` in a shared on-disk
tree, so the forwards survive across runs and across users::

    <root>/<variant>/<image_key>__<cand_sha1[:10]>.json

- ``<variant>`` is DERIVED from the result-affecting knobs (never
  hand-configured, so it cannot drift): ``sam3_t{score}_m{mask}`` /
  ``owlv2_topk{k}_nms{iou}`` — see :func:`variant_name`.
- ``<image_key>`` is the image path RELATIVE to the shared data root with the
  suffix stripped (portable across machines that mount the same
  ``cfg.path.data``). An image outside the data root falls back to a sanitised
  absolute-path slug (``abs_<path with / -> _>``) — see
  :meth:`DetectionStore.image_key`.
- ``__<cand_sha1[:10]>`` disambiguates candidate sets: the same image under two
  vocabularies (a full 998-way sweep vs a single gtlabel prompt) is a different
  detection problem and must be a different file. The FULL sha1 is stored in
  the record and validated on read, so a prefix collision degrades to a
  recompute, never a wrong reuse.

Validation on read (:meth:`DetectionStore.lookup`): ``schema_version``,
``candidates_sha1``, ``detector`` and EVERY ``detect_config`` value must match,
else the record is a logged miss and the caller recomputes — a stale record is
never silently reused. ``sam_chunk_size`` is deliberately NOT validated (nor in
the key): it is a pure batching detail that cannot change the detections, and
is stored for information only.

Masks are COCO-RLE via :mod:`localization.mask_codec` and decode LAZILY
(mirroring :class:`localization.schema.RefinedInstance`): a returned detection
only runs the RLE decode when a caller touches ``.mask``, so box-geometry
consumers never pay for pixels. Writes are atomic (``.json.tmp`` +
``Path.replace``, like :class:`localization.store.RefinementStore`) and the
tree is group-writable (files ``0o664``, dirs ``0o775`` via explicit chmod, so
a strict per-user umask cannot break sharing — the tree is shared by group
``vlm``).

Dependency direction: ``localization`` must never import ``evaluation`` at
module level. The :class:`~evaluation.dense.detector_recognition.runner.
Detection` record type this store (de)serialises is therefore imported LAZILY
inside methods — importing this module pulls in nothing beyond
:mod:`localization.mask_codec`.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from localization import mask_codec

_log = logging.getLogger(__name__)

_SCHEMA_VERSION = 1


def candidates_sha1(candidates: list[str]) -> str:
    """Full 40-hex sha1 of the newline-joined candidate label list."""
    return hashlib.sha1("\n".join(candidates).encode("utf-8")).hexdigest()


def image_key(image_path: str | Path, data_root: str | Path) -> str:
    """Portable identity of one image file — the shared image-keying scheme.

    The path RELATIVE to the shared data root, suffix stripped (e.g.
    ``COCO/val2017/000000397133``) — identical for every user mounting the same
    data tree. An image outside the data root falls back to a sanitised
    absolute-path slug ``abs_<path with '/' -> '_'>``, still unique and shared,
    just not relocatable.

    Standalone (not only a :class:`DetectionStore` method) so a consumer that
    only needs the key — e.g. the SA-Co/Gold composed prediction store, which
    keys its per-proposal records by it so a results record joins its detector
    record — reuses the exact scheme without instantiating (and materialising
    the on-disk tree of) a :class:`DetectionStore`.
    """
    p = Path(image_path)
    try:
        rel = p.relative_to(Path(data_root))
    except ValueError:
        return "abs_" + str(p.with_suffix("")).strip("/").replace("/", "_")
    return str(rel.with_suffix(""))


def variant_name(detector: str, detect_config: dict) -> str:
    """Store subdirectory for one detector configuration.

    Derived from the actual result-affecting knobs (never hand-configured), so
    a threshold change can never silently share a tree with the old records.
    """
    if detector == "sam3":
        return (f"sam3_t{detect_config['sam_score_threshold']}"
                f"_m{detect_config['sam_mask_threshold']}")
    if detector == "owlv2":
        return (f"owlv2_topk{detect_config['objectness_top_k']}"
                f"_nms{detect_config['nms_iou']}")
    if detector == "sam3_box":
        # SAM3 BOX-prompted (gtbox sources + the owlv2->SAM3 mask refinement):
        # keyed by the prompt box, not a candidate set — see *_box_mask below.
        return (f"sam3box_t{detect_config['box_score_threshold']}"
                f"_m{detect_config['mask_threshold']}")
    raise ValueError(
        f"unknown detector {detector!r}; expected 'sam3', 'owlv2' or 'sam3_box'."
    )


def box_key(box_xyxy) -> str:
    """Stable filename token for one prompt box: pixel coords at 0.1px.

    The box IS the identity of a box-prompt record. GT boxes (norm * image
    size) and stored-detection boxes are bit-stable across runs, so 0.1px
    quantisation only guards float formatting; a >0.1px difference is a
    genuinely different prompt and correctly misses (recompute, never reuse).
    """
    return "box_" + "_".join(f"{float(v):.1f}" for v in box_xyxy)


def _stored_detection_class():
    """Build (once) the lazy-mask ``Detection`` subclass.

    Deferred to first use because ``localization`` must not import
    ``evaluation`` at module level (see the module docstring).
    """
    global _StoredDetection
    if _StoredDetection is None:
        from evaluation.dense.detector_recognition.runner import Detection

        class StoredDetection(Detection):
            """A :class:`Detection` deserialised from the store.

            ``mask`` decodes its COCO-RLE payload lazily on each access
            (mirroring :class:`localization.schema.RefinedInstance.mask`), so
            box-geometry consumers — the matcher, ``*_box`` region sources —
            never pay for pixels.
            """

            def __init__(self, box_xyxy, score, label, rle):
                self.box_xyxy = box_xyxy
                self.score = score
                self.label = label
                self.rle = rle  # {"size": [h, w], "counts": "<b64>"} | None

            @property
            def mask(self):
                if self.rle is None:
                    return None
                return mask_codec.decode_mask(self.rle)

            def __repr__(self) -> str:  # the dataclass repr would decode the mask
                return (f"StoredDetection(box_xyxy={self.box_xyxy!r}, "
                        f"score={self.score!r}, label={self.label!r}, "
                        f"mask={'<rle>' if self.rle is not None else None})")

        _StoredDetection = StoredDetection
    return _StoredDetection


_StoredDetection = None


class DetectionStore:
    """Reader/writer for the shared detector-prediction tree rooted at *root*.

    Args:
        root: The ``<path.predictions>/localization`` directory (created,
            group-writable, if missing).
        data_root: The shared dataset root (``cfg.path.data``) that image keys
            are relativised against.
    """

    def __init__(self, root: str | Path, data_root: str | Path):
        self._root = Path(root)
        self._data_root = Path(data_root)
        self._ensure_dir(self._root)

    @classmethod
    def open_populated(cls, root: str | Path, data_root: str | Path) -> "DetectionStore":
        """Open an EXISTING, non-empty store — the eval-side constructor.

        The eval defaults to reading detector predictions from the store, and a
        missing/empty tree there almost always means "nobody ran the precompute
        yet" — silently computing hours of SAM3 sweeps live (and slower, since
        eval-side box prompts are unbatched) is exactly the surprise the store
        exists to prevent. Fail fast with the fix instead. The PRECOMPUTE side
        uses the plain constructor, which creates the tree.
        """
        root = Path(root)
        if not root.is_dir() or not any(root.iterdir()):
            raise FileNotFoundError(
                f"Detector-prediction store not found (or empty) at {root} — this "
                "config requests SAM3/OWLv2 work and use_prediction_store=true (the "
                "default). The store is an optional cache and this release ships no "
                "precompute script: pass use_prediction_store=false (plus "
                "load_localizers=true for the baseline driver) to run the detector live."
            )
        return cls(root, data_root)

    @property
    def root(self) -> Path:
        return self._root

    # ------------------------------------------------------------------ keys

    def image_key(self, image_path: str | Path) -> str:
        """Portable identity of one image file (relative to this store's data
        root). Delegates to the module-level :func:`image_key` so other
        consumers reuse the exact scheme without a store instance."""
        return image_key(image_path, self._data_root)

    def path_for(self, image_path: str, candidates: list[str], *,
                 detector: str, detect_config: dict) -> Path:
        return (self._root / variant_name(detector, detect_config)
                / f"{self.image_key(image_path)}__{candidates_sha1(candidates)[:10]}.json")

    # ------------------------------------------------------------ public API

    def exists(self, image_path: str, candidates: list[str], *,
               detector: str, detect_config: dict) -> bool:
        """Path-level presence check (precompute resume). :meth:`lookup` still
        validates the record content before anything is reused."""
        return self.path_for(image_path, candidates,
                             detector=detector, detect_config=detect_config).is_file()

    def lookup(self, image_path: str, candidates: list[str], *,
               detector: str, detect_config: dict) -> list | None:
        """Stored detections for ``(image, candidates, detect_config)``, or
        ``None`` on a miss.

        A record whose ``schema_version`` / ``candidates_sha1`` / ``detector``
        / any ``detect_config`` value disagrees is a MISS with a logged warning
        (recompute, never silent reuse). ``sam_chunk_size`` is informational
        and deliberately not compared. Returned detections satisfy the
        :class:`~evaluation.dense.detector_recognition.runner.Detection`
        interface with a lazily-decoded ``mask``.
        """
        path = self.path_for(image_path, candidates,
                             detector=detector, detect_config=detect_config)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            _log.warning("DetectionStore: malformed record %s (%s) — miss, recomputing.",
                         path, exc.msg)
            return None
        reason = self._validation_mismatch(record, candidates, detector, detect_config)
        if reason is not None:
            _log.warning("DetectionStore: stale record %s (%s) — miss, recomputing.",
                         path, reason)
            return None
        cls = _stored_detection_class()
        return [
            cls(box_xyxy=tuple(float(v) for v in d["box_xyxy"]),
                score=float(d["score"]), label=str(d["label"]), rle=d["mask"])
            for d in record["detections"]
        ]

    def write(self, image_path: str, image_size: tuple[int, int],
              candidates: list[str], *, detector: str, detect_config: dict,
              detections: list, sam_chunk_size: int | None = None) -> Path:
        """Write one record atomically (group-writable); returns its path.

        ``detections`` are ``Detection``-shaped objects; ndarray masks are
        RLE-encoded, already-stored detections reuse their RLE without a
        decode/encode roundtrip. ``sam_chunk_size`` is stored for information
        only (batching detail — never keyed or validated).
        """
        out = self.path_for(image_path, candidates,
                            detector=detector, detect_config=detect_config)
        self._ensure_dir(out.parent)
        record = {
            "schema_version": _SCHEMA_VERSION,
            "image_key": self.image_key(image_path),
            "image_size": [int(image_size[0]), int(image_size[1])],
            "detector": detector,
            "candidates_sha1": candidates_sha1(candidates),
            "n_candidates": len(candidates),
            "detect_config": dict(detect_config),
            "detections": [self._detection_to_dict(d) for d in detections],
        }
        if sam_chunk_size is not None:
            record["sam_chunk_size"] = int(sam_chunk_size)
        # Temp-file + rename so a crashed/killed run never leaves a half-written
        # JSON that a later resume (exists()) would skip as "done".
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.chmod(0o664)  # explicit — a strict user umask must not strip group rw
        tmp.replace(out)
        return out

    # ------------------------------------------------- SAM3 box-prompt records

    def box_mask_path(self, image_path: str, box_xyxy, *, detect_config: dict) -> Path:
        return (self._root / variant_name("sam3_box", detect_config)
                / f"{self.image_key(image_path)}__{box_key(box_xyxy)}.json")

    def exists_box_mask(self, image_path: str, box_xyxy, *, detect_config: dict) -> bool:
        return self.box_mask_path(image_path, box_xyxy, detect_config=detect_config).is_file()

    def lookup_box_mask(self, image_path: str, box_xyxy, *, detect_config: dict):
        """Stored SAM3 box-prompt result, or a miss.

        Returns ``(mask_or_None,)`` — a 1-tuple so "stored: SAM3 found nothing
        to segment" (a real, reusable outcome: ``(None,)``) is distinguishable
        from "no record" (``None`` -> compute). The mask decodes lazily-enough
        here (one RLE per record; decoded on return since every caller of a
        box-prompt wants the pixels).
        """
        path = self.box_mask_path(image_path, box_xyxy, detect_config=detect_config)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            _log.warning("DetectionStore: malformed box record %s (%s) — miss.", path, exc.msg)
            return None
        if record.get("schema_version") != _SCHEMA_VERSION:
            _log.warning("DetectionStore: stale box record %s (schema) — miss.", path)
            return None
        if record.get("detect_config") != dict(detect_config):
            _log.warning("DetectionStore: stale box record %s (detect_config) — miss.", path)
            return None
        rle = record.get("mask")
        return (mask_codec.decode_mask(rle) if rle is not None else None,)

    def write_box_mask(self, image_path: str, image_size: tuple[int, int], box_xyxy,
                       *, detect_config: dict, mask) -> Path:
        """Persist one SAM3 box-prompt outcome (``mask=None`` = SAM3 returned no
        segment for this box — stored too, so the miss is not recomputed)."""
        out = self.box_mask_path(image_path, box_xyxy, detect_config=detect_config)
        self._ensure_dir(out.parent)
        record = {
            "schema_version": _SCHEMA_VERSION,
            "image_key": self.image_key(image_path),
            "image_size": [int(image_size[0]), int(image_size[1])],
            "detector": "sam3_box",
            "box_xyxy": [float(v) for v in box_xyxy],
            "detect_config": dict(detect_config),
            "mask": mask_codec.encode_mask(mask) if mask is not None else None,
        }
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.chmod(0o664)
        tmp.replace(out)
        return out

    # -------------------------------------------------------------- internals

    @staticmethod
    def _validation_mismatch(record: dict, candidates: list[str],
                             detector: str, detect_config: dict) -> str | None:
        """Reason string when *record* must not serve this request, else None."""
        if record.get("schema_version") != _SCHEMA_VERSION:
            return f"schema_version {record.get('schema_version')!r} != {_SCHEMA_VERSION}"
        if record.get("candidates_sha1") != candidates_sha1(candidates):
            return "candidates_sha1 mismatch"
        if record.get("detector") != detector:
            return f"detector {record.get('detector')!r} != {detector!r}"
        if record.get("detect_config") != dict(detect_config):
            return (f"detect_config {record.get('detect_config')!r} != "
                    f"{dict(detect_config)!r}")
        return None

    @staticmethod
    def _detection_to_dict(det) -> dict:
        rle = getattr(det, "rle", None)  # StoredDetection: reuse, don't re-encode
        if rle is None and det.mask is not None:
            rle = mask_codec.encode_mask(det.mask)
        return {
            "box_xyxy": [float(v) for v in det.box_xyxy],
            "score": float(det.score),
            "label": str(det.label),
            "mask": rle,
        }

    def _ensure_dir(self, path: Path) -> None:
        """``mkdir -p`` that chmods every directory it CREATES to ``0o2775``.

        Explicit chmod (not umask) so a strict per-user umask cannot strip the
        group-write bit from the shared tree. The setgid bit (the 2) is
        deliberate and load-bearing: the tree lives under a setgid group-vlm
        parent, and a plain ``0o775`` here would CLEAR the inherited setgid —
        after which files a *teammate* writes deeper in the tree would get their
        primary group instead of ``vlm``, silently breaking sharing.
        Pre-existing directories (possibly owned by a teammate) are left
        untouched — we may not chmod them.
        """
        missing: list[Path] = []
        cur = path
        while not cur.exists():
            missing.append(cur)
            cur = cur.parent
        for d in reversed(missing):
            try:
                d.mkdir()
            except FileExistsError:
                continue  # a concurrent shard won the race — equally fine
            d.chmod(0o2775)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(root={self._root}, data_root={self._data_root})"
