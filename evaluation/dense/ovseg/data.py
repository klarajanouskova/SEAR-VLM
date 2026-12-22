"""Semantic-segmentation benchmark GT: label-map samples for the ovseg tasks.

Two benchmarks, one sample shape: :class:`SegSample` = image + a lazily decoded
**label map** (``(H, W) int32``, values ``0..C-1`` + ``255`` ignore) in the
class space of the matching vendored vocabulary (:mod:`.vocab`). Label
conventions follow the mmseg / SCLIP / TextRegion lineage:

- ``cocostuff``  COCO-Stuff-171 val2017 (5000) **derived on first use** from
                 files already on disk: stuff from ``stuff_val2017_pixelmaps``
                 (ids 92..182 → 80..170), things painted on top from
                 ``instances_val2017.json`` (80 ids → 0..79), rest ignore —
                 the same recipe that produced the official ``stuffthingmaps``
                 (matches GroupViT/mmseg ``coco_stuff164k.py`` id mapping).
- ``coco_object`` COCO-Object-81 val2017 (5000), derived per GroupViT
                 ``cvt_coco_object.py``: stuff pixels → background 0, things →
                 1..80, unlabeled/'other'-without-instance → ignore.

Derived maps are cached as uint8 PNGs next to their sources when the COCO
tree is writable; if it is a read-only mount, the write is caught and the
freshly built (uncached) map is returned instead. Everything else is
decoded straight from the originals.
Only **val** splits are wired — the archives also contain training splits,
deliberately untouched.
"""

from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.dense.ovseg.vocab import _VOCAB_FILES

logger = logging.getLogger(__name__)

_IGNORE = 255


@dataclass
class SegSample:
    """One benchmark image with its semantic label map (lazily decoded).

    ``instances`` stays an empty tuple — semantic-seg GT has no instance list;
    the attribute exists so shared code that logs ``len(s.instances)`` works.
    """

    image_id: str            # "<benchmark>/<stem>" (unique across benchmarks)
    image_path: Path
    benchmark: str           # vocab key, e.g. "cocostuff"
    _decode: object          # () -> np.ndarray (H, W) int32
    instances: tuple = field(default=())

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    @property
    def uid(self) -> str:
        """Cache identity (matches ``EvalSample.uid``): the image file — same
        picture => shared pixels/tokens in the per-benchmark FeatureCache."""
        return str(self.image_path)

    def label_map(self) -> np.ndarray:
        """Decode the GT label map ``(H, W) int32`` (0..C-1 valid, 255 ignore).

        Not cached on the sample: full-split runs hold thousands of samples and
        each task pass reads the map once per (encoder, image); PNG decode is
        milliseconds.
        """
        return self._decode()


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — {hint} (see docs/datasets.md for the download sources)"
        )
    return path


def _take(items: list, limit: int, seed: int) -> list:
    """Deterministic shuffle-and-truncate — same convention as
    ``evaluation.dense.samples._take`` (semantic-seg classes are per-pixel, so
    the class-stratified subsetting used for classification datasets does not
    apply; a seeded shuffle avoids the ordered-split head-slice bias)."""
    from evaluation.dense.samples import _take as take

    return take(items, limit, seed)


# --------------------------------------------------------------------------- #
# COCO-Stuff-171 and COCO-Object-81 (derived from stuff pixelmaps + instances)
# --------------------------------------------------------------------------- #

class _CocoDerived:
    """Build + cache the COCO-Stuff-171 / COCO-Object-81 val label maps.

    Sources already on disk: ``stuff_<split>_pixelmaps`` PNGs (raw stuff ids
    92..182, 183 = 'other' i.e. thing pixels, 0 = unlabeled) and
    ``instances_<split>.json`` thing masks. Painting order: stuff first, thing
    instances on top largest-first (small objects stay visible) — the recipe
    behind the official ``stuffthingmaps``; residual boundary-pixel differences
    from the official files are possible.
    """

    def __init__(self, coco_root: Path, split: str):
        self.root = coco_root
        self.split = split  # e.g. "val2017"
        self.pixelmaps = _require(
            coco_root / f"stuff_{split}_pixelmaps",
            "unzip COCO/annotations/stuff_val2017_pixelmaps.zip into COCO/",
        )
        self.instances_json = _require(
            coco_root / "annotations" / f"instances_{split}.json", "COCO instances missing"
        )
        self._anns_by_image: dict[int, list] | None = None
        self._thing_tr: dict[int, int] | None = None

    def _index(self) -> None:
        if self._anns_by_image is not None:
            return
        with open(self.instances_json) as f:
            coco = json.load(f)
        thing_ids = sorted(c["id"] for c in coco["categories"])
        assert len(thing_ids) == 80, f"expected 80 thing categories, got {len(thing_ids)}"
        # Sorted-id rank == GroupViT/mmseg clsID_to_trID thing mapping (0..79).
        self._thing_tr = {cid: i for i, cid in enumerate(thing_ids)}
        self._anns_by_image = {}
        for ann in coco["annotations"]:
            self._anns_by_image.setdefault(ann["image_id"], []).append(ann)

    def image_ids(self) -> list[str]:
        return sorted(p.stem for p in self.pixelmaps.glob("*.png"))

    def _build(self, stem: str, flavour: str) -> np.ndarray:
        from evaluation.dense.samples import decode_segmentation

        self._index()
        stuff = np.array(Image.open(self.pixelmaps / f"{stem}.png")).astype(np.int32)
        h, w = stuff.shape
        is_stuff = (stuff >= 92) & (stuff <= 182)
        if flavour == "cocostuff":
            out = np.full((h, w), _IGNORE, dtype=np.int32)
            out[is_stuff] = stuff[is_stuff] - 12          # ids 92..182 -> 80..170
            def thing_value(tr: int) -> int:
                return tr                                  # things -> 0..79
        elif flavour == "coco_object":
            out = np.full((h, w), _IGNORE, dtype=np.int32)
            out[is_stuff] = 0                              # stuff -> background
            def thing_value(tr: int) -> int:
                return tr + 1                              # things -> 1..80
        else:
            raise ValueError(flavour)
        anns = self._anns_by_image.get(int(stem), [])
        # Largest first so small overlapping instances end up on top.
        anns = sorted(anns, key=lambda a: -float(a.get("area", 0.0)))
        for ann in anns:
            m = decode_segmentation(ann.get("segmentation"), h, w)
            if m is None:
                continue
            out[m] = thing_value(self._thing_tr[ann["category_id"]])
        return out

    def decode(self, stem: str, flavour: str) -> np.ndarray:
        cache_dir = self.root / f"{flavour}_derived" / self.split
        png = cache_dir / f"{stem}.png"
        if png.is_file():
            return np.array(Image.open(png)).astype(np.int32)
        out = self._build(stem, flavour)
        tmp = cache_dir / f".{stem}.tmp.png"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out.astype(np.uint8)).save(tmp, "PNG")
            tmp.replace(png)  # atomic-ish: readers never see a partial file
        except OSError:
            # self.root is the shared COCO dataset tree; on most accounts the
            # "*_derived" cache dirs are a read-only mount owned by whoever
            # built them first (PermissionError), and other OSErrors like
            # EROFS/ENOSPC are the same "can't write the cache" condition.
            # Caching here is a pure cross-run speedup, not a correctness
            # requirement, so a write failure must fall back to returning the
            # freshly built (uncached) map instead of crashing the eval.
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
        return out


def _load_coco_semseg(
    root: Path, split: str, limit: int, seed: int, flavour: str
) -> list[SegSample]:
    derived = _CocoDerived(root / "COCO", f"{split}2017")
    stems = _take(derived.image_ids(), limit, seed)
    images_dir = root / "COCO" / f"{split}2017"
    samples = []
    for stem in stems:

        def decode(s=stem, fl=flavour):
            return derived.decode(s, fl)

        samples.append(SegSample(f"{flavour}/{stem}", images_dir / f"{stem}.jpg",
                                 flavour, decode))
    return samples


# --------------------------------------------------------------------------- #
# Dispatch (consumed by evaluation.dense.samples._BENCH_LOADERS via "semseg")
# --------------------------------------------------------------------------- #

_LOADERS = {
    "cocostuff": lambda r, s, l, seed: _load_coco_semseg(r, s, l, seed, "cocostuff"),
    "coco_object": lambda r, s, l, seed: _load_coco_semseg(r, s, l, seed, "coco_object"),
}

assert set(_LOADERS) == set(_VOCAB_FILES), "loader/vocab registry drift"


def load_semseg(
    data_root: Path, name: str, split: str, *, limit: int, seed: int
) -> tuple[list[SegSample], list[str]]:
    """Load one semantic-seg benchmark → ``(samples, class_names)``.

    ``class_names`` (the returned vocab) is the benchmark's class list — the
    per-task runners re-load the full query structure (synonyms) via
    :func:`evaluation.dense.ovseg.vocab.load_vocab` on ``samples[0].benchmark``.
    """
    from evaluation.dense.ovseg.vocab import load_vocab

    if name not in _LOADERS:
        raise ValueError(f"unknown semseg benchmark {name!r}; known: {sorted(_LOADERS)}")
    samples = _LOADERS[name](Path(data_root), split, int(limit), int(seed))
    logger.info("semseg %s (%s): %d images", name, split, len(samples))
    return samples, list(load_vocab(name).class_names)
