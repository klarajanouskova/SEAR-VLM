"""CC3M-WDS + caption-grounding streaming loader for VLM finetuning.

Joins each streamed CC3M image with its per-image grounding record from a
caption-grounding store (``postproc/caption_grounding/<model>/cc3m-wds/<source>/
<tar>/<stem>.json`` —
schema :class:`caption_grounding.grounding_schema.GroundedCaption`; parsed here as
plain JSON so the datasets package stays dependency-light). The grounding-annots
sibling of :class:`~datasets.cc3m_wds.cc3m_recap.CC3MReCaptionWebDataset` — the
"API annots for grounded captions", supporting the two finetuning routes plus
the global caption:

``emit="regions"`` — one item per image, for region finetuning
(:class:`datasets.collate_region.GroundedRegionCollator`)::

    {"image": PIL|tensor,
     "caption": str,                       # the grounded global caption
     "regions": [{"box": (x0,y0,x1,y1),    # normalised to [0,1] (squash-invariant)
                  "text": str,             # the grounded n-gram phrase
                  "score": float, "n": int}, ...],
     "key": "<tar stem>/<member stem>"}

``emit="crops"`` — one item per selected region (plus optionally one global
item per image), matching the ``ShuffledCropStream`` item contract so the crop
task's streaming branch consumes it unchanged::

    {"kind": "crop",   "image": PIL crop,  "text": <n-gram>}
    {"kind": "global", "image": full PIL,  "text": <caption>}

Region selection (all knobs explicit): per phrase keep the best-ranked box,
drop scores below ``min_score`` and n-grams outside ``[ngram_min, ngram_max]``,
drop boxes under ``min_box_norm_area``, greedily dedup boxes above ``dedup_iou``
(best score wins — one text per region), cap at ``max_regions`` by score.
Images with no grounding record or no surviving region are skipped (counted).

Train/val: the grounding store covers the TRAIN split only, so validation is a
tar-level holdout — ``val_shards`` tars (the lexicographically last ones) go to
the ``role="val"`` instance and are excluded from ``role="train"``. Disjoint
images, deterministic, no index files.

DDP / shuffle contract is identical to :class:`CC3MWebDataset`: shard selection
is seeded by ``shuffle_seed + epoch + worker`` only (never rank); Accelerate's
``IterableDatasetShard`` owns the rank split; ``persistent_workers=False``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from datasets.cc3m_wds.cc3m_wds import buffer_shuffled, iter_shard_pairs, select_shards

logger = logging.getLogger(__name__)

_EMIT_MODES = ("regions", "crops")

# Keys a grounding record must have for select_regions()/_items_for() to use it
# safely (see _load_record).
_REQUIRED_RECORD_KEYS = ("image_size", "caption")


class _BadGroundingRecord(Exception):
    """Internal signal: a grounding record file exists but is unusable (corrupt
    JSON, undecodable bytes, or valid JSON missing a required key). Caught in
    ``__iter__`` and counted separately from a genuinely-missing record so a
    bad file skips the image instead of killing the DataLoader worker."""


from util.boxes import boxes_iou as _box_iou  # shared IoU: loader dedup agrees with report/eval


def select_regions(record: dict, *, min_score: float, ngram_min: int, ngram_max: int,
                   min_box_norm_area: float, dedup_iou: float, max_regions: int) -> list[dict]:
    """Filter a GroundedCaption dict into the region list this loader emits.

    Pure function (unit-tested): best box per phrase → score / n-gram-length /
    box-area filters → greedy score-ordered IoU dedup (one text per region) →
    ``max_regions`` cap. Boxes come out normalised to the record's image size.
    """
    w, h = record["image_size"]
    if w <= 0 or h <= 0:
        return []
    candidates = []
    for phrase in record.get("phrases", ()):  # ranked best-first by the exporter
        n = int(phrase.get("n", 0))
        if not (ngram_min <= n <= ngram_max):
            continue
        regions = phrase.get("regions") or ()
        if not regions:
            continue
        best = regions[0]
        score = float(best["score"])
        if score < min_score:
            continue
        x0, y0, x1, y1 = best["box"]
        box = (x0 / w, y0 / h, x1 / w, y1 / h)
        if (box[2] - box[0]) * (box[3] - box[1]) < min_box_norm_area:
            continue
        candidates.append({"box": box, "text": phrase["text"], "score": score, "n": n})

    candidates.sort(key=lambda r: -r["score"])
    kept: list[dict] = []
    for cand in candidates:
        if len(kept) >= max_regions:
            break
        if any(_box_iou(cand["box"], k["box"]) > dedup_iou for k in kept):
            continue
        kept.append(cand)
    return kept


def crop_box(image, box_norm, *, expand: float = 1.0):
    """Crop a normalised xyxy box from a PIL image, grown by ``expand`` about
    its centre (context for the crop encoder), clipped to the image."""
    w, h = image.size
    x0, y0, x1, y1 = box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h
    if expand != 1.0:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = (x1 - x0) / 2 * expand, (y1 - y0) / 2 * expand
        x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
    x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
    x1, y1 = min(w, int(round(x1))), min(h, int(round(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return image.crop((x0, y0, x1, y1))


class CC3MGroundedWebDataset(IterableDataset):
    """Stream CC3M images + grounded caption regions (see module docstring).

    Args:
        root:           dir with ``cc3m-<split>-*.tar`` shards.
        split:          ``"train"`` (the grounding stores cover train only).
        dataset_size:   item-count upper bound for ``__len__`` (LR calibration).
                        regions mode: images with a store record; crops mode:
                        estimate images × (avg regions + include_global).
        grounding_root: the caption-grounding store for ONE caption source,
                        e.g. ``.../postproc/caption_grounding/owlv2/cc3m-wds/shortSV``.
        emit:           ``"regions"`` | ``"crops"``.
        min_score, ngram_min, ngram_max, min_box_norm_area, dedup_iou,
        max_regions:    region selection — see :func:`select_regions`.
        crop_expand:    (crops) grow each box about its centre for context.
        include_global: (crops) also emit one ``{"kind": "global"}`` item per image.
        role:           ``"train"`` | ``"val"`` — which side of the tar-level
                        holdout this instance streams.
        val_shards:     tars held out for ``role="val"`` (the sorted-last N).
        transform:      applied to every emitted image (full image or crop).
        buffer_size:    per-worker shuffle buffer (1 = shard order).
        shuffle_seed:   base RNG seed; combined with epoch (+ worker id).
    """

    def __init__(
        self,
        root,
        split,
        dataset_size,
        *,
        grounding_root,
        emit="regions",
        min_score=0.15,
        ngram_min=1,
        ngram_max=3,
        min_box_norm_area=0.003,
        dedup_iou=0.75,
        max_regions=16,
        crop_expand=1.0,
        include_global=True,
        role="train",
        val_shards=4,
        transform=None,
        buffer_size=1,
        shuffle_seed=0,
    ):
        if emit not in _EMIT_MODES:
            raise ValueError(f"emit must be one of {_EMIT_MODES}, got {emit!r}")
        if role not in ("train", "val"):
            raise ValueError(f"role must be 'train' or 'val', got {role!r}")
        if int(buffer_size) < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self.root = Path(root)
        self.split = str(split)
        self.grounding_root = Path(grounding_root)
        if not self.grounding_root.is_dir():
            raise FileNotFoundError(
                f"caption-grounding store not found: {self.grounding_root} — generate "
                "the caption-grounding export first (or fix data.grounding_root)."
            )
        all_shards = sorted(self.root.glob(f"cc3m-{self.split}-*.tar"))
        if not all_shards:
            raise FileNotFoundError(
                f"no CC3M-WDS shards matching 'cc3m-{self.split}-*.tar' under {self.root}"
            )
        n_val = int(val_shards)
        if not (0 <= n_val < len(all_shards)):
            raise ValueError(f"val_shards must be in [0, {len(all_shards)}), got {n_val}")
        if role == "val" and n_val == 0:
            raise ValueError("role='val' needs val_shards > 0")
        self.shards = all_shards[-n_val:] if role == "val" else all_shards[: len(all_shards) - n_val]
        self.emit = str(emit)
        self.min_score = float(min_score)
        self.ngram_min = int(ngram_min)
        self.ngram_max = int(ngram_max)
        self.min_box_norm_area = float(min_box_norm_area)
        self.dedup_iou = float(dedup_iou)
        self.max_regions = int(max_regions)
        self.crop_expand = float(crop_expand)
        self.include_global = bool(include_global)
        self.dataset_size = int(dataset_size)
        self.transform = transform
        self.buffer_size = int(buffer_size)
        self.shuffle_seed = int(shuffle_seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        # Whole-stream upper bound (NOT per-rank); the Trainer divides by world.
        return self.dataset_size

    # ------------------------------------------------------------------

    def _load_record(self, shard_stem: str, stem: str) -> dict | None:
        """Load one grounding record.

        Returns the parsed dict, or ``None`` if the file is simply absent — a
        normal, expected miss (the store doesn't cover every image). Raises
        :class:`_BadGroundingRecord` for a file that exists but is unusable —
        corrupt/truncated JSON, undecodable bytes, or valid JSON missing a
        required key — so the caller can count it distinctly from a missing
        record and skip past it rather than let the DataLoader worker die.
        """
        path = self.grounding_root / shard_stem / f"{stem}.json"
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError as exc:
            logger.warning(
                "CC3MGroundedWebDataset: unreadable grounding record %s (%s) — skipping.",
                path, exc,
            )
            raise _BadGroundingRecord from exc
        try:
            record = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning(
                "CC3MGroundedWebDataset: corrupt grounding record %s (invalid JSON: %s) — "
                "skipping.", path, exc,
            )
            raise _BadGroundingRecord from exc
        missing = [k for k in _REQUIRED_RECORD_KEYS if k not in record]
        if missing:
            logger.warning(
                "CC3MGroundedWebDataset: grounding record %s missing required key(s) %s — "
                "skipping.", path, missing,
            )
            raise _BadGroundingRecord
        # Presence is not enough: a null/short/non-numeric image_size would blow up
        # `w, h = record["image_size"]` in the worker (select_regions), and a
        # non-string caption would corrupt every emitted item. Guard the two keys
        # the emit path unpacks directly — deeper phrase-schema corruption stays
        # loud (the store is written atomically from dataclasses).
        size = record["image_size"]
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in size)):
            logger.warning(
                "CC3MGroundedWebDataset: grounding record %s has invalid image_size %r "
                "(need a [w, h] pair of numbers) — skipping.", path, size,
            )
            raise _BadGroundingRecord
        if not isinstance(record["caption"], str):
            logger.warning(
                "CC3MGroundedWebDataset: grounding record %s has non-string caption %r — "
                "skipping.", path, record["caption"],
            )
            raise _BadGroundingRecord
        return record

    def _items_for(self, record: dict, shard_stem: str, pair: dict):
        """Yield the emitted item(s) for one streamed (image, key) pair."""
        regions = select_regions(
            record, min_score=self.min_score, ngram_min=self.ngram_min,
            ngram_max=self.ngram_max, min_box_norm_area=self.min_box_norm_area,
            dedup_iou=self.dedup_iou, max_regions=self.max_regions,
        )
        image, caption = pair["image"], record["caption"]
        if self.emit == "regions":
            if regions:
                yield {"image": image, "caption": caption, "regions": regions,
                       "key": f"{shard_stem}/{pair['key']}"}
            return
        for reg in regions:  # crops
            cropped = crop_box(image, reg["box"], expand=self.crop_expand)
            if cropped is not None:
                yield {"kind": "crop", "image": cropped, "text": reg["text"]}
        if self.include_global:
            yield {"kind": "global", "image": image, "text": caption}

    def _shuffled(self, items):
        return buffer_shuffled(items, buffer_size=self.buffer_size, seed=self.shuffle_seed,
                               epoch=self._epoch, worker_id=self._worker_id)

    def __iter__(self):
        info = get_worker_info()
        wid, nworkers = (0, 1) if info is None else (info.id, info.num_workers)
        self._worker_id = wid
        my_shards = select_shards(
            self.shards, epoch=self._epoch, seed=self.shuffle_seed, wid=wid, nworkers=nworkers
        )
        stats = {"no_record": 0, "no_regions": 0, "bad_record": 0}

        def _raw():
            for shard in my_shards:
                emitted_any = False
                for pair in iter_shard_pairs(shard, include_key=True):
                    try:
                        record = self._load_record(shard.stem, pair["key"])
                    except _BadGroundingRecord:
                        stats["bad_record"] += 1
                        continue
                    if record is None:
                        stats["no_record"] += 1
                        continue
                    produced = False
                    for item in self._items_for(record, shard.stem, pair):
                        produced = True
                        yield item
                    if produced:
                        emitted_any = True
                    else:
                        stats["no_regions"] += 1
                if not emitted_any:
                    logger.warning(
                        "CC3MGroundedWebDataset: shard %s emitted 0 items — is the "
                        "grounding store %s populated for it?", shard.name, self.grounding_root,
                    )

        n = 0
        for item in self._shuffled(_raw()):
            if self.transform is not None:
                item = {**item, "image": self.transform(item["image"])}
            n += 1
            yield item

        if stats["no_record"] or stats["no_regions"] or stats["bad_record"]:
            logger.info(
                "CC3MGroundedWebDataset worker %d: skipped %d image(s) without a store "
                "record, %d bad/corrupt record(s), %d with no surviving region.",
                wid, stats["no_record"], stats["bad_record"], stats["no_regions"],
            )
        if my_shards and n == 0:
            raise RuntimeError(
                f"CC3MGroundedWebDataset: {len(my_shards)} shard(s) yielded 0 items — "
                f"check the grounding store {self.grounding_root} and the selection "
                f"knobs (min_score={self.min_score}, ngram=[{self.ngram_min},{self.ngram_max}])."
            )
