"""CC3M-WDS + DreamLIP re-caption streaming loader.

Sibling of :class:`~datasets.cc3m_wds.cc3m_wds.CC3MWebDataset` that joins each
streamed CC3M image with BOTH its original alt-text (the tar ``.txt`` member) and
one or more DreamLIP re-captions read from the per-shard side files under
``<root>/<recap_dreamlip_dirname>/{shard}.dreamlip.jsonl``.

Yields ``{"image": PIL|tensor, "captions": {source: str, ...}}`` — e.g.
``captions={"original": "...", "shortSV": "..."}``. A downstream contrastive task
selects the positive via ``captions[cfg.caption_source]``.

The join is by member stem: the tar and the side files share the zero-padded stem
key, so shard-shuffle / DDP reordering can never misalign an image and its caption.
Each shard's side file is parsed once — keeping only the requested re-caption
fields (the long captions dominate the ~11 MB file and are dropped on parse) — and
looked up O(1) per image. See the design doc for the throughput analysis.

DDP / shuffle contract is identical to :class:`CC3MWebDataset`: shard selection is
seeded by ``shuffle_seed + epoch + worker`` only (never rank); Accelerate's
``IterableDatasetShard`` owns the rank split; ``persistent_workers=False`` so the
epoch bump is seen.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from datasets.cc3m_wds.cc3m_wds import buffer_shuffled, iter_shard_pairs, select_shards

logger = logging.getLogger(__name__)

# The one caption source that comes from the tar itself (the WDS ``.txt`` member).
# Every other name in ``caption_sources`` is a field read from the DreamLIP jsonl.
_ORIGINAL = "original"


class CC3MReCaptionWebDataset(IterableDataset):
    """Stream CC3M image + original alt-text + DreamLIP re-caption(s), joined by stem.

    Args:
        root:          dir with ``cc3m-<split>-*.tar`` shards AND the
                       ``<recap_dreamlip_dirname>/`` subdir of side files.
        split:         ``"train"`` or ``"validation"``.
        dataset_size:  total sample count for the split; ``__len__`` only
                       (scheduler calibration). Upper bound — images missing a
                       requested re-caption are skipped (see ``on_missing_caption``).
        caption_sources: which captions to attach per image, e.g.
                       ``["original", "shortSV"]``. ``"original"`` is the tar
                       ``.txt``; every other name is a DreamLIP jsonl field.
        recap_dreamlip_dirname: subdir under ``root`` with ``{shard}.dreamlip.jsonl``.
        on_missing_caption: ``"skip"`` (drop the item, count it) or ``"error"``
                       (raise) when a requested re-caption is absent/empty.
        transform:     torchvision-style transform applied per image when set.
        buffer_size:   per-worker shuffle buffer (1 = shard order).
        shuffle_seed:  base RNG seed, combined with epoch (+ worker id).
    """

    def __init__(
        self,
        root,
        split,
        dataset_size,
        *,
        caption_sources,
        recap_dreamlip_dirname="recap_dreamlip",
        on_missing_caption="skip",
        transform=None,
        buffer_size=1,
        shuffle_seed=0,
    ):
        if int(buffer_size) < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        if on_missing_caption not in ("skip", "error"):
            raise ValueError(
                f"on_missing_caption must be 'skip' or 'error', got {on_missing_caption!r}"
            )
        self.root = Path(root)
        self.split = str(split)
        self.shards = sorted(self.root.glob(f"cc3m-{self.split}-*.tar"))
        if not self.shards:
            raise FileNotFoundError(
                f"no CC3M-WDS shards matching 'cc3m-{self.split}-*.tar' under {self.root} "
                "— check data.dataset_folder / data.split, or wait for the download."
            )
        self.caption_sources = list(caption_sources)
        if not self.caption_sources:
            raise ValueError("caption_sources must be non-empty")
        # Re-caption fields are everything except the tar-native "original".
        self._recap_fields = [s for s in self.caption_sources if s != _ORIGINAL]
        self.recap_dir = self.root / recap_dreamlip_dirname
        self.on_missing_caption = on_missing_caption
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

    def iter_keyed_samples(self, shards=None, *, skip=None, on_bad_image=None):
        """Sequential ``(key, PIL image, captions|None)`` stream for export jobs.

        Bypasses the worker/shuffle/transform machinery entirely: iterates
        *shards* (default: all of this dataset's shards) in order and yields one
        tuple per image with ``key = "<shard stem>/<member stem>"``
        (e.g. ``"cc3m-train-0123/000623845"`` — the per-image store key).
        ``captions`` is the ``{source: text}`` dict, or ``None`` when a requested
        caption source is missing for that image (``on_missing_caption='skip'``;
        yielded so callers can count the drops — ``'error'`` raises instead).

        ``skip(key) -> bool`` drops an image before its tar bytes are read or
        its JPEG decoded (a resume over a done shard is a cheap header scan);
        pass a ``GroundingStore.exists``-style predicate. ``on_bad_image(stem, exc)``
        makes an undecodable image a counted drop instead of a shard-killing
        error (see :func:`iter_shard_pairs`).
        """
        for shard in (self.shards if shards is None else shards):
            recaps = self._load_shard_recaptions(shard)
            shard_skip = None if skip is None else (lambda stem, _s=shard.stem: skip(f"{_s}/{stem}"))
            seen = emitted = 0
            for pair in iter_shard_pairs(shard, include_key=True, skip=shard_skip,
                                         on_bad_image=on_bad_image):
                seen += 1
                captions = self._build_captions(pair["key"], pair["text"], recaps)
                if captions is None and self.on_missing_caption == "error":
                    raise KeyError(
                        f"image {pair['key']} in {shard.name} is missing one of "
                        f"caption_sources={self.caption_sources}"
                    )
                emitted += captions is not None
                yield f"{shard.stem}/{pair['key']}", pair["image"], captions
            if self._recap_fields and recaps and seen > 0 and emitted == 0:
                raise RuntimeError(
                    f"shard {shard.name}: 0/{seen} images matched a re-caption "
                    f"(side file has {len(recaps)} rows) for caption_sources="
                    f"{self.caption_sources} — this looks like a systematic key-format "
                    "or field-name mismatch, not scattered per-image misses."
                )

    def iter_keyed_captions(self, shards=None, *, skip=None):
        """Sequential ``(key, captions|None)`` stream WITHOUT decoding images.

        The caption-only twin of :meth:`iter_keyed_samples`, for text-only
        export passes (concept extraction): when every requested caption source
        is a DreamLIP field the tar is never even opened — captions come
        entirely from the side files, iterated in ascending stem order (the
        side files' own row order is arbitrary; sorting matches the tars'
        member order, so a ``limit``-bounded extraction covers the same images
        an image-stream demo visits first); when
        ``"original"`` is requested the tar is scanned for its ``.txt`` members
        only (headers + caption bytes; image bytes are seeked past, nothing is
        JPEG-decoded). Keys match :meth:`iter_keyed_samples` exactly
        (``"<shard stem>/<member stem>"``), so a concepts store written from
        this stream joins the grounding store 1:1.

        ``skip(key) -> bool`` drops a key before its captions are assembled
        (resume predicate). ``captions`` is the ``{source: text}`` dict, or
        ``None`` when a requested source is missing for that image
        (``on_missing_caption='skip'``; ``'error'`` raises) — mirroring
        :meth:`iter_keyed_samples`.
        """
        import tarfile

        for shard in (self.shards if shards is None else shards):
            recaps = self._load_shard_recaptions(shard)
            if _ORIGINAL in self.caption_sources:
                with tarfile.open(shard, "r") as tar:
                    for member in tar:
                        if not member.isfile() or not member.name.lower().endswith(".txt"):
                            continue
                        stem = Path(member.name).stem
                        key = f"{shard.stem}/{stem}"
                        if skip is not None and skip(key):
                            continue
                        fobj = tar.extractfile(member)
                        original = (fobj.read().decode("utf-8", "replace").strip()
                                    if fobj is not None else "")
                        yield key, self._checked_captions(shard, stem, original, recaps)
            else:
                for stem in sorted(recaps):
                    key = f"{shard.stem}/{stem}"
                    if skip is not None and skip(key):
                        continue
                    yield key, self._checked_captions(shard, stem, None, recaps)

    # ------------------------------------------------------------------

    def _checked_captions(self, shard: Path, stem, original, recaps):
        """:meth:`_build_captions` + the ``on_missing_caption='error'`` contract."""
        captions = self._build_captions(stem, original, recaps)
        if captions is None and self.on_missing_caption == "error":
            raise KeyError(
                f"image {stem} in {shard.name} is missing one of "
                f"caption_sources={self.caption_sources}"
            )
        return captions

    def _load_shard_recaptions(self, shard: Path) -> dict:
        """Build ``{stem: {field: caption}}`` for one shard's side file.

        Keeps ONLY the requested re-caption fields (dropping the long captions
        that dominate the file). A missing side file is a hard error — all shards
        have one, so absence means a wrong dir/config, not bad luck.
        """
        if not self._recap_fields:
            return {}
        side = self.recap_dir / f"{shard.stem}.dreamlip.jsonl"
        if not side.is_file():
            raise FileNotFoundError(
                f"no DreamLIP side file for shard {shard.name}: expected {side} "
                "— check data.recap_dreamlip_dirname."
            )
        table: dict = {}
        with side.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                table[rec["key"]] = {f: rec[f] for f in self._recap_fields if rec.get(f)}
        return table

    def _build_captions(self, stem, original, recaps):
        """Assemble the captions dict for one image, or None if a source is missing."""
        out: dict = {}
        for src in self.caption_sources:
            text = original if src == _ORIGINAL else recaps.get(stem, {}).get(src)
            if not text:
                return None  # a requested source is absent/empty for this image
            out[src] = text
        return out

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
        stats = {"dropped": 0}

        def _raw():
            for shard in my_shards:
                recaps = self._load_shard_recaptions(shard)
                seen = 0
                emitted = 0
                for pair in iter_shard_pairs(shard, include_key=True):
                    seen += 1
                    captions = self._build_captions(pair["key"], pair["text"], recaps)
                    if captions is None:
                        if self.on_missing_caption == "error":
                            raise KeyError(
                                f"image {pair['key']} in {shard.name} is missing one of "
                                f"caption_sources={self.caption_sources}"
                            )
                        stats["dropped"] += 1
                        continue
                    emitted += 1
                    yield {"image": pair["image"], "captions": captions}
                if self._recap_fields and recaps and seen > 0 and emitted == 0:
                    raise RuntimeError(
                        f"shard {shard.name}: 0/{seen} images matched a re-caption "
                        f"(side file has {len(recaps)} rows) for caption_sources="
                        f"{self.caption_sources} — this looks like a systematic "
                        "key-format or field-name mismatch between the shard and its "
                        "DreamLIP side file, not scattered per-image misses."
                    )

        n = 0
        for item in self._shuffled(_raw()):
            if self.transform is not None:
                item = {"image": self.transform(item["image"]), "captions": item["captions"]}
            n += 1
            yield item

        if stats["dropped"]:
            logger.info(
                "CC3MReCaptionWebDataset worker %d: skipped %d image(s) missing a "
                "requested caption source %s.", wid, stats["dropped"], self.caption_sources,
            )
        if my_shards and n == 0:
            logger.error(
                "CC3MReCaptionWebDataset worker %d: %d shards yielded 0 items — check "
                "the shard files under %s and side files under %s.",
                wid, len(my_shards), self.root, self.recap_dir,
            )
