"""Recap-DataComp-1B streaming loader — DataComp images + in-tar recaptions.

Sibling of :class:`~datasets.cc3m_wds.cc3m_recap.CC3MReCaptionWebDataset` for the
``recap-datacomp-1b-wds`` WebDataset tree: ``<root>/<shards_subdir>/<NNNNN>.tar``,
each holding ``<stem>.jpg`` + ``<stem>.txt`` + ``<stem>.json``. Unlike CC3M every
caption source lives in the in-tar ``.json`` sidecar — there is no side-file join:

    original           -> json "caption"  (== the .txt org_caption)
    re_caption         -> json "re_caption"                        (LLaMA-3, short)
    re_caption_diverse -> json "re_caption_condition_diverse_topk" (longer, diverse)

The source -> field mapping is passed in explicitly (``caption_field_map``) so no
field name is hard-coded here (fail-fast: every requested source must have a map
entry). Per-image key = ``"<shard stem>/<member stem>"`` (e.g. ``"00000/000000051"``),
matching the concepts/grounding store contract, so a concepts store written from
:meth:`iter_keyed_captions` joins the grounding store 1:1.
"""
from __future__ import annotations

import io
import json
import logging
import tarfile
from pathlib import Path

from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from datasets.cc3m_wds.cc3m_wds import _IMG_SUFFIXES, buffer_shuffled, select_shards

logger = logging.getLogger(__name__)

# The one source whose text may fall back to the tar ``.txt`` member.
_ORIGINAL = "original"


class RecapDataCompWebDataset(IterableDataset):
    """Stream DataComp image + original alt-text + LLaMA-3 recaption(s), from the tar json."""

    def __init__(
        self,
        root,
        split=None,
        *,
        dataset_size,
        caption_sources,
        caption_field_map,
        shards_subdir="shards",
        shard_glob="*.tar",
        on_missing_caption="skip",
        transform=None,
        buffer_size=1,
        shuffle_seed=0,
    ):
        if int(buffer_size) < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        if on_missing_caption not in ("skip", "error"):
            raise ValueError(
                f"on_missing_caption must be 'skip' or 'error', got {on_missing_caption!r}")
        self.root = Path(root)
        # split is accepted for factory-uniformity; the recap tree is not
        # split-partitioned (shards are 00000.tar ...), so it is unused.
        self.split = split
        shards_dir = self.root / shards_subdir if shards_subdir else self.root
        self.shards = sorted(shards_dir.glob(shard_glob))
        if not self.shards:
            raise FileNotFoundError(
                f"no recap-datacomp shards matching {shard_glob!r} under {shards_dir} "
                "— check data.dataset_folder / data.shards_subdir, or wait for the download.")
        self.caption_sources = list(caption_sources)
        if not self.caption_sources:
            raise ValueError("caption_sources must be non-empty")
        self.caption_field_map = dict(caption_field_map)
        unmapped = [s for s in self.caption_sources if s not in self.caption_field_map]
        if unmapped:
            raise ValueError(
                f"caption_field_map has no json-field entry for {unmapped} "
                f"(have {sorted(self.caption_field_map)})")
        self.on_missing_caption = on_missing_caption
        if int(dataset_size) <= 0:
            raise ValueError(f"dataset_size must be > 0, got {dataset_size}")
        self.dataset_size = int(dataset_size)
        self.transform = transform
        self.buffer_size = int(buffer_size)
        self.shuffle_seed = int(shuffle_seed)
        self._epoch = 0

    def set_epoch(self, epoch) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self.dataset_size

    # ------------------------------------------------------------------
    # caption assembly
    # ------------------------------------------------------------------

    def _captions(self, sidecar: dict, txt: str | None) -> dict | None:
        """``{source: text}`` for one image, or ``None`` if a source is empty."""
        out: dict = {}
        for src in self.caption_sources:
            text = (sidecar.get(self.caption_field_map[src]) or "").strip()
            if not text and src == _ORIGINAL and txt is not None:
                text = txt.strip()
            if not text:
                return None
            out[src] = text
        return out

    def _checked(self, shard: Path, stem: str, captions: dict | None) -> dict | None:
        if captions is None and self.on_missing_caption == "error":
            raise KeyError(
                f"image {stem} in {shard.name} is missing one of "
                f"caption_sources={self.caption_sources}")
        return captions

    @staticmethod
    def _decode(image_bytes: bytes, stem: str, on_bad_image):
        try:
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:  # PIL decode failures
            if on_bad_image is None:
                raise
            on_bad_image(stem, exc)
            return None

    # ------------------------------------------------------------------
    # export streams
    # ------------------------------------------------------------------

    def iter_keyed_captions(self, shards=None, *, skip=None):
        """``(key, captions|None)`` WITHOUT decoding images — reads ``.json`` (+ ``.txt``).

        ``skip(key) -> bool`` drops a key before its sidecar is parsed (resume).
        Yields in ascending member order per shard, matching :meth:`iter_keyed_samples`.
        """
        for shard in (self.shards if shards is None else shards):
            sidecars: dict[str, dict] = {}
            texts: dict[str, str] = {}
            order: list[str] = []
            skipped: set[str] = set()
            with tarfile.open(shard, "r") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = Path(member.name)
                    stem, suffix = name.stem, name.suffix.lower()
                    if stem in skipped:
                        continue
                    key = f"{shard.stem}/{stem}"
                    if skip is not None and skip(key):
                        skipped.add(stem)
                        continue
                    if suffix == ".json":
                        fobj = tar.extractfile(member)
                        sidecars[stem] = json.loads(fobj.read() or b"{}") if fobj else {}
                        if stem not in order:
                            order.append(stem)
                    elif suffix == ".txt":
                        fobj = tar.extractfile(member)
                        texts[stem] = fobj.read().decode("utf-8", "replace") if fobj else ""
            for stem in order:
                key = f"{shard.stem}/{stem}"
                captions = self._captions(sidecars.get(stem, {}), texts.get(stem))
                yield key, self._checked(shard, stem, captions)

    def iter_keyed_samples(self, shards=None, *, skip=None, on_bad_image=None):
        """``(key, PIL image, captions|None)`` for grounding — decodes ``.jpg``.

        Buffers member bytes per stem (the tar can't rewind) and emits a sample
        only once the stream moves past its stem (or at end of tar), NOT as soon
        as image+json are seen: the ``.txt`` member sorts after ``.jpg``/``.json``
        in webdataset shards, and the original-caption fallback in
        :meth:`_captions` needs it. ``skip(key) -> bool`` drops a key before its
        bytes are read; ``on_bad_image(stem, exc)`` makes an undecodable image a
        counted drop instead of a shard-killing error.
        """
        for shard in (self.shards if shards is None else shards):
            pending: dict[str, dict] = {}
            skipped: set[str] = set()
            done: set[str] = set()
            seen = emitted = 0

            def _complete(s: str) -> bool:
                return "image_bytes" in pending[s] and "sidecar" in pending[s]

            def _seal(s: str):
                """Pop *s* from pending; return its yield-tuple, or None."""
                nonlocal seen, emitted
                slot = pending.pop(s)
                done.add(s)
                seen += 1
                img = self._decode(slot["image_bytes"], s, on_bad_image)
                if img is None:
                    return None
                captions = self._captions(slot["sidecar"], slot.get("txt"))
                emitted += captions is not None
                return f"{shard.stem}/{s}", img, self._checked(shard, s, captions)

            with tarfile.open(shard, "r") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = Path(member.name)
                    stem, suffix = name.stem, name.suffix.lower()
                    if stem in done:
                        # A straggler member for an already-emitted stem —
                        # ignore it rather than let setdefault() below revive a
                        # spurious `pending` entry.
                        continue
                    if pending and stem not in pending:
                        # Stream moved to a new stem: members are contiguous per
                        # sample, so every complete buffered sample is final now.
                        for prev in [s for s in pending if _complete(s)]:
                            out = _seal(prev)
                            if out is not None:
                                yield out
                    key = f"{shard.stem}/{stem}"
                    if stem not in pending:
                        if stem in skipped:
                            continue
                        if skip is not None and skip(key):
                            skipped.add(stem)
                            continue
                    fobj = tar.extractfile(member)
                    if fobj is None:
                        continue
                    data = fobj.read()
                    slot = pending.setdefault(stem, {})
                    if suffix in _IMG_SUFFIXES:
                        slot["image_bytes"] = data
                    elif suffix == ".json":
                        slot["sidecar"] = json.loads(data or b"{}")
                    elif suffix == ".txt":
                        slot["txt"] = data.decode("utf-8", "replace")
                for tail in [s for s in pending if _complete(s)]:
                    out = _seal(tail)
                    if out is not None:
                        yield out
            # A resume (skip drops the already-stored head of the shard) can
            # legitimately leave a caption-less tail — that is NOT a systematic
            # field-name mismatch, so only raise on a fresh pass (skipped empty).
            if not skipped and seen > 0 and emitted == 0:
                raise RuntimeError(
                    f"shard {shard.name}: 0/{seen} images matched a caption for "
                    f"caption_sources={self.caption_sources} — this looks like a "
                    "field-name mismatch, not scattered per-image misses.")
            if pending:
                logger.warning(
                    "shard %s: %d stem(s) never accumulated both an image and a "
                    "json sidecar (partial shard, e.g. caught mid-download) — dropped.",
                    shard.name, len(pending))

    # ------------------------------------------------------------------
    # training iterator (shard-level worker split)
    # ------------------------------------------------------------------

    def _shuffled(self, items):
        return buffer_shuffled(items, buffer_size=self.buffer_size, seed=self.shuffle_seed,
                               epoch=self._epoch, worker_id=self._worker_id)

    def __iter__(self):
        info = get_worker_info()
        wid, nworkers = (0, 1) if info is None else (info.id, info.num_workers)
        self._worker_id = wid
        my_shards = select_shards(
            self.shards, epoch=self._epoch, seed=self.shuffle_seed, wid=wid, nworkers=nworkers)

        def _raw():
            for _key, img, captions in self.iter_keyed_samples(my_shards):
                if captions is None:
                    continue
                image = self.transform(img) if self.transform is not None else img
                yield {"image": image, "captions": captions}

        n = 0
        for item in self._shuffled(_raw()):
            n += 1
            yield item

        if my_shards and n == 0:
            raise RuntimeError(
                f"RecapDataCompWebDataset: {len(my_shards)} shard(s) yielded 0 items — "
                f"check the shard files under {self.root} and caption_sources="
                f"{self.caption_sources}."
            )
