"""CC3M-WDS streaming loader — sequential WebDataset shards (image + caption).

Streams the full ``pixparse/cc3m-wds`` set (576 train + 16 val ``.tar`` shards,
~2.9 M image–caption pairs at 512 px shortest-edge) for global image–caption
contrastive fine-tuning. Unlike the map-style :class:`~datasets.cc3m.cc3m.CC3M`
loader (one open per loose file) and the index-into-tars
:class:`~datasets.datacomp.datacomp.DataComp` loader (one random tar seek per
image — pathological under shuffled access on NFS), this reads each shard
**sequentially** — large contiguous reads, the I/O-efficient pattern for
large-scale contrastive training.

Shard layout (img2dataset / WebDataset)::

    <root>/cc3m-train-0000.tar … cc3m-train-0575.tar
    <root>/cc3m-validation-0000.tar … cc3m-validation-0015.tar

Each shard holds grouped ``{stem}.jpg`` / ``{stem}.txt`` / ``{stem}.json``
triples; the caption is the ``.txt`` (falling back to the ``.json`` ``caption``
field).

Yields ``{"image": PIL|tensor, "text": str}`` — raw PIL when ``transform`` is
None, otherwise the transformed image. ``label`` has no meaning here (CC3M has
no taxonomy), so it is omitted; this set carries no API annotations (it is the
full caption corpus, separate from the annotated subset under ``cc3m/``).

DDP contract (mirrors :class:`~datasets.hierarchy_crops.shuffle_stream.ShuffledCropStream`)
------------------------------------------------------------------------------
The stream shards only across DataLoader **workers** and produces the identical
item sequence on every DDP rank (shuffle RNGs seeded by ``shuffle_seed`` +
``epoch`` only, never by rank). Rank sharding is owned by
``accelerator.prepare(dataloader)`` wrapping this in an ``IterableDatasetShard``.
Do NOT shard by rank here — combined with that wrapper it would shard twice and
silently drop data. ``set_epoch`` must be called each epoch (the Trainer does)
and the loader must use ``persistent_workers=False`` so the epoch bump is seen.
"""
from __future__ import annotations

import io
import json
import logging
import random
import tarfile
from pathlib import Path

from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

logger = logging.getLogger(__name__)

_IMG_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def _combine_seed(*parts: int) -> int:
    """Fold ints into one deterministic non-negative 64-bit seed (FNV-1a).

    Mirrors ``ShuffledCropStream._combine_seed`` — Python's ``random.Random``
    rejects tuple seeds, so we fold to a scalar.
    """
    h = 1469598103934665603
    for p in parts:
        h = ((h ^ (int(p) & 0xFFFFFFFFFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def select_shards(shards: list, *, epoch: int, seed: int, wid: int, nworkers: int) -> list:
    """Per-worker shard list: epoch-seeded global shuffle, then strided by worker.

    Rank-invariant by construction (no rank input) — see the module DDP
    contract. Workers own disjoint strided subsets whose union is all shards.
    """
    order = list(shards)
    random.Random(_combine_seed(seed, epoch)).shuffle(order)
    return order[wid::nworkers]


def iter_shard_pairs(shard, *, include_key=False, skip=None, on_bad_image=None):
    """Yield ``{"image": PIL(RGB), "text": str}`` for one WDS shard, in order.

    Groups the grouped ``{stem}.{jpg,txt,json}`` members by stem and emits a
    pair once its image and a caption are both seen (caption = ``.txt``, else the
    ``.json`` ``caption`` field). Member bytes are buffered as they stream past
    (the tar can't be rewound) and the image is decoded only at emit time.
    Shared by :class:`CC3MWebDataset` and the report tools.

    When ``include_key`` is set, each yielded dict also carries ``"key"`` (the
    member stem, e.g. ``"000000012"``) so callers can join per-image side data
    (re-captions) keyed by stem. Off by default so the training loader's item
    shape is unchanged.

    ``skip(stem) -> bool`` drops a stem's members WITHOUT reading their tar data
    or decoding the image — tarfile just seeks past the data blocks. This makes
    a resume over a mostly-done shard a cheap header scan (export jobs pass
    ``skip=store.exists``).

    ``on_bad_image(stem, exc)``: when set, an image that fails to decode is
    dropped (the callback observes it — count/log) and the shard continues;
    when None (the default, e.g. training) the decode error propagates.
    """
    def _emit(stem, slot, caption):
        try:
            image = Image.open(io.BytesIO(slot["image_bytes"])).convert("RGB")
        except (OSError, ValueError, SyntaxError) as exc:  # PIL decode failures
            if on_bad_image is None:
                raise
            on_bad_image(stem, exc)
            return None
        item = {"image": image, "text": caption}
        if include_key:
            item["key"] = stem
        return item

    pending: dict[str, dict] = {}
    skipped: set[str] = set()
    with tarfile.open(shard, "r") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name)
            stem = name.stem
            suffix = name.suffix.lower()
            if skip is not None and stem not in pending:
                if stem in skipped:
                    continue
                if skip(stem):
                    skipped.add(stem)
                    continue
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()

            slot = pending.setdefault(stem, {})
            if suffix in _IMG_SUFFIXES:
                slot["image_bytes"] = data
            elif suffix == ".txt":
                slot["text"] = data.decode("utf-8", "replace").strip()
            elif suffix == ".json":
                slot["json_text"] = (json.loads(data or b"{}").get("caption") or "").strip()

            caption = slot.get("text") or slot.get("json_text")
            if "image_bytes" in slot and caption:
                del pending[stem]
                item = _emit(stem, slot, caption)
                if item is not None:
                    yield item

    # Flush any stem whose caption member preceded its image at end-of-shard.
    for stem, slot in pending.items():
        caption = slot.get("text") or slot.get("json_text")
        if "image_bytes" in slot and caption:
            item = _emit(stem, slot, caption)
            if item is not None:
                yield item


def buffer_shuffled(items, *, buffer_size: int, seed: int, epoch: int, worker_id: int):
    """Reservoir-style buffer shuffle over an item iterator (per worker).

    The single implementation behind every streaming loader's ``_shuffled``
    (cc3m_wds / cc3m_recap / cc3m_grounded / recap_datacomp) — a seeding or
    shuffle-quality fix here reaches all of them identically.
    """
    if buffer_size == 1:
        yield from items
        return
    rng = random.Random(_combine_seed(seed, epoch, worker_id + 1))
    buf: list = []
    for item in items:
        if len(buf) < buffer_size:
            buf.append(item)
        else:
            j = rng.randrange(len(buf))
            out, buf[j] = buf[j], item
            yield out
    rng.shuffle(buf)
    yield from buf


class CC3MWebDataset(IterableDataset):
    """Sequentially stream image–caption pairs from CC3M-WDS tar shards.

    Args:
        root:         dir containing ``cc3m-<split>-*.tar`` shards.
        split:        ``"train"`` or ``"validation"`` (selects the shard glob).
        dataset_size: total sample count for the split; used only for
                      ``__len__`` (scheduler calibration) — streaming can't know
                      it cheaply, so it is explicit (fail-fast, no silent guess).
        transform:    torchvision-style transform; applied per image when set,
                      else raw PIL is yielded (a collate applies the transform).
        buffer_size:  per-worker shuffle buffer (items mixed before each draw).
                      1 = no buffer shuffle (deterministic in shard order).
        shuffle_seed: base RNG seed; combined with epoch (+ worker id).
    """

    def __init__(self, root, split, dataset_size, *, transform=None, buffer_size=1, shuffle_seed=0):
        if int(buffer_size) < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self.root = Path(root)
        self.split = str(split)
        self.shards = sorted(self.root.glob(f"cc3m-{self.split}-*.tar"))
        if not self.shards:
            raise FileNotFoundError(
                f"no CC3M-WDS shards matching 'cc3m-{self.split}-*.tar' under {self.root} "
                "— check data.dataset_folder / data.split, or wait for the download."
            )
        self.dataset_size = int(dataset_size)
        self.transform = transform
        self.buffer_size = int(buffer_size)
        self.shuffle_seed = int(shuffle_seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        # Whole-stream estimate (NOT per-rank); the Trainer divides by world.
        return self.dataset_size

    # ------------------------------------------------------------------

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

        def _raw():
            for shard in my_shards:
                yield from iter_shard_pairs(shard)

        n = 0
        for item in self._shuffled(_raw()):
            if self.transform is not None:
                item = {"image": self.transform(item["image"]), "text": item["text"]}
            n += 1
            yield item

        if my_shards and n == 0:
            # Every assigned shard yielded nothing — systematic (corrupt shards /
            # wrong glob), not bad luck. Shout rather than hand the trainer an
            # empty epoch.
            logger.error(
                "CC3MWebDataset worker %d: %d shards yielded 0 items — check the "
                "shard files under %s.", wid, len(my_shards), self.root,
            )
