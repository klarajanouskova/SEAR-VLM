"""Crop-level shuffle-buffer IterableDataset for contrastive training.

Wraps a map-style HierarchyCrops-style dataset and streams its crops + whole
images through a per-worker shuffle buffer, so each training batch mixes crops
from many different source images (more, more-diverse in-batch negatives). The
yielded items are ``{"kind": "crop"|"global", "image": PIL, "text": str}``;
``collate_shuffled`` regroups a drawn batch into the ``{crop, global}`` format.

DDP contract
------------
The stream itself shards only across DataLoader **workers** and produces the
*identical* item sequence on every DDP rank (all RNGs are seeded by
``seed``/``epoch``/``worker id`` — never by rank). Rank sharding is owned by
``accelerator.prepare(dataloader)``: with ``dispatch_batches=False`` Accelerate
wraps the IterableDataset in an ``IterableDatasetShard`` that gives each rank a
disjoint slice of every ``batch_size × world`` window, so coverage is complete
and every rank sees the same number of batches (no end-of-epoch collective
desync). Do NOT add rank sharding here: combined with ``IterableDatasetShard``
it would shard twice, silently dropping ~(1 - 1/world)² of the data per epoch.
The cost of this contract is that under DDP every rank decodes all images and
keeps 1/world of the batches — acceptable while multi-GPU crop runs are rare;
revisit (e.g. bypass ``prepare`` for this loader) if that changes.
"""
from __future__ import annotations

import logging
import random

from torch.utils.data import IterableDataset, get_worker_info

from datasets.hierarchy_crops.collate import iter_crop_global_pairs

logger = logging.getLogger(__name__)


def _combine_seed(*parts: int) -> int:
    """Combine ints into one deterministic non-negative seed.

    Python 3.13's ``random.Random`` rejects tuple seeds, so we fold the parts
    into a single int (64-bit FNV-1a) for a stable, scalar seed.
    """
    h = 1469598103934665603
    for p in parts:
        h = ((h ^ (int(p) & 0xFFFFFFFFFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _worker_shard(order: list, *, wid: int, nworkers: int) -> list:
    """Slice ``order`` for one DataLoader worker.

    Workers own disjoint strided subsets whose union is all of ``order``.
    Rank sharding is deliberately NOT done here — see the module docstring's
    DDP contract (Accelerate's ``IterableDatasetShard`` owns the rank split).
    """
    return order[wid::nworkers]


class ShuffledCropStream(IterableDataset):
    """Stream a map-style crops dataset's crops + whole images, buffer-shuffled.

    Images are partitioned across DataLoader workers; the stream is identical
    on every DDP rank by construction (see module docstring). ``set_epoch``
    must be called each epoch (the Trainer does) so the per-epoch shuffle
    actually advances — and the train loader must use
    ``persistent_workers=False``, because persistent workers hold a fork-time
    copy of this object and would never observe the epoch bump.

    Args:
        base:            map-style dataset; ``base[i]`` -> ``(img, label, meta)``
                         with ``meta["crops"]`` and ``meta["global_caption"]``;
                         ``len(base)`` = number of images.
        include_global:  also emit one whole-image item per image.
        buffer_size:     items mixed before each draw (per worker).
        items_per_image: estimate used only for ``__len__`` (scheduler calibration).
        seed:            base RNG seed; combined with epoch + worker id.
    """

    def __init__(self, base, *, include_global, buffer_size, items_per_image, seed=0):
        if int(buffer_size) < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        self.base = base
        self.include_global = bool(include_global)
        self.buffer_size = int(buffer_size)
        self.items_per_image = int(items_per_image)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        # Total item-count estimate across the whole stream (NOT per-rank).
        # DataLoader divides by batch_size; the Trainer divides the resulting
        # batch count by world size, mirroring how accelerator.prepare shards
        # batches across ranks for both map-style and iterable loaders.
        return len(self.base) * self.items_per_image

    def _items_from_image(self, idx):
        img, _label, meta = self.base[idx]
        # Selection (crop captions[0] + optional non-skipped global) is shared
        # with the map-style collate via iter_crop_global_pairs.
        return [
            {"kind": kind, "image": image, "text": text}
            for kind, image, text in iter_crop_global_pairs(
                img, meta, include_global=self.include_global
            )
        ]

    def __iter__(self):
        info = get_worker_info()
        wid, nworkers = (0, 1) if info is None else (info.id, info.num_workers)

        # Same global image order on every rank+worker (seeded only by
        # seed+epoch), then sharded across workers. The buffer RNG is also
        # rank-invariant — REQUIRED so that all DDP ranks produce identical
        # streams for IterableDatasetShard's positional slicing (see module
        # docstring); a rank-dependent seed here would break coverage.
        order = list(range(len(self.base)))
        random.Random(_combine_seed(self.seed, self._epoch)).shuffle(order)
        order = _worker_shard(order, wid=wid, nworkers=nworkers)

        rng = random.Random(_combine_seed(self.seed, self._epoch, wid))
        buf: list = []
        n_yielded = 0
        for idx in order:
            for item in self._items_from_image(idx):
                if len(buf) < self.buffer_size:
                    buf.append(item)
                else:
                    j = rng.randrange(len(buf))
                    out = buf[j]
                    buf[j] = item
                    yield out
                    n_yielded += 1
        rng.shuffle(buf)
        yield from buf
        n_yielded += len(buf)
        if order and n_yielded == 0:
            # Every image in this worker's shard produced zero items — that is
            # systematic (unreadable images / empty annotations / a bad
            # extracted_root), not bad luck. Shout instead of silently giving
            # the trainer an empty epoch.
            logger.error(
                "ShuffledCropStream worker %d: %d images yielded 0 items — "
                "check image source (e.g. data.extracted_root) and annotations; "
                "the trainer is receiving no batches from this worker.",
                wid, len(order),
            )
