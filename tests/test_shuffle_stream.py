"""Hermetic tests for the crop-level shuffle-buffer IterableDataset."""
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.hierarchy_crops import shuffle_stream as ss
from datasets.hierarchy_crops.shuffle_stream import ShuffledCropStream


class _FakeBase:
    """Map-style base: image i yields k crops (text 'i{i}c{j}') + global 'i{i}g'."""
    def __init__(self, n_images, crops_per_image):
        self.n, self.k = n_images, crops_per_image

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        crops = [{"image": Image.new("RGB", (4, 4)), "captions": [f"i{i}c{j}"]}
                 for j in range(self.k)]
        return Image.new("RGB", (8, 8)), None, {"crops": crops, "global_caption": f"i{i}g"}


def _drain(stream):
    return [it["text"] for it in stream]


def test_yields_every_item_once_no_loss_or_dup():
    base = _FakeBase(5, 3)  # 5 imgs * (3 crops + 1 global) = 20 items
    stream = ShuffledCropStream(base, include_global=True, buffer_size=4,
                               items_per_image=4, seed=0)
    texts = _drain(stream)
    assert len(texts) == 20
    expected = Counter(
        [f"i{i}c{j}" for i in range(5) for j in range(3)] + [f"i{i}g" for i in range(5)]
    )
    assert Counter(texts) == expected


def test_buffer_mixes_sources():
    base = _FakeBase(20, 4)  # 100 items
    stream = ShuffledCropStream(base, include_global=True, buffer_size=40,
                               items_per_image=5, seed=1)
    texts = _drain(stream)
    # source image id = leading 'i<NUM>' token; an early window must span many images.
    def src(t): return t.split("c")[0].split("g")[0]   # 'i{N}'
    early = {src(t) for t in texts[:20]}
    assert len(early) > 5   # not all from one/two images


def test_deterministic_per_seed():
    base = _FakeBase(8, 3)
    a = _drain(ShuffledCropStream(base, include_global=True, buffer_size=6, items_per_image=4, seed=2))
    b = _drain(ShuffledCropStream(base, include_global=True, buffer_size=6, items_per_image=4, seed=2))
    c = _drain(ShuffledCropStream(base, include_global=True, buffer_size=6, items_per_image=4, seed=3))
    assert a == b
    assert a != c


def test_len_is_item_estimate():
    base = _FakeBase(10, 4)
    stream = ShuffledCropStream(base, include_global=True, buffer_size=8, items_per_image=5, seed=0)
    assert len(stream) == 50   # 10 * 5


def test_excludes_global_when_disabled():
    base = _FakeBase(4, 2)
    stream = ShuffledCropStream(base, include_global=False, buffer_size=4, items_per_image=2, seed=0)
    texts = _drain(stream)
    assert all(t.endswith("c0") or t.endswith("c1") for t in texts)  # no '..g'
    assert len(texts) == 8


def test_worker_sharding_partitions_without_overlap(monkeypatch):
    base = _FakeBase(12, 2)  # 36 items total
    full = Counter(_drain(ShuffledCropStream(base, include_global=True, buffer_size=8,
                                            items_per_image=3, seed=5)))

    class _WI:
        def __init__(self, wid, n): self.id, self.num_workers = wid, n

    def shard(wid):
        monkeypatch.setattr(ss, "get_worker_info", lambda: _WI(wid, 2))
        return Counter(_drain(ShuffledCropStream(base, include_global=True, buffer_size=8,
                                                items_per_image=3, seed=5)))
    s0, s1 = shard(0), shard(1)
    assert (s0 + s1) == full          # union of both shards == all items, no loss/dup
    assert set(s0).isdisjoint(s1)     # image-level sharding -> strictly disjoint


def test_worker_shard_partitions_disjoint_and_complete():
    """The pure shard helper: every worker owns a disjoint subset whose union
    is the whole order — for any num_workers. (Rank sharding is deliberately
    NOT done here; Accelerate's IterableDatasetShard owns it — see below.)"""
    from datasets.hierarchy_crops.shuffle_stream import _worker_shard
    order = list(range(37))  # uneven on purpose
    for nworkers in (1, 2, 3, 5):
        seen: list[int] = []
        for wid in range(nworkers):
            seen.extend(_worker_shard(order, wid=wid, nworkers=nworkers))
        assert sorted(seen) == order          # complete, nothing lost
        assert len(seen) == len(set(seen))    # disjoint, nothing duplicated


def test_stream_is_rank_invariant():
    """DDP contract: the stream must yield the *identical* item sequence on
    every rank (no rank-dependent RNG/sharding) so that Accelerate's
    IterableDatasetShard positional slicing gives disjoint, complete coverage.
    A fresh stream with the same seed/epoch must reproduce exactly."""
    base = _FakeBase(12, 2)
    def run():
        s = ShuffledCropStream(base, include_global=True, buffer_size=8,
                               items_per_image=3, seed=5)
        s.set_epoch(1)
        return _drain(s)
    assert run() == run()


def test_composition_with_accelerate_shard_covers_everything():
    """Regression for the DDP double-sharding bug: with dispatch_batches=False
    Accelerate wraps the stream in IterableDatasetShard, which slices each
    batch_size×world window across ranks. Composed with the (rank-invariant)
    stream, the per-rank shards must be disjoint and their union complete —
    previously the stream also rank-sharded itself, so the composition
    silently dropped ~(1 - 1/world) of the data each epoch."""
    from accelerate.data_loader import IterableDatasetShard

    base = _FakeBase(12, 2)  # 36 items; bs=3 × world=2 → 6 exact windows
    world, bs = 2, 3
    per_rank = []
    for rank in range(world):
        stream = ShuffledCropStream(base, include_global=True, buffer_size=8,
                                    items_per_image=3, seed=5)
        sharded = IterableDatasetShard(
            stream, batch_size=bs, drop_last=True,
            num_processes=world, process_index=rank,
        )
        per_rank.append([it["text"] for it in sharded])
    full = Counter(_drain(ShuffledCropStream(base, include_global=True, buffer_size=8,
                                            items_per_image=3, seed=5)))
    assert Counter(per_rank[0]) + Counter(per_rank[1]) == full   # complete, no dup
    assert set(per_rank[0]).isdisjoint(per_rank[1])              # disjoint
    assert len(per_rank[0]) == len(per_rank[1])                  # equal batch counts


def test_len_is_global_estimate_not_per_rank():
    """__len__ reports the GLOBAL item estimate; the Trainer divides batch
    counts by world size (mirroring how prepare() shards batches)."""
    base = _FakeBase(10, 4)
    stream = ShuffledCropStream(base, include_global=True, buffer_size=8, items_per_image=5, seed=0)
    assert len(stream) == 50   # 10 * 5, regardless of any DDP context


def test_epoch_advances_reshuffle():
    """set_epoch must change the yielded order (per-epoch reshuffle)."""
    base = _FakeBase(12, 2)
    s = ShuffledCropStream(base, include_global=True, buffer_size=8,
                           items_per_image=3, seed=5)
    e0 = _drain(s)
    s.set_epoch(1)
    e1 = _drain(s)
    assert Counter(e0) == Counter(e1)   # same items either way
    assert e0 != e1                     # different order


def test_collate_shuffled_groups_by_kind():
    import torch
    from torchvision import transforms as T
    from finetune.tasks.crop_contrastive import collate_shuffled
    items = [
        {"kind": "crop", "image": Image.new("RGB", (8, 8)), "text": "a cat"},
        {"kind": "global", "image": Image.new("RGB", (8, 8)), "text": "a room"},
        {"kind": "crop", "image": Image.new("RGB", (8, 8)), "text": "a dog"},
    ]
    out = collate_shuffled(items, transform=T.ToTensor())
    assert out["crop"]["text_labels"] == ["a cat", "a dog"]
    assert out["crop"]["pixel_values"].shape == (2, 3, 8, 8)
    assert out["global"]["text_labels"] == ["a room"]
    assert out["global"]["pixel_values"].shape == (1, 3, 8, 8)


def test_collate_shuffled_single_kind_and_empty():
    import pytest as _pytest
    from torchvision import transforms as T
    from finetune.tasks.crop_contrastive import collate_shuffled
    only_crop = collate_shuffled(
        [{"kind": "crop", "image": Image.new("RGB", (8, 8)), "text": "x"}], transform=T.ToTensor())
    assert only_crop["global"] is None and only_crop["crop"]["text_labels"] == ["x"]
    with _pytest.raises(ValueError):
        collate_shuffled([], transform=T.ToTensor())
