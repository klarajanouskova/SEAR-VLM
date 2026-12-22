"""Tests for the CC3M grounded-caption finetuning loader.

Hermetic: builds a tiny synthetic CC3M-WDS tar plus a matching caption-grounding
store (``<root>/<tar-stem>/<stem>.json``, GroundedCaption-shaped dicts) in a
temp dir — no dependency on the real 2.9M-image store.

Run:
    python -m pytest tests/test_cc3m_grounded.py -v
"""

import io
import json
import logging
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def _jpeg_bytes(size=(100, 80), color=(120, 60, 180)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_shard(directory: Path, name: str, stems: list[str], size=(100, 80)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with tarfile.open(path, "w") as tar:
        def _add(member_name: str, data: bytes) -> None:
            info = tarfile.TarInfo(member_name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for stem in stems:
            _add(f"{stem}.jpg", _jpeg_bytes(size))
            _add(f"{stem}.txt", f"alt text {stem}".encode())
    return path


def _record(caption: str, phrases: list[tuple[str, int, list, float]], size=(100, 80)) -> dict:
    """GroundedCaption-shaped dict: phrases = [(text, n, box_pixels, score), ...]."""
    return {
        "image_key": "k", "image_size": list(size), "caption": caption,
        "backend": "owlv2", "config": {"caption_source": "shortSV"},
        "phrases": [
            {"text": t, "start": 0, "end": len(t), "n": n,
             "regions": [{"box": box, "score": s, "source": "owlv2", "mask": None}] if box else []}
            for t, n, box, s in phrases
        ],
    }


def _write_store(root: Path, tar_stem: str, records: dict[str, dict]) -> Path:
    d = root / tar_stem
    d.mkdir(parents=True, exist_ok=True)
    for stem, rec in records.items():
        (d / f"{stem}.json").write_text(json.dumps(rec))
    return root


def _default_kwargs(**over):
    kw = dict(min_score=0.15, ngram_min=1, ngram_max=3, min_box_norm_area=0.003,
              dedup_iou=0.75, max_regions=16)
    kw.update(over)
    return kw


# ---------------------------------------------------------------------------
# select_regions — the pure filtering function
# ---------------------------------------------------------------------------


def test_select_regions_filters_and_normalises():
    from datasets.cc3m_wds.cc3m_grounded import select_regions

    rec = _record("cap", [
        ("a red car", 3, [10, 8, 50, 40], 0.9),      # kept
        ("weak", 1, [0, 0, 50, 40], 0.05),           # dropped: score < 0.15
        ("too long ngram here", 4, [0, 0, 50, 40], 0.9),  # dropped: n > ngram_max
        ("tiny", 1, [0, 0, 3, 2], 0.9),              # dropped: area < min_box_norm_area
        ("nowhere", 1, None, 0.9),                   # dropped: no regions
    ])
    kept = select_regions(rec, **_default_kwargs())
    assert [r["text"] for r in kept] == ["a red car"]
    assert kept[0]["box"] == (0.1, 0.1, 0.5, 0.5)    # normalised by (100, 80)
    assert kept[0]["n"] == 3 and kept[0]["score"] == 0.9


def test_select_regions_dedups_keeping_best_score_and_caps():
    from datasets.cc3m_wds.cc3m_grounded import select_regions

    rec = _record("cap", [
        ("red car", 2, [10, 8, 50, 40], 0.8),
        ("a red car", 3, [10, 8, 50, 40], 0.9),      # same box, higher score -> wins
        ("blue ball", 2, [60, 40, 90, 72], 0.7),
    ])
    kept = select_regions(rec, **_default_kwargs())
    assert [r["text"] for r in kept] == ["a red car", "blue ball"]

    capped = select_regions(rec, **_default_kwargs(max_regions=1))
    assert [r["text"] for r in capped] == ["a red car"]


def test_crop_box_expand_clip_and_degenerate():
    from PIL import Image

    from datasets.cc3m_wds.cc3m_grounded import crop_box

    img = Image.new("RGB", (100, 80))
    assert crop_box(img, (0.1, 0.1, 0.5, 0.5)).size == (40, 32)
    # expand grows about the centre and clips to the image
    assert crop_box(img, (0.0, 0.0, 0.5, 0.5), expand=2.0).size == (75, 60)
    assert crop_box(img, (0.5, 0.5, 0.5, 0.5)) is None  # degenerate


# ---------------------------------------------------------------------------
# CC3MGroundedWebDataset — streaming join
# ---------------------------------------------------------------------------


def _build(tmp_path, *, emit="regions", records=None, stems=("000000000", "000000001"), **over):
    from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset

    _make_shard(tmp_path / "cc3m-wds", "cc3m-train-0000.tar", list(stems))
    store = tmp_path / "store"
    if records is None:
        records = {stems[0]: _record("a red car parked.", [("a red car", 3, [10, 8, 50, 40], 0.9)])}
    _write_store(store, "cc3m-train-0000", records)
    kwargs = dict(root=str(tmp_path / "cc3m-wds"), split="train", dataset_size=len(stems),
                  grounding_root=str(store), emit=emit, val_shards=0)
    kwargs.update(over)
    return CC3MGroundedWebDataset(**kwargs)


def test_regions_mode_items_and_missing_record_skip(tmp_path):
    ds = _build(tmp_path)  # store covers only stem 0; stem 1 has no record -> skipped
    (item,) = list(ds)
    assert item["key"] == "cc3m-train-0000/000000000"
    assert item["caption"] == "a red car parked."
    assert [r["text"] for r in item["regions"]] == ["a red car"]
    x0, y0, x1, y1 = item["regions"][0]["box"]
    assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0


def test_bad_grounding_records_are_skipped_and_counted(tmp_path, caplog):
    """A corrupt-JSON file, a valid-JSON-but-missing-"image_size" file, and a
    valid-JSON-but-null-"image_size" file must all be treated like a missing
    record (counted, skipped) instead of killing the DataLoader worker with an
    unhandled JSONDecodeError/KeyError/TypeError."""
    from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset

    root = tmp_path / "cc3m-wds"
    store = tmp_path / "store"
    stems = ["000000000", "000000001", "000000002", "000000003"]
    _make_shard(root, "cc3m-train-0000.tar", stems)
    store_dir = store / "cc3m-train-0000"
    store_dir.mkdir(parents=True)
    # good record
    (store_dir / f"{stems[0]}.json").write_text(
        json.dumps(_record("a red car parked.", [("a red car", 3, [10, 8, 50, 40], 0.9)]))
    )
    # corrupt / truncated JSON
    (store_dir / f"{stems[1]}.json").write_text("{not valid json")
    # structurally-valid JSON missing the required "image_size" key
    (store_dir / f"{stems[2]}.json").write_text(json.dumps({"caption": "cap", "phrases": []}))
    # key present but null image_size -> would crash `w, h = record["image_size"]`
    (store_dir / f"{stems[3]}.json").write_text(
        json.dumps({"image_size": None, "caption": "cap", "phrases": []})
    )

    ds = CC3MGroundedWebDataset(
        root=str(root), split="train", dataset_size=len(stems),
        grounding_root=str(store), val_shards=0,
    )
    with caplog.at_level(logging.INFO, logger="datasets.cc3m_wds.cc3m_grounded"):
        items = list(ds)  # must not raise

    assert [it["key"] for it in items] == ["cc3m-train-0000/000000000"]
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 3  # one per bad file, not spammy
    summary = [r for r in caplog.records if r.levelname == "INFO"]
    assert any("3 bad" in r.getMessage() for r in summary)


def test_crops_mode_emits_crop_and_global_items(tmp_path):
    ds = _build(tmp_path, emit="crops")
    kinds = sorted(it["kind"] for it in ds)
    assert kinds == ["crop", "global"]
    by_kind = {it["kind"]: it for it in _build(tmp_path, emit="crops")}
    assert by_kind["crop"]["text"] == "a red car"
    assert by_kind["crop"]["image"].size == (40, 32)   # (0.1..0.5) of 100x80
    assert by_kind["global"]["text"] == "a red car parked."
    assert by_kind["global"]["image"].size == (100, 80)

    no_global = list(_build(tmp_path, emit="crops", include_global=False))
    assert [it["kind"] for it in no_global] == ["crop"]


def test_all_regions_filtered_raises_instead_of_silent_empty(tmp_path):
    with pytest.raises(RuntimeError, match="0 items"):
        list(_build(tmp_path, min_score=0.99))


def test_train_val_tar_holdout_is_disjoint(tmp_path):
    from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset

    root = tmp_path / "cc3m-wds"
    store = tmp_path / "store"
    for i in range(3):
        _make_shard(root, f"cc3m-train-000{i}.tar", ["000000000"])
        _write_store(store, f"cc3m-train-000{i}",
                     {"000000000": _record(f"cap {i}", [("a red car", 3, [10, 8, 50, 40], 0.9)])})
    kw = dict(root=str(root), split="train", dataset_size=3, grounding_root=str(store),
              val_shards=1)
    train = CC3MGroundedWebDataset(role="train", **kw)
    val = CC3MGroundedWebDataset(role="val", **kw)
    assert [s.name for s in val.shards] == ["cc3m-train-0002.tar"]
    assert [s.name for s in train.shards] == ["cc3m-train-0000.tar", "cc3m-train-0001.tar"]
    assert {it["key"] for it in train}.isdisjoint({it["key"] for it in val})


def test_factory_builds_grounded_loader(tmp_path):
    from omegaconf import OmegaConf

    from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset
    from datasets.factory import get_dataset

    _make_shard(tmp_path / "cc3m-wds", "cc3m-train-0000.tar", ["000000000"])
    _write_store(tmp_path / "store", "cc3m-train-0000",
                 {"000000000": _record("cap", [("a red car", 3, [10, 8, 50, 40], 0.9)])})
    cfg = OmegaConf.create({
        "path": {"data": str(tmp_path)},
        "data": {
            "dataset": "CC3MGroundedWebDataset", "dataset_folder": "cc3m-wds",
            "split": "train", "dataset_size": 1, "buffer_size": 1, "shuffle_seed": 0,
            "grounding_root": str(tmp_path / "store"), "emit": "regions",
            "min_score": 0.15, "ngram_min": 1, "ngram_max": 3,
            "min_box_norm_area": 0.003, "dedup_iou": 0.75, "max_regions": 16,
            "crop_expand": 1.0, "include_global": True, "val_shards": 0,
        },
    })
    ds = get_dataset(cfg)
    assert isinstance(ds, CC3MGroundedWebDataset)
    (item,) = list(ds)
    assert item["regions"] and item["caption"] == "cap"


# ---------------------------------------------------------------------------
# GroundedRegionCollator — RegionCollator output contract
# ---------------------------------------------------------------------------


def test_grounded_region_collator_contract():
    import torch

    from datasets.collate_region import GroundedRegionCollator

    collator = GroundedRegionCollator(image_size=32, patch_size=16)
    batch = [
        {"image": torch.zeros(3, 32, 32), "caption": "cap A", "key": "t/0",
         "regions": [{"box": (0.0, 0.0, 0.5, 0.5), "text": "a red car", "score": 0.9},
                     {"box": (0.5, 0.5, 1.0, 1.0), "text": "blue ball", "score": 0.7}]},
        {"image": torch.ones(3, 32, 32), "caption": "cap B", "key": "t/1",
         "regions": [{"box": (0.0, 0.0, 1.0, 1.0), "text": "Whole Scene", "score": 0.5}]},
    ]
    out = collator(batch)
    assert out["pixel_values"].shape == (2, 3, 32, 32)
    assert out["captions"] == ["cap A", "cap B"]
    assert out["region_image_idx"].tolist() == [0, 0, 1]
    assert out["region_texts"] == ["a red car", "blue ball", "Whole Scene"]
    assert out["region_text_keys"][2] == "whole scene"          # default lower keyer
    r, k = out["region_indices_pad"].shape
    assert r == 3 and out["region_mask"].shape == (r, k)
    # 32px/16px patches: a (0,0,.5,.5) box covers exactly patch 0; full box all 4.
    assert out["region_indices_pad"][0, 0].item() == 0
    assert out["region_mask"][2].sum().item() == 4
    assert out["diag"]["regions_total"] == 3
    assert out["region_meta"][0]["image_name"] == "t/0"

    empty = collator([{"image": torch.zeros(3, 32, 32), "caption": "c", "key": "t/2",
                       "regions": []}])
    assert empty["pixel_values"] is None and empty["region_texts"] == []
