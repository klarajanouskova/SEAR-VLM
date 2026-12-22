"""Tests for the Recap-DataComp-1B streaming loader.

Hermetic: each test builds a tiny synthetic WDS tar shard (jpg + json + txt)
in a temp dir, mirroring the real recap-datacomp-1b-wds layout — no dependency
on the 86 GiB download.

Run:
    python -m pytest tests/test_recap_datacomp.py -v
"""
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

FIELD_MAP = {
    "original": "caption",
    "re_caption": "re_caption",
    "re_caption_diverse": "re_caption_condition_diverse_topk",
}


def _jpeg_bytes(size=(8, 8), color=(123, 50, 200)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_shard(shards_dir: Path, name: str, rows: list[dict]) -> Path:
    """Tar with {stem}.jpg + {stem}.json + {stem}.txt per row.

    Each row dict may set: caption, re_caption, diverse, txt, image (bool),
    bad_image (bool — write undecodable garbage bytes as the .jpg member).
    """
    shards_dir.mkdir(parents=True, exist_ok=True)
    path = shards_dir / name
    with tarfile.open(path, "w") as tar:
        def _add(member_name: str, data: bytes) -> None:
            info = tarfile.TarInfo(member_name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for i, row in enumerate(rows):
            stem = f"{i:09d}"
            if row.get("image", True):
                img_bytes = b"not a real jpeg" if row.get("bad_image", False) else _jpeg_bytes()
                _add(f"{stem}.jpg", img_bytes)
            sidecar = {
                "caption": row.get("caption", f"orig {i}"),
                "re_caption": row.get("re_caption", f"recap {i}"),
                "re_caption_condition_diverse_topk": row.get("diverse", f"diverse {i}"),
                "key": stem,
            }
            _add(f"{stem}.json", json.dumps(sidecar).encode())
            _add(f"{stem}.txt", row.get("txt", row.get("caption", f"orig {i}")).encode())
    return path


def _ds(shards_root: Path, sources, **kw):
    from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset
    return RecapDataCompWebDataset(
        root=str(shards_root), dataset_size=99,
        caption_sources=sources, caption_field_map=FIELD_MAP, **kw)


def test_keyed_captions_maps_three_sources(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"caption": "c0", "re_caption": "r0", "diverse": "d0"}])
    ds = _ds(tmp_path, ["original", "re_caption", "re_caption_diverse"])
    got = dict(ds.iter_keyed_captions())
    assert got == {"00000/000000000": {
        "original": "c0", "re_caption": "r0", "re_caption_diverse": "d0"}}


def test_keys_are_shard_slash_member(tmp_path):
    _make_shard(tmp_path / "shards", "00007.tar", [{}, {}])
    ds = _ds(tmp_path, ["re_caption"])
    keys = [k for k, _ in ds.iter_keyed_captions()]
    assert keys == ["00007/000000000", "00007/000000001"]


def test_original_falls_back_to_txt_when_caption_empty(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"caption": "", "txt": "from txt"}])
    ds = _ds(tmp_path, ["original"])
    got = dict(ds.iter_keyed_captions())
    assert got == {"00000/000000000": {"original": "from txt"}}


def test_skip_predicate_drops_keys(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{}, {}, {}])
    ds = _ds(tmp_path, ["re_caption"])
    seen = {"00000/000000001"}
    keys = [k for k, _ in ds.iter_keyed_captions(skip=lambda k: k in seen)]
    assert "00000/000000001" not in keys and len(keys) == 2


def test_missing_source_skip_yields_none(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{"re_caption": ""}])
    ds = _ds(tmp_path, ["re_caption"], on_missing_caption="skip")
    got = dict(ds.iter_keyed_captions())
    assert got == {"00000/000000000": None}


def test_missing_source_error_raises(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{"re_caption": ""}])
    ds = _ds(tmp_path, ["re_caption"], on_missing_caption="error")
    with pytest.raises(KeyError):
        list(ds.iter_keyed_captions())


def test_keyed_samples_decodes_image_same_keys(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{"re_caption": "r0"}])
    ds = _ds(tmp_path, ["re_caption"])
    out = list(ds.iter_keyed_samples())
    assert len(out) == 1
    key, img, caps = out[0]
    assert key == "00000/000000000"
    assert img.size == (8, 8)
    assert caps == {"re_caption": "r0"}


def test_empty_shard_dir_raises(tmp_path):
    (tmp_path / "shards").mkdir()
    with pytest.raises(FileNotFoundError):
        _ds(tmp_path, ["re_caption"])


def test_missing_field_map_entry_raises(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{}])
    from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset
    with pytest.raises(ValueError):
        RecapDataCompWebDataset(
            root=str(tmp_path), dataset_size=1,
            caption_sources=["nonexistent"], caption_field_map=FIELD_MAP)


def test_iter_keyed_samples_systematic_miss_raises(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"re_caption": ""}, {"re_caption": ""}])
    ds = _ds(tmp_path, ["re_caption"], on_missing_caption="skip")
    with pytest.raises(RuntimeError):
        list(ds.iter_keyed_samples())


def test_iter_keyed_samples_resume_tail_caption_less_no_raise(tmp_path):
    # Resume: row0's key is already stored (skip() drops it), leaving only a
    # caption-less row1 in THIS pass. That is a realistic resume tail, not a
    # systematic field-name mismatch, so the guard must not raise (Fix B).
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"re_caption": "r0"}, {"re_caption": ""}])
    ds = _ds(tmp_path, ["re_caption"], on_missing_caption="skip")
    drop = "00000/000000000"
    out = list(ds.iter_keyed_samples(skip=lambda k: k == drop))
    assert len(out) == 1
    key, _img, captions = out[0]
    assert key == "00000/000000001"
    assert captions is None


def test_iter_keyed_samples_skip_drops_key(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{}, {}, {}])
    ds = _ds(tmp_path, ["re_caption"])
    drop = "00000/000000001"
    out = list(ds.iter_keyed_samples(skip=lambda k: k == drop))
    keys = [k for k, _, _ in out]
    assert drop not in keys
    assert len(keys) == 2


def test_iter_keyed_samples_bad_image_dropped_via_callback(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"re_caption": "r0"},
                 {"re_caption": "r1", "bad_image": True},
                 {"re_caption": "r2"}])
    ds = _ds(tmp_path, ["re_caption"])
    bad_stems = []
    out = list(ds.iter_keyed_samples(on_bad_image=lambda stem, exc: bad_stems.append(stem)))
    keys = [k for k, _, _ in out]
    assert bad_stems == ["000000001"]
    assert "00000/000000001" not in keys
    assert keys == ["00000/000000000", "00000/000000002"]


def test_iter_keyed_samples_missing_source_error_raises(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{"re_caption": ""}])
    ds = _ds(tmp_path, ["re_caption"], on_missing_caption="error")
    with pytest.raises(KeyError):
        list(ds.iter_keyed_samples())


def test_factory_builds_recap_datacomp(tmp_path):
    from omegaconf import OmegaConf
    from datasets.factory import get_dataset
    from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset

    _make_shard(tmp_path / "recap-datacomp-1b-wds" / "shards", "00000.tar",
                [{"re_caption": "r0"}, {"re_caption": "r1"}])
    cfg = OmegaConf.create({
        "path": {"data": str(tmp_path)},
        "data": {
            "dataset": "RecapDataCompWebDataset",
            "dataset_folder": "recap-datacomp-1b-wds",
            "split": None,
            "dataset_size": 2,
            "shards_subdir": "shards",
            "shard_glob": "*.tar",
            "caption_sources": ["re_caption"],
            "caption_field_map": FIELD_MAP,
            "on_missing_caption": "skip",
        },
    })
    ds = get_dataset(cfg, transform=None)
    assert isinstance(ds, RecapDataCompWebDataset)
    assert [k for k, _ in ds.iter_keyed_captions()] == \
        ["00000/000000000", "00000/000000001"]


def test_keyed_samples_original_falls_back_to_txt(tmp_path):
    """iter_keyed_samples applies the same .txt fallback as iter_keyed_captions.

    Tar member order is jpg < json < txt, so the sample must not be emitted
    before its trailing .txt member has been read.
    """
    _make_shard(tmp_path / "shards", "00000.tar",
                [{"caption": "", "txt": "from txt"}])
    ds = _ds(tmp_path, ["original"])
    out = list(ds.iter_keyed_samples())
    assert len(out) == 1
    key, img, captions = out[0]
    assert key == "00000/000000000"
    assert captions == {"original": "from txt"}


def test_dataset_size_required_raises_typeerror(tmp_path):
    """dataset_size must be required (no silent None -> 0 fallback) — a missing
    value must fail fast at construction, mirroring CC3MWebDataset."""
    _make_shard(tmp_path / "shards", "00000.tar", [{}])
    from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset
    with pytest.raises(TypeError):
        RecapDataCompWebDataset(
            root=str(tmp_path), caption_sources=["re_caption"], caption_field_map=FIELD_MAP)


def test_dataset_size_zero_raises_valueerror(tmp_path):
    _make_shard(tmp_path / "shards", "00000.tar", [{}])
    from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset
    with pytest.raises(ValueError):
        RecapDataCompWebDataset(
            root=str(tmp_path), dataset_size=0,
            caption_sources=["re_caption"], caption_field_map=FIELD_MAP)


def test_empty_shard_yields_nothing_raises_runtime_error(tmp_path):
    """A shard that matched the glob but has zero usable members (corrupt /
    truncated download) must fail fast instead of silently handing the
    trainer an empty epoch — matching the sibling loaders' epilogue guard."""
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True)
    with tarfile.open(shards_dir / "00000.tar", "w"):
        pass  # zero members
    ds = _ds(tmp_path, ["re_caption"])
    with pytest.raises(RuntimeError, match="0 items"):
        list(ds)


def test_iter_keyed_samples_decompression_bomb_dropped_via_callback(tmp_path, monkeypatch):
    """DecompressionBombError from PIL is treated as a bad-image drop.

    Temporarily lower PIL.Image.MAX_IMAGE_PIXELS to 1 so a small 8x8
    test JPEG triggers the bomb check; verify the bomb image is dropped
    via the callback and iteration completes without raising.
    """
    from PIL import Image as PILImage

    _make_shard(tmp_path / "shards", "00000.tar",
                [{"re_caption": "r0"},
                 {"re_caption": "r1"},  # Will be the "oversized" one (bomb)
                 {"re_caption": "r2"}])
    ds = _ds(tmp_path, ["re_caption"])

    # Set MAX_IMAGE_PIXELS to 1 so images trip the bomb check on decode.
    monkeypatch.setattr(PILImage, "MAX_IMAGE_PIXELS", 1)

    bad_stems = []
    # Use skip() on row 0 to simulate a resume; this prevents the "systematic miss"
    # guard from raising when all remaining images fail to decode.
    drop = "00000/000000000"
    out = list(ds.iter_keyed_samples(
        skip=lambda k: k == drop,
        on_bad_image=lambda stem, exc: bad_stems.append(stem)))
    keys = [k for k, _, _ in out]

    # Rows 1 and 2 trip the bomb check with MAX_IMAGE_PIXELS=1.
    # With the fix, they are dropped via the callback and no yields occur.
    # Without the fix, DecompressionBombError would escape and crash the iteration.
    assert bad_stems == ["000000001", "000000002"]
    assert len(keys) == 0
