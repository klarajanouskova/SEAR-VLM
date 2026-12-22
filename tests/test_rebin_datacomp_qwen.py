"""Contracts for the DataComp-qwen re-bin prep (scripts/preprocess/rebin_datacomp_qwen.py).

Pinned here: the recap TAR5 binning (MEMBER9 // 10000), the ``object_parts/``
key prefix, physical-copy-not-symlink semantics, and resume-safe idempotent
skipping. A tiny tmp_path fixture store is used — the real qwen/recap trees are
never touched.
"""
from __future__ import annotations

import json
import random

import pytest

from scripts.preprocess.rebin_datacomp_qwen import (
    rebin_store,
    recap_tar5,
    sample_recap_coverage,
)


@pytest.mark.parametrize(
    "stem,expected",
    [
        ("000000050", "00000"),
        ("003629650", "00362"),
        ("000010002", "00001"),
        ("000000000", "00000"),
        ("000009999", "00000"),
        ("000010000", "00001"),
    ],
)
def test_recap_tar5_binning(stem, expected):
    assert recap_tar5(stem) == expected


def _make_src_store(root, stems):
    """Create a tiny live-qwen-style store: <root>/<SHARD8>/<MEMBER9>.json."""
    for stem in stems:
        shard = f"{int(stem) // 10:08d}"          # SHARD8 == MEMBER9 // 10
        shard_dir = root / shard
        shard_dir.mkdir(parents=True, exist_ok=True)
        (shard_dir / f"{stem}.json").write_text(
            json.dumps({"image_summary": f"img {stem}", "objects": []})
        )


def test_rebin_layout_prefix_and_copy_not_symlink(tmp_path):
    stems = ["000000050", "003629650", "000010002"]
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _make_src_store(src, stems)

    counts, reservoir = rebin_store(src_root=src, dst_root=dst, rng=random.Random(0))

    assert counts["n_source_files"] == 3
    assert counts["n_copied"] == 3
    assert counts["n_skipped_existing"] == 0
    assert counts["n_errors"] == 0

    expected = {
        "000000050": "00000",
        "003629650": "00362",
        "000010002": "00001",
    }
    for stem, tar5 in expected.items():
        out = dst / "object_parts" / tar5 / f"{stem}.json"
        assert out.is_file(), f"missing re-binned file for {stem}"
        assert not out.is_symlink(), "re-bin must be a physical copy, not a symlink"
        # Content copied verbatim.
        assert json.loads(out.read_text())["image_summary"] == f"img {stem}"


def test_rebin_is_idempotent(tmp_path):
    stems = ["000000050", "003629650", "000010002"]
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _make_src_store(src, stems)

    rebin_store(src_root=src, dst_root=dst, rng=random.Random(0))
    counts2, _ = rebin_store(src_root=src, dst_root=dst, rng=random.Random(0))

    # Second pass copies nothing — every dst already exists.
    assert counts2["n_copied"] == 0
    assert counts2["n_skipped_existing"] == 3
    assert counts2["n_errors"] == 0


def test_rebin_missing_src_root_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        rebin_store(src_root=tmp_path / "nope", dst_root=tmp_path / "dst")


def test_coverage_hit_rate(tmp_path):
    # Two of three sampled keys have a recap image on disk.
    recap = tmp_path / "recap"
    (recap / "00000").mkdir(parents=True)
    (recap / "00000" / "000000050.jpg").write_bytes(b"x")
    (recap / "00001").mkdir(parents=True)
    (recap / "00001" / "000010002.jpg").write_bytes(b"x")

    reservoir = [("00000", "000000050"), ("00001", "000010002"), ("00362", "003629650")]
    cov = sample_recap_coverage(reservoir=reservoir, recap_images_root=recap)
    assert cov["coverage_sample"] == 3
    assert cov["coverage_recap_hits"] == 2
    assert cov["coverage_hit_rate"] == pytest.approx(2 / 3)
