"""Contracts for the deterministic frozen-index subsampler
(scripts/preprocess/subsample_key_index.py).

Pinned here: exact-count sampling, determinism under a fixed seed (same seed
-> byte-identical output; different seed -> different sample), fail-fast on
n exceeding the available key count, refusal to clobber an existing output
(frozen indexes are a comparability contract, mirroring freeze_annot_index.py),
tolerance of freeze_annot_index.py-style '#' header comment lines in the
input (those must be counted as index metadata, never as keys), and atomic
output writes (a kill mid-write, e.g. a job timeout, must never leave a
truncated file at the final output path -- mirrors the temp-file + replace
pattern in freeze_annot_index.py).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.preprocess.subsample_key_index import run_subsample


def _write_index(path, n, header=False):
    lines = []
    if header:
        lines.append("# frozen annotation key index (scripts/preprocess/freeze_annot_index.py)")
        lines.append("# root: /some/store")
        lines.append(f"# kept {n} keys; excluded 0 invalid files")
    lines.extend(f"object_parts/{i:05d}/{i}" for i in range(n))
    path.write_text("\n".join(lines) + "\n")


def test_subsample_exact_count(tmp_path):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    run_subsample(index=str(src), out=str(out), n=20, seed=0)

    keys = out.read_text().splitlines()
    assert len(keys) == 20 and len(set(keys)) == 20


def test_subsample_output_is_sorted(tmp_path):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    run_subsample(index=str(src), out=str(out), n=20, seed=0)

    keys = out.read_text().splitlines()
    assert keys == sorted(keys)


def test_subsample_deterministic_same_seed(tmp_path):
    src = tmp_path / "in.txt"
    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    _write_index(src, 50)

    run_subsample(index=str(src), out=str(out_a), n=20, seed=0)
    run_subsample(index=str(src), out=str(out_b), n=20, seed=0)

    assert out_a.read_bytes() == out_b.read_bytes()


def test_subsample_different_seed_different_sample(tmp_path):
    src = tmp_path / "in.txt"
    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    _write_index(src, 50)

    run_subsample(index=str(src), out=str(out_a), n=20, seed=0)
    run_subsample(index=str(src), out=str(out_b), n=20, seed=1)

    assert out_a.read_bytes() != out_b.read_bytes()


def test_subsample_independent_of_input_order(tmp_path):
    """Sampling draws over the SORTED key list, so shuffling the input file's
    line order must not change the result for a fixed seed."""
    src_sorted = tmp_path / "sorted.txt"
    src_shuffled = tmp_path / "shuffled.txt"
    keys = [f"object_parts/{i:05d}/{i}" for i in range(50)]
    src_sorted.write_text("\n".join(keys) + "\n")
    src_shuffled.write_text("\n".join(reversed(keys)) + "\n")

    out_sorted = tmp_path / "out_sorted.txt"
    out_shuffled = tmp_path / "out_shuffled.txt"
    run_subsample(index=str(src_sorted), out=str(out_sorted), n=20, seed=0)
    run_subsample(index=str(src_shuffled), out=str(out_shuffled), n=20, seed=0)

    assert out_sorted.read_bytes() == out_shuffled.read_bytes()


def test_subsample_fails_when_n_exceeds_available(tmp_path):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    with pytest.raises(ValueError):
        run_subsample(index=str(src), out=str(out), n=100, seed=0)

    assert not out.exists()


def test_subsample_refuses_overwrite(tmp_path):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)
    out.write_text("pre-existing frozen index\n")

    with pytest.raises(ValueError):
        run_subsample(index=str(src), out=str(out), n=20, seed=0)

    # refusal must not clobber the pre-existing file
    assert out.read_text() == "pre-existing frozen index\n"


def test_subsample_ignores_header_comment_lines(tmp_path):
    """freeze_annot_index.py prepends '#' header lines to real indexes; those
    must not be counted as keys or be eligible for sampling."""
    src_with_header = tmp_path / "with_header.txt"
    src_without_header = tmp_path / "without_header.txt"
    _write_index(src_with_header, 50, header=True)
    _write_index(src_without_header, 50, header=False)

    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    run_subsample(index=str(src_with_header), out=str(out_a), n=20, seed=0)
    run_subsample(index=str(src_without_header), out=str(out_b), n=20, seed=0)

    # same 50 real keys either way -> identical draw, and no '#' line leaked in
    assert out_a.read_bytes() == out_b.read_bytes()
    assert all(not line.startswith("#") for line in out_a.read_text().splitlines())


def test_subsample_dedups_repeated_keys(tmp_path):
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    keys = [f"object_parts/{i:05d}/{i}" for i in range(30)]
    # duplicate every key once -> only 30 distinct keys available
    src.write_text("\n".join(keys + keys) + "\n")

    run_subsample(index=str(src), out=str(out), n=30, seed=0)
    result = out.read_text().splitlines()
    assert len(result) == 30 and len(set(result)) == 30

    with pytest.raises(ValueError):
        run_subsample(index=str(src), out=str(tmp_path / "too_many.txt"), n=31, seed=0)


def test_subsample_no_temp_file_left_after_success(tmp_path):
    """A successful run must leave only the final output -- no sibling .tmp
    file from the atomic-write staging step."""
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    run_subsample(index=str(src), out=str(out), n=20, seed=0)

    assert out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_subsample_write_goes_through_temp_file_first(tmp_path, monkeypatch):
    """Prove the write is atomic (temp file + rename), not a direct write to
    the final path: if the rename step fails, the final output must NOT have
    been created (a direct dst.write_text() would have already created it)."""
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    def _boom(self, target):
        raise OSError("simulated crash during atomic replace")

    monkeypatch.setattr(Path, "replace", _boom)

    with pytest.raises(OSError):
        run_subsample(index=str(src), out=str(out), n=20, seed=0)

    assert not out.exists()


def test_subsample_leftover_tmp_from_prior_crash_does_not_block_fresh_run(tmp_path):
    """A stale .tmp file left behind by a killed prior run (e.g. a job
    timeout mid-write) must not be mistaken for output, nor block a fresh
    run from producing a correct, complete result."""
    src = tmp_path / "in.txt"
    out = tmp_path / "out.txt"
    _write_index(src, 50)

    stale_tmp = out.with_suffix(out.suffix + ".tmp")
    stale_tmp.write_text("garbage from a killed prior run")

    run_subsample(index=str(src), out=str(out), n=20, seed=0)

    keys = out.read_text().splitlines()
    assert len(keys) == 20 and len(set(keys)) == 20
    assert not stale_tmp.exists()
