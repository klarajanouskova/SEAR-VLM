"""ApiAnnotationSource frozen key index — pin the source to an exact key set.

The training recipes pass ``key_index`` so a run reads exactly the keys of a
frozen snapshot, however many annotation files the store holds. These tests pin
the contract: on-disk keys outside the index are ignored, and a missing index
file or an indexed key with no annotation file fails loudly instead of training
on a different set.
"""
from __future__ import annotations

import json

import pytest

from datasets.api_annotations import ApiAnnotationSource


def _write(root, key: str) -> None:
    p = root / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"objects": []}))


def _store(tmp_path):
    root = tmp_path / "store"
    for key in ("object_parts/00000/a", "object_parts/00000/b", "object_parts/00001/c"):
        _write(root, key)
    return root


def test_key_index_restricts_the_source_to_the_indexed_keys(tmp_path):
    root = _store(tmp_path)
    index = tmp_path / "index.frozen.txt"
    # header comments and blank lines are skipped, exactly as freeze_annot_index writes them
    index.write_text("# root: store\n\nobject_parts/00000/a\nobject_parts/00001/c\n")

    src = ApiAnnotationSource(root, key_index=index)

    assert src.annotated_keys == frozenset({"object_parts/00000/a", "object_parts/00001/c"})
    assert src.lookup("object_parts/00000/a") is not None
    # present on disk, absent from the index: must not be served
    assert src.lookup("object_parts/00000/b") is None


def test_missing_index_file_fails(tmp_path):
    root = _store(tmp_path)
    with pytest.raises(FileNotFoundError, match="Annotation key index not found"):
        ApiAnnotationSource(root, key_index=tmp_path / "nope.txt")


def test_indexed_key_without_an_annotation_file_fails(tmp_path):
    root = _store(tmp_path)
    index = tmp_path / "index.frozen.txt"
    index.write_text("object_parts/00000/a\nobject_parts/00009/missing\n")
    with pytest.raises(FileNotFoundError, match="1 of 2 keys in the frozen index"):
        ApiAnnotationSource(root, key_index=index)


def test_empty_index_fails(tmp_path):
    root = _store(tmp_path)
    index = tmp_path / "index.frozen.txt"
    index.write_text("# only a header\n\n")
    with pytest.raises(ValueError, match="contains no keys"):
        ApiAnnotationSource(root, key_index=index)


def test_key_index_does_not_walk_the_whole_store(tmp_path, monkeypatch):
    """With an index, only the indexed directories are listed (no recursive scan)."""
    root = _store(tmp_path)
    index = tmp_path / "index.frozen.txt"
    index.write_text("object_parts/00000/a\n")

    def _no_scan(self):
        raise AssertionError("full store scan with a key index")

    monkeypatch.setattr(ApiAnnotationSource, "_scan_keys", _no_scan)
    src = ApiAnnotationSource(root, key_index=index)
    assert src.annotated_keys == frozenset({"object_parts/00000/a"})


def test_key_index_with_a_flat_store(tmp_path):
    root = tmp_path / "flat"
    for key in ("abc", "def"):
        _write(root, key)
    index = tmp_path / "index.frozen.txt"
    index.write_text("abc\n")
    assert ApiAnnotationSource(root, key_index=index).annotated_keys == frozenset({"abc"})


@pytest.mark.parametrize(
    "bad_key",
    [
        "object_parts/00000/_manifest",   # underscore files are never annotations
        "object_parts/00000/../00000/a",  # not the spelling the scan produces
        "object_parts//00000/a",
        "./object_parts/00000/a",
        "object_parts/00000",             # a directory, not a file
    ],
)
def test_indexed_keys_the_scan_would_not_produce_are_missing(tmp_path, bad_key):
    root = _store(tmp_path)
    _write(root, "object_parts/00000/_manifest")
    index = tmp_path / "index.frozen.txt"
    index.write_text(f"object_parts/00000/a\n{bad_key}\n")
    with pytest.raises(FileNotFoundError, match="1 of 2 keys in the frozen index"):
        ApiAnnotationSource(root, key_index=index)


def test_present_keys_agrees_with_the_full_scan(tmp_path):
    """The listing shortcut finds exactly the indexed keys the full scan finds."""
    root = _store(tmp_path)
    for key in ("top", "object_parts/00001/d.v2", "other/deep/er/e", "object_parts/00000/_meta"):
        _write(root, key)
    src = ApiAnnotationSource(root)
    scanned = set(src.annotated_keys)
    wanted = scanned | {"object_parts/00000/_meta", "nope/x", "object_parts/00001/zzz", "other/deep"}
    assert src._present_keys(wanted) == scanned


def test_key_index_with_a_stem_allowlist_still_requires_every_indexed_key(tmp_path):
    root = _store(tmp_path)
    index = tmp_path / "index.frozen.txt"
    index.write_text("object_parts/00000/a\nobject_parts/00000/b\n")
    with pytest.raises(FileNotFoundError, match="1 of 2 keys in the frozen index"):
        ApiAnnotationSource(root, key_index=index, include_stems=frozenset({"a"}))
    src = ApiAnnotationSource(root, key_index=index, include_stems=frozenset({"a", "b"}))
    assert src.annotated_keys == frozenset({"object_parts/00000/a", "object_parts/00000/b"})
