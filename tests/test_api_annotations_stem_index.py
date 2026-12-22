"""ApiAnnotationSource stem-allowlist — restrict indexing to a shared image set.

Two annotation stores (e.g. qwen basic/fine/brief vs long GPT-4V captions) cover
overlapping-but-different CC3M images. To compare caption SOURCES on the SAME images,
both are restricted to the intersection of their stems via ``include_stems``. This
tests that the allowlist keeps exactly the listed stems and drops the rest, regardless
of the ``object_parts/<shard>/<stem>.json`` nesting.
"""
from __future__ import annotations

import json

from datasets.api_annotations import ApiAnnotationSource


def _write(root, key: str, payload: dict | None = None) -> None:
    p = root / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload if payload is not None else {"objects": []}))


def test_include_stems_filters_to_the_allowlist(tmp_path):
    root = tmp_path / "store"
    # nested exactly like the real stores: object_parts/<shard>/<stem>.json
    _write(root, "object_parts/00025/000254885")
    _write(root, "object_parts/00025/000259942")
    _write(root, "object_parts/00044/000449846")

    allow = frozenset({"000254885", "000449846"})  # keep 2 of 3, across shards
    src = ApiAnnotationSource(root, include_stems=allow)

    stems = {k.rsplit("/", 1)[-1] for k in src.annotated_keys}
    assert stems == allow
    assert "object_parts/00025/000259942" not in src.annotated_keys
    # the kept keys still resolve (full nested key -> parsed annotation)
    assert src.lookup("object_parts/00044/000449846") is not None
    assert src.lookup("object_parts/00025/000259942") is None


def test_no_allowlist_indexes_everything(tmp_path):
    root = tmp_path / "store"
    for stem in ("000000001", "000000002", "000000003"):
        _write(root, f"object_parts/00000/{stem}")
    src = ApiAnnotationSource(root)                       # no include_stems
    assert len(src.annotated_keys) == 3


def test_underscore_manifests_still_skipped_under_allowlist(tmp_path):
    root = tmp_path / "store"
    _write(root, "object_parts/00000/000000001")
    (root / "_conversion_summary.json").write_text("{}")   # manifest, must be skipped
    src = ApiAnnotationSource(root, include_stems=frozenset({"000000001", "_conversion_summary"}))
    assert src.annotated_keys == frozenset({"object_parts/00000/000000001"})
