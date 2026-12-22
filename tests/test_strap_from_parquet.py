"""The released STRAP Parquet files convert to a store the training loaders read."""
from __future__ import annotations

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from datasets.api_annotations import ApiAnnotationSource
from datasets.cc3m.cc3m import CC3M
from scripts.preprocess import strap_from_parquet as sfp


def _annotation(i):
    return {"image_summary": f"é {i}", "scene_context": "", "objects": [], "interactions": [],
            "global_text": [], "uncertain_or_ambiguous_items": []}


def _uid(caption, url):
    return hashlib.md5((caption + url).encode("utf-8")).hexdigest()


def _release(folder, column, joins, n_files=2):
    folder.mkdir(parents=True)
    for f in range(n_files):
        rows = list(enumerate(joins))[f::n_files]
        table = pa.table({column: [j for _, j in rows],
                          "annotation_json": [json.dumps(_annotation(i)) for i, _ in rows]})
        pq.write_table(table, folder / f"train-{f:05d}-of-{n_files:05d}.parquet")


def _image(tree, shard, stem, caption, url):
    (tree / shard).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(tree / shard / f"{stem}.jpg")
    (tree / shard / f"{stem}.json").write_text(json.dumps({"caption": caption, "url": url}))


def test_cc3m(tmp_path, monkeypatch):
    joins = ["003111502", "000000007", "000012345"]
    _release(tmp_path / "pq", "cc3m_wds_key", joins)
    body = "object_parts/00000/000000007\nobject_parts/00001/000012345\nobject_parts/00311/003111502\n"
    monkeypatch.setitem(sfp.PAPER_INDEX_SHA256, "cc3m", hashlib.sha256(body.encode()).hexdigest())
    index = tmp_path / "idx" / "cc3m.txt"
    keys = sfp.convert("cc3m", tmp_path / "pq", tmp_path / "ann", index)
    assert index.read_text() == body and keys == body.split()
    source = ApiAnnotationSource(tmp_path / "ann", key_index=index)
    for i, j in enumerate(joins):
        raw = source.lookup(f"object_parts/{j[:5]}/{j}")
        assert raw == _annotation(i)
        assert source.parse(raw).image_summary == f"é {i}"


def test_datacomp_rows_follow_their_image(tmp_path):
    images = [("00000", "000000003", "a", "http://x/a"), ("00007", "000070001", "bé", "http://x/b"),
              ("00007", "000070002", "extra", "http://x/not-in-strap")]
    for image in images:
        _image(tmp_path / "img" / "train", *image)
    # Row 1 has no image (a dead link).
    _release(tmp_path / "pq", "uid",
             [_uid("bé", "http://x/b"), _uid("gone", "http://x/c"), _uid("a", "http://x/a")])
    index = tmp_path / "dc.txt"
    sfp.convert("datacomp", tmp_path / "pq", tmp_path / "ann", index, tmp_path / "img" / "train")
    source = ApiAnnotationSource(tmp_path / "ann", key_index=index)
    data = CC3M(tmp_path / "img", split="train", api_annotations=source, only_annotated=True)
    metas = [data[i][2] for i in range(len(data))]
    found = {m["caption"]: source.lookup(data._annotation_key(m["image_path"])) for m in metas}
    assert found == {"a": _annotation(2), "bé": _annotation(0)}


def test_rows_with_the_same_uid_get_one_image_each(tmp_path):
    for stem in ("000000001", "000000002"):
        _image(tmp_path / "img", "00000", stem, "a", "u")
    _release(tmp_path / "pq", "uid", [_uid("a", "u")] * 2, n_files=1)
    keys = sfp.convert("datacomp", tmp_path / "pq", tmp_path / "ann", tmp_path / "i.txt",
                       tmp_path / "img")
    assert keys == ["object_parts/00000/000000001", "object_parts/00000/000000002"]


def test_rerun_resumes_and_protects_the_index(tmp_path):
    _release(tmp_path / "pq", "cc3m_wds_key", ["000000001", "000000002"])
    args = ("cc3m", tmp_path / "pq", tmp_path / "ann", tmp_path / "i.txt")
    sfp.convert(*args)
    kept = tmp_path / "ann/object_parts/00000/000000001.json"
    kept.write_text("{}")
    (tmp_path / "ann/object_parts/00000/000000002.json").unlink()
    sfp.convert(*args)
    assert kept.read_text() == "{}"
    assert json.loads((kept.parent / "000000002.json").read_text()) == _annotation(1)
    (tmp_path / "i.txt").write_text("other\n")
    with pytest.raises(FileExistsError):
        sfp.convert(*args)
    sfp.convert(*args, overwrite=True)
    assert json.loads(kept.read_text()) == _annotation(0)


def test_bad_inputs_are_refused(tmp_path):
    _release(tmp_path / "pq", "cc3m_wds_key", ["000000001", "000000001"])
    out = (tmp_path / "ann", tmp_path / "i.txt")
    with pytest.raises(ValueError, match="repeats"):
        sfp.convert("cc3m", tmp_path / "pq", *out)
    (tmp_path / "pq/train-00000-of-00002.parquet").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        sfp.convert("cc3m", tmp_path / "pq", *out)
    _release(tmp_path / "dc", "uid", [_uid("a", "u")], n_files=1)
    _image(tmp_path / "img", "00000", "000000001", "a", "another url")
    with pytest.raises(ValueError, match="None of the 1 STRAP rows"):
        sfp.convert("datacomp", tmp_path / "dc", *out, tmp_path / "img")
    assert not (tmp_path / "i.txt").exists()
