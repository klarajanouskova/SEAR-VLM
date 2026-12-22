"""Tests for the dataset loading layer.

Two parts:

* **Unit tests** — hermetic, no data on disk. Exercise the ``BaseDataset``
  contract: ``_gather_samples`` arity handling, the ``only_annotated`` filter
  keeping the parallel lists aligned (the desync regression), and the
  annotation-coverage check.
* **Integration smoke test** — builds every ``conf/data/*.yaml`` through
  ``datasets.factory.get_dataset`` and pulls the first/last sample. Datasets
  with no data on disk are skipped, not failed.

Run:
    python -m pytest tests/test_datasets.py -v
    python -m pytest tests/test_datasets.py -v -m "not integration"   # unit only
    # or directly:
    python tests/test_datasets.py
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets.base_dataset import BaseDataset

_ROOT = Path(__file__).parent.parent
_CONF_DIR = _ROOT / "conf"
_DATA_CONF_DIR = _CONF_DIR / "data"


# ===========================================================================
# Test doubles
# ===========================================================================

class _StubImage:
    """Minimal stand-in for a PIL image — enough for BaseDataset.__getitem__."""
    size = (8, 8)


class _FakeDataset(BaseDataset):
    """BaseDataset whose samples are injected directly, no filesystem access."""

    def __init__(self, samples, **kwargs):
        self._samples = samples
        super().__init__(root="/fake", split=None, **kwargs)

    def _gather_samples(self):
        return self._samples

    @staticmethod
    def load_image(path):
        return _StubImage()


class _FakeAnnotationSource:
    """Implements the AnnotationSource protocol over an in-memory key set."""

    def __init__(self, keys):
        self._keys = frozenset(keys)

    @property
    def annotated_keys(self):
        return self._keys

    def lookup(self, key):
        return None  # presence is keyed by annotated_keys; payload irrelevant here


def _samples(n):
    """n samples as (path, label, extra_meta) with the index encoded in meta."""
    return [(f"img_{i}.jpg", i, {"orig_idx": i}) for i in range(n)]


# ===========================================================================
# Unit: text_meta() image-free hook (sidecar captions for a text-only pass)
# ===========================================================================

def test_text_meta_merges_text_only_extra_hook():
    """A subclass whose caption is loaded image-free (e.g. from a sidecar in
    _get_metadata) exposes it to a text-only pass by overriding _text_only_extra;
    text_meta() must merge it so concept extraction sees the caption."""
    class _CaptionDataset(_FakeDataset):
        def _text_only_extra(self, img_path):
            return {"caption": f"cap::{img_path}"}

    ds = _CaptionDataset([("a.jpg", 0), ("b.jpg", 1)])
    _label, meta = ds.text_meta(1)
    assert meta["caption"] == "cap::b.jpg"


def test_text_meta_default_hook_is_noop():
    """Datasets that don't override the hook get no extra keys (COCO-style
    captions already ride in via _gather_samples extra_meta / _sample_meta)."""
    ds = _FakeDataset([("a.jpg", 0)])
    _label, meta = ds.text_meta(0)
    assert "caption" not in meta


def test_cc3m_text_only_extra_reads_sidecar_caption(tmp_path):
    """CC3M loads its caption from a {key}.json sidecar in _get_metadata; the
    text-only hook reads the same sidecar image-free."""
    from datasets.cc3m.cc3m import CC3M
    (tmp_path / "0001.json").write_text(json.dumps({"caption": "a cat", "uid": "u1"}))
    ds = object.__new__(CC3M)                       # bypass filesystem __init__
    assert ds._text_only_extra(str(tmp_path / "0001.jpg")) == {"caption": "a cat"}
    # a missing sidecar yields an empty caption, never raises
    assert ds._text_only_extra(str(tmp_path / "nope.jpg")) == {"caption": ""}


def test_datacomp_text_only_extra_reads_tar_sidecar():
    """DataComp loads its alt-text from the tar sidecar in _get_metadata; the
    text-only hook resolves the same caption without opening the image."""
    from datasets.datacomp.datacomp import DataComp
    ds = object.__new__(DataComp)                   # bypass tar-tree __init__
    ds._extracted_root = None
    ds._allow_missing_sidecars = True
    ds._reader = SimpleNamespace(
        extract_json=lambda sref: {"caption": "a dog", "uid": "u2"},
        extract_text=lambda sref: "",
    )
    assert ds._text_only_extra("/x/0.tar#000.jpg") == {"caption": "a dog"}
    # extracted-image mode has no tar sidecar → empty (captions come from API annot)
    ds._extracted_root = Path("/somewhere")
    assert ds._text_only_extra("/x/0.tar#000.jpg") == {"caption": ""}


# ===========================================================================
# Unit: _gather_samples arity handling
# ===========================================================================

def test_unpack_two_tuples():
    paths, labels, meta = BaseDataset._unpack_samples([("a.jpg", 0), ("b.jpg", 1)])
    assert paths == ["a.jpg", "b.jpg"]
    assert labels == [0, 1]
    assert meta == [{}, {}]


def test_unpack_three_tuples():
    paths, labels, meta = BaseDataset._unpack_samples(
        [("a.jpg", 0, {"x": 1}), ("b.jpg", 1, {"y": 2})]
    )
    assert paths == ["a.jpg", "b.jpg"]
    assert meta == [{"x": 1}, {"y": 2}]


def test_unpack_mixed_arity():
    paths, labels, meta = BaseDataset._unpack_samples([("a.jpg", 0), ("b.jpg", 1, {"y": 2})])
    assert meta == [{}, {"y": 2}]


def test_unpack_bad_arity_raises():
    with pytest.raises(ValueError, match="path, label"):
        BaseDataset._unpack_samples([("a.jpg",)])


def test_extra_meta_merged_into_getitem():
    ds = _FakeDataset(_samples(3))
    for i in range(len(ds)):
        _, label, meta = ds[i]
        assert label == i
        assert meta["orig_idx"] == i           # extra_meta merged
        assert meta["image_path"] == f"img_{i}.jpg"  # base meta present


# ===========================================================================
# Unit: only_annotated filtering keeps the parallel lists aligned
# (regression test for the idx-desync bug)
# ===========================================================================

def test_only_annotated_filters_all_lists_in_lockstep():
    # Annotate the odd-indexed samples only.
    src = _FakeAnnotationSource({"img_1", "img_3", "img_5"})
    ds = _FakeDataset(_samples(6), api_annotations=src, only_annotated=True)

    assert len(ds) == 3
    assert len(ds.paths) == len(ds.labels) == len(ds._sample_meta) == 3
    # paths, labels and meta must all still refer to the same original samples.
    assert ds.paths == ["img_1.jpg", "img_3.jpg", "img_5.jpg"]
    assert ds.labels == [1, 3, 5]
    assert [m["orig_idx"] for m in ds._sample_meta] == [1, 3, 5]
    # __getitem__ must return self-consistent (path, label, meta) triples.
    for i in range(len(ds)):
        _, label, meta = ds[i]
        assert meta["orig_idx"] == label == int(meta["image_path"].split("_")[1].split(".")[0])


def test_only_annotated_with_nonmatching_keys_raises_coverage_error():
    # Non-empty source whose keys match nothing: the coverage check runs first
    # (before _filter_to_annotated) and raises the more specific error.
    src = _FakeAnnotationSource({"not_a_real_key"})
    with pytest.raises(ValueError, match="none match any sample"):
        _FakeDataset(_samples(4), api_annotations=src, only_annotated=True)


def test_only_annotated_empty_source_raises_removed_every_sample():
    # Empty source: coverage check returns early (no keys), then
    # _filter_to_annotated removes everything and raises its own error.
    src = _FakeAnnotationSource(set())
    with pytest.raises(ValueError, match="removed every sample"):
        _FakeDataset(_samples(4), api_annotations=src, only_annotated=True)


def test_no_filtering_without_only_annotated():
    src = _FakeAnnotationSource({"img_0"})  # matches → coverage check passes
    ds = _FakeDataset(_samples(4), api_annotations=src, only_annotated=False)
    assert len(ds) == 4


# ===========================================================================
# Unit: annotation-coverage check
# ===========================================================================

def test_coverage_check_raises_on_zero_overlap():
    src = _FakeAnnotationSource({"completely", "different", "keys"})
    with pytest.raises(ValueError, match="none match any sample"):
        _FakeDataset(_samples(4), api_annotations=src, only_annotated=False)


def test_coverage_check_passes_with_partial_overlap():
    src = _FakeAnnotationSource({"img_2"})
    ds = _FakeDataset(_samples(4), api_annotations=src, only_annotated=False)
    assert len(ds) == 4


def test_no_annotation_source_skips_checks():
    ds = _FakeDataset(_samples(4))
    assert len(ds) == 4


# ===========================================================================
# Unit: DataComp extracted-JPEG mode (hermetic, temp files only)
# ===========================================================================

def test_datacomp_extracted_root_must_exist(tmp_path):
    """A typo'd extracted_root must fail at construction — otherwise every
    __getitem__ raises FileNotFoundError, which skip-tolerant wrappers
    downgrade to warnings and the run silently trains on nothing."""
    from datasets.datacomp.datacomp import DataComp

    idx = tmp_path / "index_t.txt"
    idx.write_text("/tars/00000000.tar#000000000003.jpg\n")
    with pytest.raises(FileNotFoundError, match="extracted_root"):
        DataComp(index_path=str(idx), extracted_root=str(tmp_path / "missing"))


def test_datacomp_extracted_mode_loads_jpeg_and_stubs_tar_meta(tmp_path):
    """extracted_root mode reads <root>/<shard>/<stem>.jpg (keyed exactly like
    the annotations) and never opens the tar — caption/uid metadata are
    stubbed."""
    from PIL import Image

    from datasets.datacomp.datacomp import DataComp

    idx = tmp_path / "index_t.txt"
    idx.write_text("/tars/00000000.tar#000000000003.jpg\n")
    root = tmp_path / "extracted"
    (root / "00000000").mkdir(parents=True)
    Image.new("RGB", (5, 5)).save(root / "00000000" / "000000000003.jpg")

    ds = DataComp(index_path=str(idx), extracted_root=str(root))
    img, label, meta = ds[0]
    assert img.size == (5, 5)
    assert label is None
    assert meta["caption"] == "" and meta["uid"] is None and meta["face_bboxes"] == []


# ===========================================================================
# Unit: refinement source attaches meta["refinement"] keyed like annotations
# ===========================================================================

class _FakeRefinementSource:
    """Returns a sentinel for known keys, None otherwise (lookup-by-key only)."""

    def __init__(self, by_key):
        self._by_key = dict(by_key)

    def lookup(self, key):
        return self._by_key.get(key)


def test_refinement_attached_to_meta():
    # Annotation key is the image stem (BaseDataset default): "img_1", "img_3".
    src = _FakeRefinementSource({"img_1": "REF-1", "img_3": "REF-3"})
    ds = _FakeDataset(_samples(4), refinement=src)
    assert ds[1][2]["refinement"] == "REF-1"   # hit
    assert ds[3][2]["refinement"] == "REF-3"   # hit
    assert ds[0][2]["refinement"] is None      # miss → None, key present


def test_no_refinement_source_omits_key():
    ds = _FakeDataset(_samples(2))
    assert "refinement" not in ds[0][2]


# ===========================================================================
# Integration: every conf/data/*.yaml builds through the factory
# ===========================================================================

def _data_config_stems():
    # Abstract base configs (``base``, ``crops_base``) define shared knobs only —
    # no concrete dataset/folder — so they are not directly buildable. Skip any
    # ``*_base`` stem; concrete leaves inherit from them.
    return sorted(
        p.stem
        for p in _DATA_CONF_DIR.glob("*.yaml")
        if p.stem != "base" and not p.stem.endswith("_base")
    )


@pytest.fixture(scope="module")
def _hydra_initialized():
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONF_DIR)):
        yield
    GlobalHydra.instance().clear()


@pytest.mark.integration
@pytest.mark.parametrize("stem", _data_config_stems())
def test_dataset_builds_through_factory(stem, _hydra_initialized):
    """Build one dataset via the factory, verifying its configured paths.

    Skip vs. fail is deliberate — catch a *misconfigured* path while still
    tolerating a machine that does not have every dataset:

      * path profile or local dataset root missing -> skip
      * ``<data>/<dataset_folder>`` not present  -> skip (dataset not on this machine)
      * folder present but factory still raises  -> FAIL (wrong dataset_folder
                                                   layout or a partial download)
    """
    from hydra import compose

    from datasets.factory import get_dataset
    from util.path_config import update_path_config

    cfg = compose(config_name="dataset_demo", overrides=[f"data={stem}"])
    try:
        update_path_config(cfg, _ROOT)
    except FileNotFoundError as exc:
        pytest.skip(f"no path config found: {exc}")

    data_root = Path(cfg.path.data)
    if not data_root.is_dir():
        pytest.skip(f"benchmark data root is unavailable: {data_root}")

    # Absent dataset folder => the dataset just isn't on this machine; skip.
    # Present folder => every path the loader derives from it must be correct,
    # so any FileNotFoundError past this point is a genuine failure.
    dataset_folder = data_root / cfg.data.dataset_folder
    if not dataset_folder.exists():
        pytest.skip(
            f"{stem}: dataset folder not on this machine "
            f"({dataset_folder}) — cannot verify its paths here"
        )

    # A configured-but-absent refinement tree is "not generated on this machine"
    # (it's a preprocessing output, not shipped data) — skip, same as a missing
    # dataset folder, rather than fail. A present tree is exercised normally.
    from omegaconf import OmegaConf
    refinement_root = OmegaConf.select(cfg, "data.refinement_root", default=None)
    if refinement_root and not Path(refinement_root).is_dir():
        pytest.skip(
            f"{stem}: refinement tree not on this machine "
            f"({refinement_root}) — export the box-refinement tree first"
        )

    ds = get_dataset(cfg)

    # Streaming (IterableDataset) loaders have no map-style index — exercise
    # them by pulling the first streamed item instead of __getitem__/paths.
    from torch.utils.data import IterableDataset

    if isinstance(ds, IterableDataset):
        item = next(iter(ds), None)
        if item is None:
            pytest.skip(f"{stem}: streaming config loads but 0 items on disk")
        assert "image" in item
        # Streaming loaders carry a single "text" (CC3MWebDataset), a "captions"
        # dict of named sources (CC3MReCaptionWebDataset), or grounded regions +
        # a global "caption" (CC3MGroundedWebDataset, emit=regions).
        if "captions" in item:
            assert isinstance(item["captions"], dict) and item["captions"]
            assert all(isinstance(v, str) and v for v in item["captions"].values())
        elif "regions" in item:
            assert isinstance(item["caption"], str) and item["caption"]
            assert item["regions"] and all(
                len(r["box"]) == 4 and isinstance(r["text"], str) for r in item["regions"]
            )
        else:
            assert isinstance(item["text"], str)
        return

    n = len(ds)
    # The parallel lists must always agree — the core invariant of the refactor.
    assert len(ds.paths) == len(ds.labels) == len(ds._sample_meta) == n
    if n == 0:
        pytest.skip(f"{ds.name}: config loads but 0 samples on disk")

    # Exercise __getitem__ at both ends: this loads the actual image bytes, so
    # a successful call proves the resolved path is valid and loadable (works
    # for both filesystem datasets and tar-shard refs). Also covers the
    # 3-tuple meta merge.
    _, _, meta0 = ds[0]
    ds[n - 1]
    assert "image_path" in meta0 and "image_name" in meta0


# ===========================================================================
# Unit: ImageNet1k test_reimagenet (relabeled multilabel val) split
# ===========================================================================

def _write_reimagenet_fixture(tmp_path, rows):
    """Tiny imagenet_pytorch/val tree + reannotation.jsonl + label_names.json;
    returns the root.

    The loader reads ``reannotation.jsonl`` (already synonym-complete — no
    ``class_update_config.json`` needed) and requires ``label_names.json`` (the
    wnid order its labels index into) to verify against ``class_to_idx.json``.
    The fixture writes the in-order wnid list so the check passes; the
    mismatch test overwrites it with a bad order.
    """
    import json
    from pathlib import Path

    from PIL import Image

    ann = tmp_path / "imagenet_pytorch"
    val = ann / "val"
    for r in rows:
        p = val / r["file_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(p)
    (ann / "reannotation.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    class_to_idx_path = (
        Path(__file__).parent.parent / "datasets" / "imagenet" / "class_to_idx.json"
    )
    class_to_idx = json.loads(class_to_idx_path.read_text())
    wnids_in_order = sorted(class_to_idx, key=class_to_idx.get)
    (ann / "label_names.json").write_text(json.dumps(wnids_in_order))
    return tmp_path


def test_imagenet_reimagenet_split_parses_multilabel(tmp_path):
    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [
        {"reannotated_labels": [0, 1], "file_path": "n01440764/a.JPEG"},
        {"reannotated_labels": [2], "file_path": "n01484850/b.JPEG"},
        {"reannotated_labels": [], "file_path": "n01491361/c.JPEG"},  # category N
    ]
    root = _write_reimagenet_fixture(tmp_path, rows)
    ds = ImageNet1k(root=str(root), split="test_reimagenet")

    assert len(ds) == 3
    assert len(ds.paths) == len(ds.labels) == len(ds._sample_meta) == 3
    assert ds.labels == [[0, 1], [2], []]
    assert ds._sample_meta[0]["reannotated_labels"] == [0, 1]
    assert ds._sample_meta[2]["reannotated_labels"] == []
    img, label, meta = ds[0]
    assert img.size == (4, 4)
    assert label == [0, 1]
    assert meta["reannotated_labels"] == [0, 1]
    assert "image_path" in meta


def test_imagenet_reimagenet_labels_are_the_reannotation_directly(tmp_path):
    """No equivalence expansion: the label set is the image's reannotated
    labels as-is (already synonym-complete), deduplicated and sorted, and
    mirrored into extra_meta."""
    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [
        # 620 and 681 (a synonym group) both already listed by the reannotation.
        {"reannotated_labels": [681, 620, 620], "file_path": "n01440764/a.JPEG"},
        {"reannotated_labels": [3], "file_path": "n01484850/b.JPEG"},
    ]
    root = _write_reimagenet_fixture(tmp_path, rows)
    ds = ImageNet1k(root=str(root), split="test_reimagenet")

    assert ds.labels == [[620, 681], [3]]  # deduped + sorted, no expansion
    assert ds._sample_meta[0]["reannotated_labels"] == [620, 681]


def test_imagenet_reimagenet_drops_not_sure_minus1(tmp_path):
    """ReImageNet's -1 ('Not Sure') sentinel must be dropped before it reaches
    the multi-hot collate, where a negative index silently wraps to the last
    class. A row left with only -1 collapses to category-N (empty list)."""
    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [
        {"reannotated_labels": [-1, 5], "file_path": "n01440764/a.JPEG"},
        {"reannotated_labels": [-1], "file_path": "n01443537/b.JPEG"},
    ]
    root = _write_reimagenet_fixture(tmp_path, rows)
    ds = ImageNet1k(root=str(root), split="test_reimagenet")

    assert ds.labels == [[5], []]
    assert ds._sample_meta[0]["reannotated_labels"] == [5]
    assert ds._sample_meta[1]["reannotated_labels"] == []


def test_imagenet_reimagenet_missing_annotation_raises(tmp_path):
    """Annotations live with the data only — no repo-tree fallback."""
    from datasets.imagenet.imagenet1k import ImageNet1k

    (tmp_path / "imagenet_pytorch" / "val").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="reannotation.jsonl"):
        ImageNet1k(root=str(tmp_path), split="test_reimagenet")


def test_imagenet_reimagenet_annotations_dir_override(tmp_path):
    """When the dataset mount is read-only the annotation files can live in an
    explicit data.reimagenet_annotations_dir instead of the dataset dir."""
    import shutil

    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [{"reannotated_labels": [1], "file_path": "n01440764/a.JPEG"}]
    root = _write_reimagenet_fixture(tmp_path / "data", rows)
    ann_dir = tmp_path / "elsewhere"
    ann_dir.mkdir()
    for name in ("reannotation.jsonl", "label_names.json"):
        shutil.move(root / "imagenet_pytorch" / name, ann_dir / name)

    with pytest.raises(FileNotFoundError):
        ImageNet1k(root=str(root), split="test_reimagenet")
    ds = ImageNet1k(
        root=str(root),
        split="test_reimagenet",
        reimagenet_annotations_dir=str(ann_dir),
    )
    assert ds.labels == [[1]]


def test_imagenet_reimagenet_label_order_mismatch_raises(tmp_path):
    """If ReImageNet's label_names.json disagrees with class_to_idx.json the
    class prompts would be misaligned — must fail fast."""
    import json

    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [{"reannotated_labels": [0], "file_path": "n01440764/a.JPEG"}]
    root = _write_reimagenet_fixture(tmp_path, rows)
    (root / "imagenet_pytorch" / "label_names.json").write_text(
        json.dumps(["n99999999"] * 1000)
    )
    with pytest.raises(ValueError, match="label order"):
        ImageNet1k(root=str(root), split="test_reimagenet")


def test_imagenet_reimagenet_missing_label_names_raises(tmp_path):
    """label_names.json is required, not optional: without it the class-index
    order can't be verified, so the loader must fail fast rather than skip."""
    from datasets.imagenet.imagenet1k import ImageNet1k

    rows = [{"reannotated_labels": [0], "file_path": "n01440764/a.JPEG"}]
    root = _write_reimagenet_fixture(tmp_path, rows)
    (root / "imagenet_pytorch" / "label_names.json").unlink()
    with pytest.raises(FileNotFoundError, match="label_names.json"):
        ImageNet1k(root=str(root), split="test_reimagenet")


# ===========================================================================
# Unit: CocoInstances multilabel loader
# ===========================================================================

def _write_coco_instances_fixture(tmp_path):
    import json

    from PIL import Image

    images_dir = tmp_path / "val2017"
    images_dir.mkdir(parents=True)
    for name in ("1.jpg", "2.jpg", "3.jpg"):
        Image.new("RGB", (4, 4)).save(images_dir / name)
    coco = {
        "categories": [
            {"id": 18, "name": "dog"},
            {"id": 1, "name": "person"},
            {"id": 44, "name": "bottle"},
        ],
        "images": [
            {"id": 10, "file_name": "1.jpg"},
            {"id": 20, "file_name": "2.jpg"},
            {"id": 30, "file_name": "3.jpg"},  # no annotations -> skipped
        ],
        "annotations": [
            {"image_id": 10, "category_id": 18},
            {"image_id": 10, "category_id": 1},
            {"image_id": 10, "category_id": 18},  # duplicate category
            {"image_id": 20, "category_id": 44},
        ],
    }
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()
    (ann_dir / "instances_val2017.json").write_text(json.dumps(coco))
    return tmp_path


def test_coco_instances_multilabel(tmp_path):
    from datasets.coco_instances.coco_instances import CocoInstances

    root = _write_coco_instances_fixture(tmp_path)
    ds = CocoInstances(root=str(root), split="val")

    # Contiguous indices in category-id order: person(1)=0, dog(18)=1, bottle(44)=2.
    assert ds.class_names == ["person", "dog", "bottle"]
    assert ds.n_classes == 3
    assert len(ds) == 2  # unannotated image skipped
    assert ds.labels == [[0, 1], [2]]
    img, label, meta = ds[0]
    assert label == [0, 1]
    assert meta["class_name"] == "person / dog"
    assert meta["image_id"] == 10


def test_coco_instances_bad_split_raises(tmp_path):
    from datasets.coco_instances.coco_instances import CocoInstances

    with pytest.raises(ValueError, match="split"):
        CocoInstances(root=str(tmp_path), split="test")


# ===========================================================================
# Unit: SACo-Gold per-image multilabel grouping
# ===========================================================================

def test_saco_gold_multilabel_samples(tmp_path):
    import json

    from datasets.saco_gold.multilabel import saco_gold_multilabel_samples

    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir(parents=True)
    coco = {
        "images": [
            # img_a: two positive prompts + two negatives (one duplicated).
            {"id": 1, "file_name": "img_a.jpg", "text_input": "dog"},
            {"id": 2, "file_name": "img_a.jpg", "text_input": "cat"},
            {"id": 3, "file_name": "img_a.jpg", "text_input": "zebra"},
            {"id": 4, "file_name": "img_a.jpg", "text_input": "zebra"},
            # img_b: no positives -> dropped.
            {"id": 5, "file_name": "img_b.jpg", "text_input": "car"},
        ],
        "annotations": [
            {"image_id": 1, "bbox": [0, 0, 1, 1]},
            {"image_id": 2, "bbox": [0, 0, 1, 1]},
        ],
    }
    (ann_dir / "gold_metaclip_merged_a_release_test.json").write_text(json.dumps(coco))

    samples = saco_gold_multilabel_samples(tmp_path, "metaclip_a", max_negatives=30, seed=0)
    assert len(samples) == 1
    s = samples[0]
    assert s["positives"] == ["cat", "dog"]
    assert s["negatives"] == ["zebra"]  # deduplicated
    assert s["image_path"].endswith("images_metaclip/img_a.jpg")


# ===========================================================================
# Unit: multi-hot collate
# ===========================================================================

def test_collate_image_multihot():
    import torch

    from datasets.utils import collate_image_multihot

    collate = collate_image_multihot(num_classes=5)
    img = torch.zeros(3, 4, 4)
    batch = [(img, [0, 3], {}), (img, [], {}), (img, [4], {})]
    out = collate(batch)
    assert out["pixel_values"].shape == (3, 3, 4, 4)
    expected = torch.tensor(
        [[1, 0, 0, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=torch.bool
    )
    assert torch.equal(out["label_multihot"], expected)

    with pytest.raises(ValueError, match="out of range"):
        collate([(img, [-1], {})])
    with pytest.raises(ValueError, match="out of range"):
        collate([(img, [5], {})])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_collate_image_multihot_accepts_int_labels():
    """Single-label datasets (ImageNet 'test') run multilabel diagnostics as
    single-positive rows."""
    import torch

    from datasets.utils import collate_image_multihot

    collate = collate_image_multihot(num_classes=4)
    img = torch.zeros(3, 4, 4)
    out = collate([(img, 2, {}), (img, [0, 3], {})])
    expected = torch.tensor([[0, 0, 1, 0], [1, 0, 0, 1]], dtype=torch.bool)
    assert torch.equal(out["label_multihot"], expected)


def test_imagenet_hier_extensions_match_imagenet1k():
    from datasets.imagenet.imagenet1k import IMG_EXTENSIONS
    from datasets.imagenet.imagenet_hier_multi import _IMG_EXTS

    assert _IMG_EXTS == frozenset(IMG_EXTENSIONS)
