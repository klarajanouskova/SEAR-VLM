"""Unit tests for the ovseg loaders — synthetic dataset trees + label mapping.

Everything here is hermetic (tmp_path trees); a final integration smoke against
the real on-disk datasets is skipped when the data is absent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evaluation.dense.ovseg.data import (
    _CocoDerived,
    load_semseg,
)

DATA_ROOT = Path(os.environ.get("SEAR_DATA_ROOT", "data"))


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, "PNG")


def _save_jpg(path: Path, h: int, w: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(path, "JPEG")


# --------------------------------------------------------------------------- #
# COCO-Stuff-171 / COCO-Object-81 derivation
# --------------------------------------------------------------------------- #

@pytest.fixture()
def coco_tree(tmp_path):
    coco = tmp_path / "COCO"
    stuff = np.zeros((8, 8), dtype=np.uint8)   # 0 = unlabeled
    stuff[:, :4] = 105                         # stuff id 105 ("gravel") -> trID 93
    stuff[:, 4:6] = 183                        # 'other' (= thing pixels)
    _save_png(coco / "stuff_val2017_pixelmaps" / "000000000001.png", stuff)
    _save_jpg(coco / "val2017" / "000000000001.jpg", 8, 8)
    inst = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 8, "height": 8}],
        # 80 thing categories: reuse the real id layout for ids 1 and 3.
        "categories": [{"id": i, "name": f"c{i}"} for i in
                       [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19,
                        20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38,
                        39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
                        56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75,
                        76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]],
        "annotations": [{
            "id": 10, "image_id": 1, "category_id": 3, "iscrowd": 0, "area": 16.0,
            # polygon over the x in [4,6) column band, full height
            "segmentation": [[4, 0, 6, 0, 6, 8, 4, 8]],
            "bbox": [4, 0, 2, 8],
        }],
    }
    (coco / "annotations").mkdir(parents=True)
    (coco / "annotations" / "instances_val2017.json").write_text(json.dumps(inst))
    return tmp_path


def test_cocostuff_derivation(coco_tree):
    samples, names = load_semseg(coco_tree, "cocostuff", "val", limit=-1, seed=0)
    assert len(names) == 171
    lbl = samples[0].label_map()
    assert (lbl[:, :4] == 105 - 12).all()      # stuff id -> trID 93
    assert (lbl[:, 4:6] == 2).all()            # thing id 3 -> sorted rank 2 (0-based)
    assert (lbl[:, 6:] == 255).all()           # unlabeled -> ignore
    # cache round-trip: second decode reads the derived PNG
    cached = coco_tree / "COCO" / "cocostuff_derived" / "val2017" / "000000000001.png"
    assert cached.is_file()
    assert (samples[0].label_map() == lbl).all()


def test_coco_object_derivation(coco_tree):
    samples, names = load_semseg(coco_tree, "coco_object", "val", limit=-1, seed=0)
    assert len(names) == 81 and names[0] == "sky"
    lbl = samples[0].label_map()
    assert (lbl[:, :4] == 0).all()             # stuff -> background
    assert (lbl[:, 4:6] == 3).all()            # thing rank 2 -> class 3 (1-based)
    assert (lbl[:, 6:] == 255).all()           # unlabeled/'other' -> ignore



def test_unknown_benchmark_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown semseg benchmark"):
        load_semseg(tmp_path, "voc7", "val", limit=1, seed=0)


# --------------------------------------------------------------------------- #
# Read-only cache mount fallback (shared COCO tree is owned by another user)
# --------------------------------------------------------------------------- #

def test_decode_falls_back_when_cache_write_fails(coco_tree, monkeypatch):
    """Cache dir exists but the mount is read-only for us (mode 755, owned by
    another user) — decode() must still return the freshly-built map instead
    of crashing, and must not leave any file behind."""
    derived = _CocoDerived(coco_tree / "COCO", "val2017")
    sentinel = np.full((3, 3), 7, dtype=np.int32)
    monkeypatch.setattr(derived, "_build", lambda stem, flavour: sentinel)

    def raising_save(self, fp, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(fp))

    monkeypatch.setattr(Image.Image, "save", raising_save)

    out = derived.decode("000000000001", "cocostuff")

    assert np.array_equal(out, sentinel)
    cache_dir = coco_tree / "COCO" / "cocostuff_derived" / "val2017"
    assert not (cache_dir / "000000000001.png").is_file()
    assert not (cache_dir / ".000000000001.tmp.png").is_file()


def test_decode_cleans_up_tmp_when_replace_fails(coco_tree, monkeypatch):
    """If the tmp write succeeds but the final atomic replace fails (e.g. an
    EROFS mount), the half-written tmp file must not linger, and the freshly
    built map must still be returned."""
    derived = _CocoDerived(coco_tree / "COCO", "val2017")
    sentinel = np.full((3, 3), 9, dtype=np.int32)
    monkeypatch.setattr(derived, "_build", lambda stem, flavour: sentinel)

    def raising_replace(self, target):
        raise OSError(30, "Read-only file system", str(self))

    monkeypatch.setattr(Path, "replace", raising_replace)

    out = derived.decode("000000000001", "cocostuff")

    assert np.array_equal(out, sentinel)
    cache_dir = coco_tree / "COCO" / "cocostuff_derived" / "val2017"
    assert not (cache_dir / "000000000001.png").is_file()
    assert not (cache_dir / ".000000000001.tmp.png").is_file()


# --------------------------------------------------------------------------- #
# Integration smoke on the real datasets (skipped when data is absent)
# --------------------------------------------------------------------------- #

@pytest.mark.integration
@pytest.mark.parametrize("name,n_full", [
    ("cocostuff", 5000), ("coco_object", 5000),
])
def test_real_data_smoke(name, n_full):
    if not DATA_ROOT.is_dir():
        pytest.skip("dataset root not mounted")
    try:
        samples, names = load_semseg(DATA_ROOT, name, "val", limit=2, seed=0)
        full, _ = load_semseg(DATA_ROOT, name, "val", limit=-1, seed=0)
    except FileNotFoundError as exc:
        pytest.skip(f"{name} not downloaded: {exc}")
    assert len(full) == n_full
    assert len(samples) == 2
    lbl = samples[0].label_map()
    img = samples[0].load_image()
    assert img.size == (lbl.shape[1], lbl.shape[0])
    valid = lbl[lbl != 255]
    if valid.size:
        assert 0 <= valid.min() and valid.max() < len(names)
