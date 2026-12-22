"""RecapDataComp aliases the CC3M loader onto the extracted recap tree.

The DataComp class reads an img2dataset DataComp subset indexed by absolute
tar paths; pointing it at recap-keyed data would silently pair
annotations with the wrong images.
"""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from datasets.cc3m.cc3m import CC3M
from datasets.factory import _REGISTRY, get_dataset


def test_alias_maps_to_cc3m_class():
    assert _REGISTRY["RecapDataComp"] is CC3M


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "recap-datacomp-1b-wds-extracted" / "train" / "00037"
    root.mkdir(parents=True)
    # A 1x1 JPEG is not needed: _gather_samples only globs paths.
    (root / "000372350.jpg").write_bytes(b"x")
    return tmp_path


def test_alias_builds_dataset_and_keys_annotations(tmp_path):
    data_root = _tree(tmp_path)
    # Deliberately NOT "object_parts" (CC3M's own __init__ default). If the
    # "RecapDataComp" gate in _build_image_dataset were dropped, kwargs would
    # never carry prompt_name and CC3M would silently fall back to its
    # default — with the default value here, the assertion below would still
    # pass by coincidence and the gate would go unpinned.
    cfg = OmegaConf.create({
        "path": {"data": str(data_root)},
        "data": {
            "dataset": "RecapDataComp",
            "dataset_folder": "recap-datacomp-1b-wds-extracted",
            "split": "train",
            "prompt_name": "gate_probe",
            "api_annotations_root": None,
            "api_annotations_required": False,
            "api_annotations_only_annotated": False,
            "api_annotations_schema": "objects_parts_structured",
            "api_annotations_key_index": None,
            "refinement_root": None,
            "refinement_required": False,
        },
    })
    ds = get_dataset(cfg)
    assert isinstance(ds, CC3M)
    assert len(ds) == 1
    # Annotation key must be <prompt_name>/<shard>/<stem> — what the frozen
    # index and the converted store both use.
    assert ds._annotation_key(str(data_root / "recap-datacomp-1b-wds-extracted"
                                  / "train" / "00037" / "000372350.jpg")) == \
        "gate_probe/00037/000372350"
