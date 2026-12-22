"""Registry + config validation for the semseg (ovseg) benchmark entries."""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from evaluation.dense.config import (
    DATASETS,
    SUPPORTED_TASKS,
    TASKS,
    validate_eval_config,
)

_SEMSEG_TASKS = {"seg_gtmask_retrieval", "patchtext_seg", "ovseg_regions"}


def _cfg(benchmarks):
    return OmegaConf.create({
        "benchmarks": benchmarks,
        "limit": -1,
        "seed": 0,
        "viz_examples": 0,
        "unsupported_readouts": "error",
        "encoders": {"base": [{"backbone": "siglip2_base_384", "label": "b"}],
                     "finetuned": []},
    })


def _bench(name="cocostuff", tasks=None):
    return {
        "dataset": "semseg", "name": name, "split": "val",
        "tasks": tasks or {"seg_gtmask_retrieval": {"mask_threshold": 0.25}},
    }


def test_semseg_registered():
    assert _SEMSEG_TASKS <= set(TASKS)
    assert SUPPORTED_TASKS["semseg"] == frozenset(_SEMSEG_TASKS)
    # semseg-only: the classic datasets must NOT have inherited the new tasks.
    assert not (_SEMSEG_TASKS & SUPPORTED_TASKS["coco"])


def test_semseg_display_and_key():
    b = _bench("cocostuff")
    assert DATASETS["semseg"].display_label(b) == "COCO-Stuff-171 (val)"
    assert DATASETS["semseg"].key(b) == "semseg_cocostuff_val"


def test_valid_semseg_config_passes():
    validate_eval_config(_cfg([_bench(tasks={
        "seg_gtmask_retrieval": {"mask_threshold": 0.25},
        "patchtext_seg": {"sliding_window": False, "prob_thd": 0.0},
    })]))


def test_missing_name_key_raises():
    bad = {"dataset": "semseg", "split": "val",
           "tasks": {"seg_gtmask_retrieval": {"mask_threshold": 0.25}}}
    with pytest.raises(ValueError, match="missing dataset key"):
        validate_eval_config(_cfg([bad]))


def test_missing_task_option_raises():
    with pytest.raises(ValueError, match="missing option"):
        validate_eval_config(_cfg([_bench(tasks={"patchtext_seg": {"prob_thd": 0.0}})]))


def test_unknown_task_option_raises():
    with pytest.raises(ValueError, match="unknown option"):
        validate_eval_config(_cfg([_bench(tasks={
            "seg_gtmask_retrieval": {"mask_threshold": 0.25, "bogus": 1}})]))


def test_semseg_task_not_supported_on_coco():
    bad = {"dataset": "coco", "split": "val", "year": 2017,
           "tasks": {"patchtext_seg": {"sliding_window": False, "prob_thd": 0.0}}}
    with pytest.raises(ValueError, match="not supported"):
        validate_eval_config(_cfg([bad]))


def test_semseg_rejects_unknown_name():
    # `name` is a scalar closed value set (DatasetSpec.allowed_values) — the
    # loader only knows cocostuff/coco_object; a typo (or an unported
    # benchmark like VOC) must fail at config-validation time, not deep in
    # evaluation.dense.ovseg.data.load_semseg. Mirrors
    # test_reimagenet_rejects_any_split_but_test_reimagenet.
    with pytest.raises(ValueError, match="not valid"):
        validate_eval_config(_cfg([_bench(name="voc")]))
