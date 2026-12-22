"""The readout-axis run controls: ``unsupported_readouts`` and ``readouts_filter``.

``eval/aaai_lvis`` and ``eval/aaai_refexp`` serve every checkpoint family: a
readout the loaded column cannot serve is dropped for the run
(``unsupported_readouts: skip``), and ``readouts_filter`` narrows the readouts
from the command line. These tests use fake columns that declare their readouts
(the ``region_readouts`` escape hatch of
:func:`evaluation.dense.region_embedders.supports`); no model is loaded.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import util.path_config  # noqa: F401  (registers the config resolvers)
from evaluation.dense import runner as runner_mod
from evaluation.dense.config import (
    check_encoder_readout_support,
    effective_task_options,
    readouts_of,
    validate_eval_config,
)

CONF = Path(__file__).resolve().parents[1] / "conf"
_PATH = ["+path.data=/data", "+path.out=/out", "+path.ckpt=/ckpt",
         "+path.report=/report", "+path.predictions=/pred"]

_PATCH_BAG = ("region_pool", "gap", "crop", "map_global", "value_pool")


class _Column:
    """A scored region column that declares which readouts it serves."""

    def __init__(self, name: str, readouts):
        self.name = name
        self.region_readouts = tuple(readouts)

    def score(self, *a, **k):
        raise AssertionError("no forward in these tests")

    def text_features(self, *a, **k):
        raise AssertionError("no forward in these tests")


def _siglip2_like():
    return _Column("siglip2-like", _PATCH_BAG)


def _clip_like():
    # The narrowest checkpoint family of the paper table: the region path and
    # the global image path only (no attention pool head, no per-patch
    # projection into the text space).
    return _Column("clip-like", ("region_pool", "crop"))


def _compose(name: str, overrides=()):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name=name, overrides=_PATH + list(overrides))


def _readout_sets(cfg, plan) -> dict[tuple[str, str, str], tuple[list[str], list[str]]]:
    """``(dataset, split, task) -> (readouts run, implicit readouts)``."""
    out = {}
    for (i, task), readouts in plan.items():
        bench = cfg.benchmarks[i]
        _, implicit = readouts_of(task, bench.tasks[task])
        out[(str(bench.dataset), str(bench.split), task)] = (list(readouts), implicit)
    return out


# The effective readout sets of the two retired CLIP-family configs at the
# commit that removed them: the LVIS one ran no baseline (only LVIS's built-in
# region_pool row), the refexp one ran region_pool on all nine entries.
_REFEXP_ENTRIES = [
    ("refcoco", "val", "refexp_rec"), ("refcoco", "val", "refexp_mask_cls"),
    ("refcoco", "testA", "refexp_rec"), ("refcoco", "testB", "refexp_rec"),
    ("refcoco+", "val", "refexp_rec"), ("refcoco+", "val", "refexp_mask_cls"),
    ("refcoco+", "testA", "refexp_rec"), ("refcoco+", "testB", "refexp_rec"),
    ("refcocog", "val", "refexp_rec"), ("refcocog", "test", "refexp_rec"),
    ("phrasecut", "test", "refexp_mask_cls"),
]
OLD_CLIP_VARIANT_SETS = {
    "eval/aaai_lvis": {("lvis", "val", "lvis_region_recognition"): ([], ["region_pool"])},
    "eval/aaai_refexp": {key: (["region_pool"], []) for key in _REFEXP_ENTRIES},
}
# The SigLIP2 readout sets of the two configs (unchanged by the policy).
SIGLIP2_SETS = {
    "eval/aaai_lvis": {("lvis", "val", "lvis_region_recognition"):
                       (["crop", "map_global", "gap", "value_pool"], ["region_pool"])},
    "eval/aaai_refexp": {key: (["region_pool", "gap", "crop"], []) for key in _REFEXP_ENTRIES},
}
CLIP_CKPT = "eval/aaai_ckpt@aaai_ckpt=aaai_s1_qwen_clip_hn"


# --------------------------------------------------------------------------- #
# Equivalence with the retired configs
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(OLD_CLIP_VARIANT_SETS))
@pytest.mark.parametrize("column", [
    _clip_like,
    # CLIP-L as the surface probes classify it today (it also has the value
    # pathway, so gap/value_pool are served); the filter still narrows it.
    lambda: _Column("clip-l", ("region_pool", "crop", "gap", "value_pool")),
])
def test_filter_reproduces_the_retired_clip_variant(name, column):
    cfg = _compose(name, [CLIP_CKPT, "readouts_filter=[region_pool]"])
    validate_eval_config(cfg)
    assert cfg.unsupported_readouts == "skip"
    plan = check_encoder_readout_support(cfg, [column()])
    assert _readout_sets(cfg, plan) == OLD_CLIP_VARIANT_SETS[name]


@pytest.mark.parametrize("name", sorted(SIGLIP2_SETS))
@pytest.mark.parametrize("group", ["aaai_s1_qwen_large_hn", "aaai_s1_qwen_base_hn",
                                   "base_siglip2_l"])
def test_siglip2_checkpoints_run_every_declared_readout(name, group):
    cfg = _compose(name, [f"eval/aaai_ckpt@aaai_ckpt={group}"])
    validate_eval_config(cfg)
    plan = check_encoder_readout_support(cfg, [_siglip2_like()])
    assert _readout_sets(cfg, plan) == SIGLIP2_SETS[name]
    # ...and every task runner receives its configured options untouched.
    for (i, task), readouts in plan.items():
        opts = cfg.benchmarks[i].tasks[task]
        assert effective_task_options(task, opts, readouts) is opts


@pytest.mark.parametrize("name", sorted(SIGLIP2_SETS))
def test_without_filter_a_clip_like_column_keeps_what_it_can_serve(name, caplog):
    cfg = _compose(name, [CLIP_CKPT])
    with caplog.at_level(logging.WARNING, logger="evaluation.dense.config"):
        plan = check_encoder_readout_support(cfg, [_clip_like()])
    for (dataset, split, task), (readouts, implicit) in _readout_sets(cfg, plan).items():
        declared, _ = SIGLIP2_SETS[name][(dataset, split, task)]
        assert readouts == [r for r in declared if r in ("region_pool", "crop")]
    # One line per (task entry, skipped readout), naming the readout and the lack.
    skipped = [r for r in caplog.records if "skipped for this run" in r.getMessage()]
    assert skipped
    assert all("needs" in r.getMessage() for r in skipped)


# --------------------------------------------------------------------------- #
# Policy semantics
# --------------------------------------------------------------------------- #

def _refexp_cfg(readouts, **top):
    return OmegaConf.create({
        "benchmarks": [{"dataset": "refcoco", "split": "val", "tasks": {
            "refexp_rec": {"candidate_sources": ["gt"], "readouts": list(readouts),
                           "iou_thr": 0.5, "min_overlap": 0.0}}}],
        "encoders": {"base": [{"backbone": "b", "label": "l"}], "finetuned": []},
        **top,
    })


def _lvis_cfg(baselines, **top):
    return OmegaConf.create({
        "benchmarks": [{"dataset": "lvis", "split": "val", "tasks": {
            "lvis_region_recognition": {
                "sources": ["box"], "mask_threshold": 0.25, "keep_parenthetical": False,
                "template": "{}", "baselines": list(baselines)}}}],
        "encoders": {"base": [{"backbone": "b", "label": "l"}], "finetuned": []},
        **top,
    })


def test_policy_is_required_with_a_readout_axis_task():
    with pytest.raises(ValueError, match="missing `unsupported_readouts`"):
        validate_eval_config(_refexp_cfg(["region_pool"]))
    with pytest.raises(ValueError, match="missing `unsupported_readouts`"):
        check_encoder_readout_support(_refexp_cfg(["region_pool"]), [_siglip2_like()])


def test_policy_value_is_validated():
    with pytest.raises(ValueError, match="not valid"):
        validate_eval_config(_refexp_cfg(["region_pool"], unsupported_readouts="ignore"))


def test_a_config_without_a_readout_axis_needs_no_policy():
    cfg = OmegaConf.create({
        "benchmarks": [{"dataset": "coco", "split": "val", "year": 2017, "tasks": {
            "multilabel": {}}}],
        "encoders": {"base": [{"backbone": "b", "label": "l"}], "finetuned": []},
    })
    validate_eval_config(cfg)
    assert check_encoder_readout_support(cfg, [_siglip2_like()]) == {}


def test_error_policy_refuses_an_unservable_readout():
    cfg = _refexp_cfg(["region_pool", "gap"], unsupported_readouts="error")
    with pytest.raises(ValueError, match="'gap' was requested but none"):
        check_encoder_readout_support(cfg, [_clip_like()])


def test_skip_policy_drops_only_what_no_column_serves(caplog):
    cfg = _refexp_cfg(["region_pool", "gap", "map_global"], unsupported_readouts="skip")
    with caplog.at_level(logging.INFO, logger="evaluation.dense.config"):
        plan = check_encoder_readout_support(
            cfg, [_clip_like(), _Column("gap-only-extra", ("region_pool", "gap"))])
    # gap is served by one column (kept, per-column skip), map_global by none.
    assert plan == {(0, "refexp_rec"): ["region_pool", "gap"]}
    lines = [r.getMessage() for r in caplog.records]
    assert sum("'map_global' skipped for this run" in m for m in lines) == 1


def test_unknown_readout_names_still_fail_under_skip():
    with pytest.raises(ValueError, match="unknown readout"):
        validate_eval_config(_refexp_cfg(["region_pool", "blur"], unsupported_readouts="skip"))


def test_a_column_with_no_row_still_raises_under_skip():
    # The alpha-only column can serve neither declared readout; dropping the
    # readout nobody serves leaves it with no row.
    cfg = _refexp_cfg(["map_global"], unsupported_readouts="skip")
    with pytest.raises(ValueError, match="column with no rows"):
        check_encoder_readout_support(cfg, [_clip_like()])
    cfg = _refexp_cfg(["region_pool"], unsupported_readouts="skip")
    with pytest.raises(ValueError, match="column with no rows"):
        check_encoder_readout_support(cfg, [_siglip2_like(), _Column("alpha", ("alpha",))])


def test_lvis_implicit_row_survives_a_full_skip():
    cfg = _lvis_cfg(["map_global", "gap"], unsupported_readouts="skip")
    plan = check_encoder_readout_support(cfg, [_clip_like()])
    assert plan == {(0, "lvis_region_recognition"): []}


# --------------------------------------------------------------------------- #
# readouts_filter
# --------------------------------------------------------------------------- #

def test_filter_null_means_no_restriction():
    cfg = _refexp_cfg(["region_pool", "crop"], unsupported_readouts="error",
                      readouts_filter=None)
    validate_eval_config(cfg)
    assert check_encoder_readout_support(cfg, [_siglip2_like()]) == {
        (0, "refexp_rec"): ["region_pool", "crop"]}


def test_filter_names_are_validated():
    cfg = _refexp_cfg(["region_pool"], unsupported_readouts="error",
                      readouts_filter=["region_pol"])
    with pytest.raises(ValueError, match="unknown readout"):
        validate_eval_config(cfg)


def test_filter_matching_nothing_is_an_error():
    cfg = _refexp_cfg(["region_pool", "crop"], unsupported_readouts="error",
                      readouts_filter=["region_pool", "map_global"])
    with pytest.raises(ValueError, match="matched no readout"):
        validate_eval_config(cfg)


def test_filter_that_empties_a_task_is_an_error():
    cfg = _refexp_cfg(["region_pool", "crop"], unsupported_readouts="error",
                      readouts_filter=["gap"])
    with pytest.raises(ValueError, match="leaves this task no readout"):
        validate_eval_config(cfg)


def test_lvis_filter_must_name_the_implicit_row():
    cfg = _lvis_cfg(["crop", "gap"], unsupported_readouts="error", readouts_filter=["crop"])
    with pytest.raises(ValueError, match="always reports"):
        validate_eval_config(cfg)
    cfg = _lvis_cfg(["crop", "gap"], unsupported_readouts="error",
                    readouts_filter=["crop", "region_pool"])
    validate_eval_config(cfg)
    assert check_encoder_readout_support(cfg, [_siglip2_like()]) == {
        (0, "lvis_region_recognition"): ["crop"]}


def test_filter_on_a_default_readout_task():
    # fg_ovd_ranking without `readouts` runs its default (region_pool); a filter
    # that keeps it leaves the option absent, so its metric keys do not change.
    opts = {"sources": ["box"], "mask_threshold": 0.25, "template": "{}"}
    cfg = OmegaConf.create({
        "benchmarks": [{"dataset": "fg_ovd", "tracks": ["color"], "min_negatives": 1,
                        "tasks": {"fg_ovd_ranking": opts}}],
        "encoders": {"base": [{"backbone": "b", "label": "l"}], "finetuned": []},
        "unsupported_readouts": "error", "readouts_filter": ["region_pool"],
    })
    validate_eval_config(cfg)
    plan = check_encoder_readout_support(cfg, [_siglip2_like()])
    task_opts = cfg.benchmarks[0].tasks.fg_ovd_ranking
    assert effective_task_options("fg_ovd_ranking", task_opts, plan[(0, "fg_ovd_ranking")]) is task_opts


# --------------------------------------------------------------------------- #
# The runner hands each task runner the narrowed list
# --------------------------------------------------------------------------- #

def test_runner_never_computes_a_skipped_readout(monkeypatch):
    seen = []

    def _spy(opts, ctx):
        seen.append(list(opts["readouts"]))
        return []

    monkeypatch.setitem(runner_mod._TASK_RUNNERS, "refexp_rec", _spy)
    cfg = _refexp_cfg(["region_pool", "gap", "crop"], unsupported_readouts="skip")
    cfg.path = {"data": "/data"}
    cfg.limit = -1
    cfg.seed = 0
    cfg.viz_examples = 0

    def _load(bench, data_root, *, default_limit, seed):
        return "RefCOCO (val)", [], []

    runner_mod.run_benchmarks(cfg, [_clip_like()], load=_load)
    assert seen == [["region_pool", "crop"]]
    # The config itself is left as declared.
    assert list(cfg.benchmarks[0].tasks.refexp_rec.readouts) == ["region_pool", "gap", "crop"]

    seen.clear()
    cfg.readouts_filter = ["region_pool"]
    runner_mod.run_benchmarks(cfg, [_siglip2_like()], load=_load)
    assert seen == [["region_pool"]]


def test_config_fingerprint_separates_a_filtered_run_from_the_full_one():
    """A run narrowed by ``readouts_filter`` scores less, so it must not fingerprint
    like the full run; an unset filter leaves the fingerprint as it was."""
    from omegaconf import OmegaConf

    from evaluation.dense.predictions_sink import config_fingerprint

    base = {"limit": 10, "seed": 0, "benchmarks": [{"dataset": "lvis", "split": "val"}]}
    plain = config_fingerprint(OmegaConf.create(base))
    unset = config_fingerprint(OmegaConf.create({**base, "readouts_filter": None}))
    narrowed = config_fingerprint(OmegaConf.create({**base, "readouts_filter": ["region_pool"]}))
    assert unset == plain
    assert narrowed != plain
