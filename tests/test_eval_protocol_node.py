"""The top-level ``protocol`` node of the evaluation configs.

Protocol constants that several benchmark entries share (the MaskInversion
hyperparameters, prompt templates, negative caps) sit once on ``protocol`` and
the entries reference them, so a command-line override reaches every entry of a
list. MaskInversion's anchor weight also names the outputs: the unified report
and the merge script read the weight back from those names, so their spelling is
pinned here. Composition only — no model, no data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationToMissingValueError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_gen.paper_eval_unified_report import _MASKINV_ANCHOR_RE  # noqa: E402
from util.path_config import anchor_tag  # noqa: E402  (also registers the resolvers)

CONF = ROOT / "conf"
_PATH = ["+path.data=/data", "+path.out=/out", "+path.ckpt=/ckpt",
         "+path.report=/report", "+path.predictions=/pred"]
SWEEP = ["1.0", "2.5", "5", "10"]
DENSE_FAMILIES = ["lvis_maskinv", "fg_ovd_maskinv", "ovseg_gt_maskinv", "refexp_maskinv"]


def _compose(name: str, overrides=()):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name=name, overrides=_PATH + list(overrides))


def _suffix(value: str) -> str:
    return value.removesuffix(".0")


# --------------------------------------------------------------------------- #
# The resolver
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(("alpha", "paper", "tag"), [
    (0.0, 0.0, ""), (0, 0.0, ""), (1.0, 0.0, "_a1"), (2.5, 0.0, "_a2.5"),
    (5, 0.0, "_a5"), (10.0, 0.0, "_a10"), (0.0, None, "_a0"), (0.25, None, "_a0.25"),
])
def test_anchor_tag(alpha, paper, tag):
    assert anchor_tag(alpha, paper) == tag


@pytest.mark.parametrize("bad", ["1", True, None])
def test_anchor_tag_rejects_non_numbers(bad):
    with pytest.raises(ValueError, match="must be a number"):
        anchor_tag(bad, 0.0)


# --------------------------------------------------------------------------- #
# Dense MaskInversion families
# --------------------------------------------------------------------------- #

def _mi_blocks(cfg):
    blocks = []
    for bench in cfg.benchmarks:
        for opts in bench.tasks.values():
            ro = opts.get("readout_options")
            if ro is not None and "mask_inversion" in ro:
                blocks.append(OmegaConf.to_container(ro.mask_inversion, resolve=True))
    return blocks


@pytest.mark.parametrize("family", DENSE_FAMILIES)
def test_paper_run_keeps_the_plain_name(family):
    cfg = _compose(f"eval/{family}")
    assert cfg.out_subdir == family
    assert all(b["alpha"] == 0.0 for b in _mi_blocks(cfg))


@pytest.mark.parametrize("family", DENSE_FAMILIES)
@pytest.mark.parametrize("alpha", SWEEP)
def test_alpha_override_reaches_every_entry_and_names_the_run(family, alpha):
    cfg = _compose(f"eval/{family}", [f"protocol.mask_inversion.alpha={alpha}"])
    out_subdir = cfg.out_subdir
    assert out_subdir == f"{family}_a{_suffix(alpha)}"
    blocks = _mi_blocks(cfg)
    assert blocks and all(b["alpha"] == float(alpha) for b in blocks)
    # The unified report recovers the weight from the directory name.
    assert float(_MASKINV_ANCHOR_RE.search(out_subdir).group(1)) == float(alpha)


def test_other_protocol_knobs_reach_every_entry():
    cfg = _compose("eval/refexp_maskinv", ["protocol.mask_inversion.iterations=20"])
    blocks = _mi_blocks(cfg)
    assert len(blocks) == 11 and all(b["iterations"] == 20 for b in blocks)
    assert cfg.out_subdir == "refexp_maskinv"


@pytest.mark.parametrize(("name", "key", "override", "expected"), [
    ("eval/lvis_regioncls", "template", 'protocol.template="a photo of a {}."', "a photo of a {}."),
    ("eval/lvis_maskinv_s2l", "template", 'protocol.template="a photo of a {}."', "a photo of a {}."),
    ("eval/fg_ovd_crop", "template", 'protocol.template="the {}"', "the {}"),
])
def test_template_override_reaches_the_entries(name, key, override, expected):
    cfg = _compose(name, [override])
    values = [str(opts[key]) for bench in cfg.benchmarks for opts in bench.tasks.values()
              if key in opts]
    assert values and all(v == expected for v in values)


def test_fg_ovd_tracks_and_negatives_come_from_protocol():
    cfg = _compose("eval/fg_ovd_alphaclip", ["protocol.tracks=[hard,color]",
                                             "protocol.min_negatives=2"])
    (bench,) = cfg.benchmarks
    assert list(bench.tracks) == ["hard", "color"] and bench.min_negatives == 2


def test_s2l_configs_share_one_protocol_node():
    names = ["fg_ovd_maskinv_s2l", "lvis_maskinv_s2l", "ovseg_gt_maskinv_s2l",
             "refexp_maskinv_s2l", "refexp_maskinv_s2l_rest"]
    reference = None
    for name in names:
        cfg = _compose(f"eval/{name}")
        assert cfg.out_subdir == name
        blocks = _mi_blocks(cfg)
        assert blocks
        for b in blocks:
            reference = reference or b
            assert b == reference
    region = _compose("eval/maskinversion_region_s2l")
    assert OmegaConf.to_container(region.mask_inversion, resolve=True).keys() == reference.keys()
    assert region.key_bias == _compose("eval/lvis_maskinv_s2l").protocol.key_bias_pool


# --------------------------------------------------------------------------- #
# Region grid
# --------------------------------------------------------------------------- #

_REGION_NAMES = ("run_tag", "out_subdir", "out_name", "predictions_kind")


def _names(cfg):
    return {k: str(cfg[k]) for k in _REGION_NAMES}


def test_region_paper_run_keeps_the_plain_names():
    assert _names(_compose("eval/maskinversion_region")) == {
        "run_tag": "maskinversion_region", "out_subdir": "maskinversion_region",
        "out_name": "maskinversion_region.json", "predictions_kind": "maskinversion_region"}
    assert _names(_compose("eval/maskinversion_region_gaps")) == {
        "run_tag": "maskinversion_region_gaps", "out_subdir": "maskinversion_region",
        "out_name": "maskinversion_region_gaps.json",
        "predictions_kind": "maskinversion_region_gaps"}


@pytest.mark.parametrize("alpha", ["1.0", "2.5", "5.0", "10.0"])
def test_region_anchor_names(alpha):
    a = _suffix(alpha)
    cfg = _compose("eval/maskinversion_region_anchor", [f"protocol.mask_inversion.alpha={alpha}"])
    assert _names(cfg) == {
        "run_tag": f"maskinversion_region_a{a}", "out_subdir": f"maskinversion_region_a{a}",
        "out_name": f"maskinversion_region_a{a}.json",
        "predictions_kind": f"maskinversion_region_a{a}"}
    assert cfg.mask_inversion.alpha == float(alpha)
    # Only the MaskInversion row: the controls do not read the anchor.
    assert [m.name for m in cfg.methods] == ["mask_inversion"]
    gaps = _compose("eval/maskinversion_region_anchor_gaps",
                    [f"protocol.mask_inversion.alpha={alpha}"])
    assert _names(gaps) == {
        "run_tag": f"maskinversion_region_a{a}_gaps", "out_subdir": f"maskinversion_region_a{a}",
        "out_name": f"maskinversion_region_a{a}_gaps.json",
        "predictions_kind": f"maskinversion_region_a{a}_gaps"}
    assert [m.name for m in gaps.methods] == ["mask_inversion"]
    # The merge collects `maskinversion_region_*.json` from the shared directory.
    assert Path(str(cfg.out_name)).match("maskinversion_region_*.json")
    assert Path(str(gaps.out_name)).match("maskinversion_region_*.json")


@pytest.mark.parametrize("name", ["eval/maskinversion_region_anchor",
                                  "eval/maskinversion_region_anchor_gaps"])
def test_region_anchor_requires_alpha(name):
    cfg = _compose(name)
    for key in _REGION_NAMES:
        with pytest.raises(InterpolationToMissingValueError, match="required_alpha"):
            str(cfg[key])
    with pytest.raises(InterpolationToMissingValueError, match="required_alpha"):
        float(cfg.mask_inversion.alpha)


def test_region_anchor_at_zero_does_not_overwrite_the_paper_run():
    cfg = _compose("eval/maskinversion_region_anchor", ["protocol.mask_inversion.alpha=0.0"])
    assert cfg.out_name == "maskinversion_region_a0.json"


def test_region_saco_negative_cap_comes_from_protocol():
    cfg = _compose("eval/maskinversion_region_gaps", ["protocol.max_negatives=5"])
    caps = [e.bench.max_negatives for e in cfg.datasets if e.bench.dataset == "saco_gold"]
    assert caps and all(c == 5 for c in caps)
