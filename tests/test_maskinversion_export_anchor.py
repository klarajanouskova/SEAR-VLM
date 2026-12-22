"""The anchor-alpha split of the MaskInversion region export.

Two alphas are two protocols: the RefCOCO sweep moves top-1 by 6.4 points and
FG-OVD macro mAP by 11, so an alpha!=0 export must land on its OWN row and its
OWN file, and must land on the SAME row as the refexp/FG-OVD shards of that
alpha (which the unified report labels from their directory name, not from a
config). These tests pin both halves of that contract — they are pure string /
path assertions, no GPU and no results tree.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from scripts.report_gen.export_maskinversion_to_paper_eval import (  # noqa: E402
    dest_slug, readout_label,
)
from scripts.report_gen.paper_eval_unified_report import (  # noqa: E402
    MASKINV_READOUT, _MASKINV_ANCHOR_RE,
)

HP = {"iterations": 10, "lr": 0.1, "alpha": 0.0, "image_size": 448}


def _hp(alpha):
    return {**HP, "alpha": alpha}


def _bench_label(dir_name):
    """The label the unified report's bench harvest builds for a sweep dir."""
    m = _MASKINV_ANCHOR_RE.search(dir_name)
    assert m, f"{dir_name!r} does not read as an anchor sweep dir"
    return f"{MASKINV_READOUT[:-1]} · anchor α={m.group(1)})"


def test_alpha_zero_label_is_the_published_one():
    # Every cell exported before the sweep is alpha=0; changing this label would
    # silently move all of them to a new row.
    assert readout_label(HP) == MASKINV_READOUT
    assert dest_slug("coco", "mask_inversion", HP) == "coco__mask_inversion"


@pytest.mark.parametrize("alpha,dir_name", [
    (1.0, "refexp_maskinv_a1_refcocog"),
    (2.5, "lvis_maskinv_a2.5"),
])
def test_region_grid_row_matches_the_bench_shards(alpha, dir_name):
    # The region-grid cells and the refexp/LVIS/FG-OVD cells of one alpha have to
    # share a row, or the table shows the same readout twice with half a row each.
    assert readout_label(_hp(alpha)) == _bench_label(dir_name)


def test_each_alpha_gets_its_own_row_and_file():
    labels = {readout_label(_hp(a)) for a in (0.0, 1.0, 2.5)}
    slugs = {dest_slug("coco", "mask_inversion", _hp(a)) for a in (0.0, 1.0, 2.5)}
    assert len(labels) == 3, labels
    assert len(slugs) == 3, slugs      # else one export overwrites another's numbers


def test_key_bias_rung_reports_no_anchor():
    # key_bias_pool optimises a per-key bias against the mask — there is no
    # anchor term in its objective whatever the MaskInversion block says.
    label = readout_label(_hp(2.5), "key_bias_pool", {"iterations": 100, "lr": 0.1})
    assert "anchor" not in label
    assert dest_slug("coco", "key_bias_pool", _hp(2.5)) == "coco__key_bias_pool"


def test_missing_alpha_refuses_to_label():
    with pytest.raises(KeyError, match="alpha"):
        readout_label({"iterations": 10, "lr": 0.1, "image_size": 448})
