"""fg_ovd_compat: both FG-OVD producer layouts read as one canonical shape.

The legacy layout is every report dir written before the FG-OVD metric rename; the new one is
what the current runner writes. See scripts/report_gen/fg_ovd_compat.py.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.report_gen.fg_ovd_compat import normalize_fg_ovd_results  # noqa: E402

LEGACY = [
    {"task": "fg_ovd_ranking", "variant": "box", "dataset": "FG-OVD", "seconds": 9.0,
     "note": "protocol", "metrics": {
         "enc · Hard": {"map": 0.5, "rank@1": 0.4},
         "enc · Color": {"map": 0.3, "rank@1": 0.2},
         "enc · macro (2 tracks)": {"map": 0.4, "rank@1": 0.3}}},
]
NEW = [
    {"task": "fg_ovd_ranking", "variant": "box-hard", "dataset": "FG-OVD", "seconds": 9.0,
     "note": "hard track", "metrics": {"enc": {"mrr": 0.5, "rank@1": 0.4}}},
    {"task": "fg_ovd_ranking", "variant": "box-color", "dataset": "FG-OVD", "seconds": 9.0,
     "note": "color track", "metrics": {"enc": {"mrr": 0.3, "rank@1": 0.2}}},
    {"task": "fg_ovd_ranking", "variant": "box-macro", "dataset": "FG-OVD", "seconds": 9.0,
     "note": "protocol", "metrics": {"enc": {"mrr": 0.4, "rank@1": 0.3}}},
]


def test_both_layouts_normalize_to_the_same_entry():
    old, new = normalize_fg_ovd_results(LEGACY), normalize_fg_ovd_results(NEW)
    assert old == new
    (entry,) = new
    assert entry["variant"] == "box"
    assert list(entry["metrics"]) == ["enc · Hard", "enc · Color", "enc · macro (2 tracks)"]
    assert entry["metrics"]["enc · Hard"] == {"mrr": 0.5, "rank@1": 0.4}
    assert entry["note"] == "protocol"          # the macro entry's full note


def test_readout_suffix_survives_on_the_base_variant():
    entry = dict(NEW[0], variant="box_mask_inversion-hard")
    (out,) = normalize_fg_ovd_results([entry])
    assert out["variant"] == "box_mask_inversion"


def test_other_tasks_pass_through_untouched_and_in_order():
    lvis = {"task": "lvis_region_recognition", "variant": "box",
            "metrics": {"enc · region MAP (conditioned)": {"map": 1.0}}}
    out = normalize_fg_ovd_results([lvis, *NEW])
    assert out[0] is lvis                         # `map` NOT renamed outside FG-OVD


def test_new_layout_with_unknown_suffix_fails_fast():
    with pytest.raises(ValueError, match="no '-<track>'"):
        normalize_fg_ovd_results([dict(NEW[0], variant="box-sideways")])


def test_input_is_not_mutated():
    before = repr(LEGACY)
    normalize_fg_ovd_results(LEGACY)
    assert repr(LEGACY) == before
