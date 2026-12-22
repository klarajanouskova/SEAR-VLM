"""Hermetic tests for the consolidated region-benchmark report's pure builders.

No GPU, no real report tree: every test builds a tiny dense_bench-schema-v2
``metrics.json`` on a tmp_path and drives the harvest/aggregate/render functions
directly.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.report_gen.region_bench_report import (  # noqa: E402
    Block, Cell, block_table, below_chance, discover, load_blocks, model_label,
    overview_rows, readout_sensitivity, render, run_seconds, screen, split_column,
)

BASE = "base_SigLIP2-L"
FT = "rbb_s2_maphead_a1"


def _write(root: Path, name: str, results: list[dict], *, version: int = 2) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(
        json.dumps({"schema_version": version, "results": results}))
    return d


def _refexp_result(dataset="RefCOCO (val)", variant="gt_candidates"):
    return {
        "task": "refexp_rec", "variant": variant, "dataset": dataset,
        "seconds": 100.0, "note": "n",
        "metrics": {
            f"{BASE} · region_pool": {"acc": 0.40, "n_expressions": 10.0},
            f"{BASE} · crop": {"acc": 0.50, "n_expressions": 10.0},
            f"{FT} · region_pool": {"acc": 0.60, "n_expressions": 10.0},
            f"{FT} · crop": {"acc": 0.49, "n_expressions": 10.0},
        },
    }


def _lvis_result():
    good = {"macc_top1": 0.40, "micro_top1": 0.30, "n_classes_eval": 1000.0}
    return {
        "task": "lvis_region_recognition", "variant": "box", "dataset": "LVIS v1 (val)",
        "seconds": 3600.0, "note": "n",
        "metrics": {
            f"{BASE} · region MAP (conditioned)": dict(good),
            # bit-identical to the conditioned row -> duplicate, by construction
            f"{BASE} · MAP global head (unconditioned)": dict(good),
            # below 1/1000 chance -> invalid
            f"{BASE} · GAP over patches": {"macc_top1": 0.0006, "micro_top1": 0.0002,
                                           "n_classes_eval": 1000.0},
            f"{FT} · region MAP (conditioned)": {"macc_top1": 0.50, "micro_top1": 0.40,
                                                 "n_classes_eval": 1000.0},
            f"{FT} · GAP over patches": {"macc_top1": 0.0006, "micro_top1": 0.0002,
                                         "n_classes_eval": 1000.0},
        },
    }


# --------------------------------------------------------------------------- #
# Column parsing / discovery
# --------------------------------------------------------------------------- #
def test_split_column_separates_model_from_readout():
    assert split_column(f"{BASE} · region MAP (conditioned)") == (
        BASE, "region MAP (conditioned)")
    # No separator is a meaningful "this task has one readout", not a default.
    assert split_column(BASE) == (BASE, "")


def test_model_label_uses_the_paper_table_vocabulary():
    assert model_label(BASE) == "SigLIP2-L"
    assert model_label(FT) == "SigLIP2-L · MAP head · α=1"
    # An unknown tag degrades to itself rather than crashing the page.
    assert model_label("brand_new_ckpt") == "brand_new_ckpt"


def test_discover_globs_and_skips_runs_in_flight(tmp_path):
    _write(tmp_path, "lvis_real", [_lvis_result()])
    _write(tmp_path, "lvis_smoke_run", [_lvis_result()])
    (tmp_path / "lvis_in_flight").mkdir()          # matches, no metrics.json yet
    (tmp_path / "unrelated_dir").mkdir()
    found = discover(tmp_path, ["lvis_*"], ["*smoke*"])
    assert [p.parent.name for p in found] == ["lvis_real"]


def test_load_blocks_rejects_an_unknown_schema(tmp_path):
    _write(tmp_path, "lvis_old", [_lvis_result()], version=1)
    with pytest.raises(ValueError, match="schema_version"):
        load_blocks([tmp_path / "lvis_old" / "metrics.json"])


# --------------------------------------------------------------------------- #
# Screening: the two findings the report must not present as plain results
# --------------------------------------------------------------------------- #
def test_below_chance_readout_is_flagged_invalid_and_left_out_of_aggregates(tmp_path):
    _write(tmp_path, "lvis_x", [_lvis_result()])
    block, = load_blocks([tmp_path / "lvis_x" / "metrics.json"])

    assert (BASE, "GAP over patches") in block.invalid
    assert "chance" in block.invalid[(BASE, "GAP over patches")]
    assert not block.is_usable(FT, "GAP over patches")
    assert block.is_usable(BASE, "region MAP (conditioned)")

    # excluded from the overview and from the readout means
    assert "GAP over patches" not in readout_sensitivity([block])
    assert overview_rows([block])[0]["values"] == {BASE: 0.40, FT: 0.50}


def test_identical_readouts_are_marked_as_duplicates_not_shown_as_two_results(tmp_path):
    _write(tmp_path, "lvis_x", [_lvis_result()])
    block, = load_blocks([tmp_path / "lvis_x" / "metrics.json"])
    assert block.duplicate[(BASE, "MAP global head (unconditioned)")] == \
        "region MAP (conditioned)"
    # the first spelling is the original, not a duplicate of anything
    assert (BASE, "region MAP (conditioned)") not in block.duplicate


def test_duplicate_detection_never_crosses_models():
    """Two different models agreeing is a coincidence, not a construction."""
    block = Block("src", "lvis_region_recognition", "box", "LVIS", 0.0, "")
    block.cells = [Cell(BASE, "a", {"macc_top1": 0.4}), Cell(FT, "b", {"macc_top1": 0.4})]
    screen(block)
    assert block.duplicate == {}


def test_below_chance_needs_a_class_count():
    # No n_classes -> no chance rate -> no verdict (rank metrics must not trip it).
    assert below_chance({"map": 0.0005}, "map") is None
    assert below_chance({"macc_top1": 0.0005, "n_classes": 1000.0}, "macc_top1")
    # Exactly at chance is not "below" it.
    assert below_chance({"macc_top1": 0.001, "n_classes": 1000.0}, "macc_top1") is None


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #
def test_readout_sensitivity_separates_the_crop_control_from_region_pooling(tmp_path):
    _write(tmp_path, "refexp_a", [_refexp_result()])
    _write(tmp_path, "refexp_b", [_refexp_result("RefCOCO (testA)")])
    blocks = load_blocks(discover(tmp_path, ["refexp_*"], []))
    sens = readout_sensitivity(blocks)
    assert sens["region_pool"][FT] == pytest.approx((20.0, 2))   # +0.20 -> +20 pp, n=2
    assert sens["crop"][FT] == pytest.approx((-1.0, 2))          # the control barely moves


def test_readout_sensitivity_skips_slice_columns(tmp_path):
    """FG-OVD's second component is a track, so it must not become a readout row."""
    _write(tmp_path, "fg_ovd_x", [{
        "task": "fg_ovd_ranking", "variant": "box", "dataset": "FG-OVD (8 tracks)",
        "seconds": 1.0, "note": "",
        "metrics": {f"{BASE} · Hard": {"map": 0.4}, f"{FT} · Hard": {"map": 0.6}},
    }])
    blocks = load_blocks(discover(tmp_path, ["fg_ovd_*"], []))
    assert readout_sensitivity(blocks) == {}
    # ...but it still reports a headline row via its macro column when present
    assert overview_rows(blocks) == []      # no "macro (8 tracks)" column here


def test_run_seconds_does_not_multiply_a_shared_stamp():
    """box/mask/histogram rows of one task all carry the SAME wall-clock."""
    blocks = [Block("s", "lvis_region_recognition", v, "LVIS v1 (val)", 3600.0, "")
              for v in ("box", "mask", "box-patchhist")]
    assert run_seconds(blocks) == 3600.0


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def test_render_is_self_contained_editable_and_flags_the_bad_row(tmp_path):
    _write(tmp_path, "refexp_a", [_refexp_result()])
    _write(tmp_path, "lvis_x", [_lvis_result()])
    blocks = load_blocks(discover(tmp_path, ["refexp_*", "lvis_*"], []))
    html = render(blocks, source_root=tmp_path, generated="now")

    assert "<!DOCTYPE html>" in html and "</html>" in html
    assert "http://" not in html and "https://" not in html   # no external assets
    assert "contenteditable" in html and "localStorage" in html
    assert "custom-overview" in html and "custom-lvis" in html  # per-section note
    assert "INVALID" in html                                    # the GAP row
    assert "60.0%" in html and "+20.0 pp" in html               # value + delta
    # both families got their own section, in FAMILY_ORDER
    assert html.index("<section id='refexp'") < html.index("<section id='lvis'")


def test_block_table_highlights_the_min_for_lower_is_better_metrics():
    block = Block("s", "fg_ovd_ranking", "box", "FG-OVD (8 tracks)", 0.0, "")
    block.cells = [Cell(BASE, "Hard", {"mrr": 0.4, "median_rank": 3.0}),
                   Cell(FT, "Hard", {"mrr": 0.6, "median_rank": 1.0})]
    html = block_table(block)
    rows = html.split("<tr")
    assert "class='best'>3.0000" not in html
    assert any("class='best'>1.0000" in r for r in rows)   # min rank wins
    assert any("class='best'>60.0%" in r for r in rows)    # max mrr wins
