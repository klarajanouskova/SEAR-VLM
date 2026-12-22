"""Unit tests for the extracted region-recognition scoring meter.

Pins the top-1 / top-5 / hard-negative-outranking tallies (and the ``C <= 5``
top-5 guard) after moving the math out of the runner into
``evaluation.dense.region_recognition.metrics``. CPU-only, model-free.

``gt_idx`` is a length-R list of *admissible column sets* (one list per
region) — single-label callers (COCO/SACo-Gold-shaped) pass a singleton list
per region; the ReImageNet multi-label case is exercised separately below.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.dense.cache import FeatureCache  # noqa: E402
from evaluation.dense.region_recognition.metrics import RegionRecognitionMeter  # noqa: E402
from evaluation.dense.region_recognition.runner import task_region_recognition  # noqa: E402
from evaluation.dense.region_source import RegionSourceOptions  # noqa: E402
from evaluation.dense.samples import EvalSample, GTInstance  # noqa: E402


def test_top1_top5_and_negatives_all_correct():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Two regions, 6 candidates; each region's argmax is its GT column.
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],
                           [0.0, 5, 4, 3, 2, 1]])
    preds = m.update(logits, [[0], [1]], neg_cols=[2])
    assert preds == [0, 1]                       # returned top-1 columns (for viz)
    out = m.compute()
    assert out["region_top1"] == 1.0
    assert out["n_regions"] == 2.0
    assert out["avg_candidates"] == 6.0
    assert out["region_top5"] == 1.0             # C=6 > 5 → reported
    assert out["n_top5_regions"] == 2.0
    assert out["neg_outrank_rate"] == 0.0        # negative never outranks the truth


def test_top5_skipped_for_small_candidate_set():
    m = RegionRecognitionMeter()
    m.note_candidates(4)
    logits = torch.tensor([[3.0, 2, 1, 0]])      # argmax 0 == GT
    m.update(logits, [[0]], neg_cols=[])
    out = m.compute()
    assert out["region_top1"] == 1.0
    assert "region_top5" not in out              # C=4 <= 5 → not reported
    assert "neg_outrank_rate" not in out         # no negatives seen


def test_negative_outranks_truth_is_counted():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # GT is column 0 (score 1), but hard-negative column 1 scores 5 → outranks.
    logits = torch.tensor([[1.0, 5, 0, 0, 0, 0]])
    m.update(logits, [[0]], neg_cols=[1])
    out = m.compute()
    assert out["region_top1"] == 0.0             # argmax is col 1, not GT col 0
    assert out["neg_outrank_rate"] == 1.0


def test_avg_candidates_counts_every_image_even_without_regions():
    m = RegionRecognitionMeter()
    m.note_candidates(80)                        # e.g. a COCO image with no matched region
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]), [[0]], neg_cols=[])
    out = m.compute()
    assert out["avg_candidates"] == 43.0         # (80 + 6) / 2
    assert out["n_regions"] == 1.0


# --------------------------------------------------------------------------- #
# region_top1_among_localized / n_localized_regions — top-1 restricted to the
# GT instances whose region_source actually matched a detection (excludes the
# fallback-to-GT ones), so it is directly comparable to detector_recognition's
# acc_among_localized. Only tracked when a caller passes `localized`.
# --------------------------------------------------------------------------- #

def test_localized_metric_absent_when_not_tracked():
    # region_source="gt" never passes `localized` -> the metric must not appear
    # (it has no meaning there; region_top1 already covers everything).
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]), [[0]], neg_cols=[])
    out = m.compute()
    assert "region_top1_among_localized" not in out
    assert "n_localized_regions" not in out


def test_localized_metric_excludes_missed_regions():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Region 0: localized, correct (argmax 0 == GT 0).
    # Region 1: MISSED (fell back to GT geometry), but happens to score correct
    #   too — it must still be excluded from the localized numerator/denominator.
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],
                           [5.0, 4, 3, 2, 1, 0]])
    m.update(logits, [[0], [0]], neg_cols=[], localized=[True, False])
    out = m.compute()
    assert out["region_top1"] == 1.0                       # both regions correct, over ALL instances
    assert out["region_top1_among_localized"] == 1.0        # only region 0 counted
    assert out["n_localized_regions"] == 1.0


def test_localized_metric_wrong_prediction_not_counted():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Region 0: localized, correct. Region 1: localized, WRONG.
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],   # argmax 0 == GT 0 -> correct
                           [0.0, 5, 4, 3, 2, 1]])  # argmax 1 != GT 0 -> wrong
    m.update(logits, [[0], [0]], neg_cols=[], localized=[True, True])
    out = m.compute()
    assert out["region_top1"] == 0.5
    assert out["region_top1_among_localized"] == 0.5
    assert out["n_localized_regions"] == 2.0


def test_localized_metric_equals_top1_when_no_misses():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],
                           [0.0, 5, 4, 3, 2, 1]])
    m.update(logits, [[0], [1]], neg_cols=[], localized=[True, True])
    out = m.compute()
    assert out["region_top1"] == out["region_top1_among_localized"] == 1.0
    assert out["n_localized_regions"] == out["n_regions"] == 2.0


def test_localized_metric_accumulates_across_update_calls():
    # Two images (two `update` calls), one localized instance each — the
    # denominator/numerator must accumulate, not reset per call.
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]), [[0]], neg_cols=[], localized=[True])
    m.update(torch.tensor([[0.0, 5, 4, 3, 2, 1]]), [[0]], neg_cols=[], localized=[False])
    out = m.compute()
    assert out["n_regions"] == 2.0
    assert out["n_localized_regions"] == 1.0
    assert out["region_top1"] == 0.5              # first correct, second wrong
    assert out["region_top1_among_localized"] == 1.0  # only the first (localized) counted


# --------------------------------------------------------------------------- #
# region_top1_strict — top-1 over ALL scored regions with a localization miss
# counted as WRONG (whatever the GT-fallback pooling happened to predict). This
# is the ONLY top-1 comparable to detector_recognition's `top1`; region_top1 is
# GT-fallback contaminated (the encoder gets oracle geometry for free on exactly
# the instances the detector failed). Same _tracks_localization gate as
# region_top1_among_localized: only emitted when `localized` is passed.
# --------------------------------------------------------------------------- #

def test_strict_metric_absent_when_not_tracked():
    # region_source="gt" never passes `localized` -> no localization to be strict
    # about, so the metric must not appear at all.
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]), [[0]], neg_cols=[])
    out = m.compute()
    assert "region_top1_strict" not in out


def test_strict_metric_equals_top1_when_no_misses():
    # Nothing missed -> the fallback never fires -> strict and region_top1 are
    # the same number (and so is region_top1_among_localized).
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],   # argmax 0 == GT 0 -> correct
                           [0.0, 5, 4, 3, 2, 1]])  # argmax 1 != GT 0 -> wrong
    m.update(logits, [[0], [0]], neg_cols=[], localized=[True, True])
    out = m.compute()
    assert out["region_top1_strict"] == out["region_top1"] == 0.5
    assert out["region_top1_strict"] == out["region_top1_among_localized"]


def test_strict_metric_counts_a_missed_region_as_wrong():
    # Region 0: localized, correct. Region 1: MISSED (pooled the fallback GT box)
    # yet still "correct" — region_top1 happily counts that free oracle hit, so
    # strict MUST NOT: it is exactly the contamination the metric exists to strip.
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],
                           [5.0, 4, 3, 2, 1, 0]])
    m.update(logits, [[0], [0]], neg_cols=[], localized=[True, False])
    out = m.compute()
    assert out["region_top1"] == 1.0                        # contaminated: 2/2
    assert out["region_top1_strict"] == 0.5                 # 1 localized hit / 2 regions
    assert out["region_top1_strict"] < out["region_top1"]
    # strict == top1_localized / n_total, by construction.
    assert out["region_top1_strict"] == m.top1_localized / out["n_regions"]
    assert out["region_top1_among_localized"] == 1.0        # unchanged: 1/1


def test_strict_metric_accumulates_across_update_calls():
    # Three regions across two images: one localized+correct, one localized+wrong,
    # one missed(+"correct" via the GT fallback).
    #   region_top1               = 2/3  (the free oracle hit counted)
    #   region_top1_strict        = 1/3  (the missed one is WRONG)
    #   region_top1_among_localized = 1/2
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0],    # localized, correct
                           [0.0, 5, 4, 3, 2, 1]]),  # localized, wrong
             [[0], [0]], neg_cols=[], localized=[True, True])
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]),  # MISSED, but "correct"
             [[0]], neg_cols=[], localized=[False])
    out = m.compute()
    assert out["n_regions"] == 3.0
    assert out["n_localized_regions"] == 2.0
    assert out["region_top1"] == pytest.approx(2 / 3)
    assert out["region_top1_strict"] == pytest.approx(1 / 3)
    assert out["region_top1_among_localized"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# task_region_recognition wiring: resolve_region's `miss` flag must reach the
# meter as `localized=not miss`, per-instance, in order — this is the wiring a
# unit test on the meter alone cannot catch. `resolve_region` itself is
# monkeypatched (its own miss-vs-fallback behaviour is out of scope here); the point here is purely "does the task wire
# the flag through correctly end to end".
# --------------------------------------------------------------------------- #

class _FakeEncoder:
    """Deterministic stand-in for a DenseEncoder: `region_pool` ignores tokens
    entirely and always returns a "predicts cat" embedding, so correctness is
    controlled purely by which GT label the test assigns each image."""

    name = "fake"
    device = torch.device("cpu")
    image_size = 64
    patch_size = 16
    grid_size = 4

    def text_features(self, labels: list[str]) -> torch.Tensor:
        vecs = {"cat": [1.0, 0.0], "dog": [0.0, 1.0]}
        return torch.stack([torch.tensor(vecs[l]) for l in labels])

    def region_pool(self, tokens, pad, mask, img_idx) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0]] * pad.shape[0])  # always "predicts" cat

    def score(self, sem: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return sem @ txt.T


def _two_image_setup():
    enc = _FakeEncoder()
    ins1 = GTInstance(label="cat", box_xywh_norm=(0.1, 0.1, 0.2, 0.2))
    s1 = EvalSample(image_id="img1", image_path="img1.jpg", width=100, height=100, instances=[ins1])
    ins2 = GTInstance(label="dog", box_xywh_norm=(0.1, 0.1, 0.2, 0.2))
    s2 = EvalSample(image_id="img2", image_path="img2.jpg", width=100, height=100, instances=[ins2])
    cache = FeatureCache()
    cache._tok[(enc.name, s1.uid)] = torch.zeros(1, 4, 4)
    cache._tok[(enc.name, s2.uid)] = torch.zeros(1, 4, 4)
    return enc, cache, s1, s2


def test_task_region_recognition_excludes_missed_instance_from_localized_subset(monkeypatch):
    import evaluation.dense.region_recognition.runner as rr

    # img1 (GT "cat") localized -> the fake encoder's "always cat" prediction
    # is correct. img2 (GT "dog") MISSED (falls back to GT geometry) -> the
    # same "always cat" prediction is wrong there. A missed-but-would-be-wrong
    # instance is the sharpest test of exclusion: if the wiring leaked it into
    # the localized bucket, region_top1_among_localized would drop below 1.0.
    def _fake_resolve_region(sample, idx, instance, opts):
        miss = sample.uid == "img2.jpg"
        return instance.box_xywh_norm, None, miss

    monkeypatch.setattr(rr, "resolve_region", _fake_resolve_region)
    enc, cache, s1, s2 = _two_image_setup()
    opts = RegionSourceOptions(region_source="owlv2_vocab_box", match_iou=0.5)  # any region_source != "gt"
    result = task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0, region_opts=opts,
    )
    m = result.metrics["fake"]
    assert m["region_top1"] == pytest.approx(0.5)                 # cat correct, dog wrong
    assert m["region_top1_among_localized"] == pytest.approx(1.0)  # only the localized (cat) region counted
    assert m["region_top1_strict"] == pytest.approx(0.5)           # 1 localized hit / 2 instances
    assert m["n_localized_regions"] == 1.0
    assert m["region_localization_miss_rate"] == pytest.approx(0.5)


def test_task_region_recognition_localized_metric_equals_top1_with_no_misses(monkeypatch):
    import evaluation.dense.region_recognition.runner as rr

    monkeypatch.setattr(
        rr, "resolve_region",
        lambda sample, idx, instance, opts: (instance.box_xywh_norm, None, False),
    )
    enc, cache, s1, s2 = _two_image_setup()
    opts = RegionSourceOptions(region_source="owlv2_vocab_box", match_iou=0.5)
    result = task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0, region_opts=opts,
    )
    m = result.metrics["fake"]
    assert m["region_top1"] == m["region_top1_among_localized"] == pytest.approx(0.5)
    assert m["n_localized_regions"] == m["n_regions"] == 2.0
    assert m["region_localization_miss_rate"] == 0.0


def test_task_region_recognition_gt_source_never_tracks_localized(monkeypatch):
    # region_source="gt" (the default) must not emit region_top1_among_localized
    # at all — the "localized vs missed" distinction has no meaning there.
    enc, cache, s1, s2 = _two_image_setup()
    result = task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0,
    )
    m = result.metrics["fake"]
    assert "region_top1_among_localized" not in m
    assert "region_top1_strict" not in m
    assert "n_localized_regions" not in m
    assert "region_localization_miss_rate" not in m


# --------------------------------------------------------------------------- #
# save_failures_dir: per-instance JSONL sidecar (evaluation.dense.failures).
# Only written for a predicted `region_source` (owlv2_vocab_box/owlv2_vocab_sam3_mask/
# sam3_vocab_box/sam3_vocab_mask) — "gt" and "sam3_gtbox_mask" are skipped silently.
# --------------------------------------------------------------------------- #

def test_task_region_recognition_writes_failure_jsonl(monkeypatch, tmp_path):
    import evaluation.dense.region_recognition.runner as rr

    # img1 ("cat") localized at its own GT box (miss=False); img2 ("dog") MISSED
    # (falls back to GT geometry, miss=True) — mirrors the localization-miss
    # test above so both branches (matched / not matched) are exercised.
    def _fake_resolve_region(sample, idx, instance, opts):
        miss = sample.uid == "img2.jpg"
        return instance.box_xywh_norm, None, miss

    monkeypatch.setattr(rr, "resolve_region", _fake_resolve_region)
    enc, cache, s1, s2 = _two_image_setup()
    opts = RegionSourceOptions(region_source="owlv2_vocab_box", match_iou=0.5)
    save_dir = tmp_path / "failures"

    rr.task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0, region_opts=opts,
        save_failures_dir=save_dir,
    )

    files = list(save_dir.glob("*.jsonl"))
    assert len(files) == 1
    assert files[0].name == "region_recognition_test_ds_owlv2_vocab_box_fake.jsonl"
    lines = files[0].read_text().strip().splitlines()
    assert len(lines) == 2  # one record per GT instance (img1 "cat" + img2 "dog")
    recs = [json.loads(line) for line in lines]
    by_uid = {r["uid"]: r for r in recs}

    r1 = by_uid["img1.jpg"]
    assert r1["instance_idx"] == 0
    assert r1["dataset"] == "test-ds"
    assert r1["gt_label"] == "cat"
    assert r1["box_xywh_norm"] == pytest.approx([0.1, 0.1, 0.2, 0.2])
    assert r1["candidates"] == ["cat", "dog"]
    assert r1["matched"] is True
    assert r1["match_iou"] == pytest.approx(1.0)
    assert r1["det_box_xyxy_px"] == pytest.approx([10.0, 10.0, 30.0, 30.0])
    assert r1["det_score"] is None
    assert r1["encoder_name"] == "fake"
    assert r1["encoder_pred_label"] == "cat"          # FakeEncoder always predicts "cat"
    assert r1["encoder_pred_correct"] is True
    assert r1["encoder_top3_labels"] == ["cat", "dog"]
    assert r1["encoder_pred_negative_outrank"] is None  # no negative_labels on this sample

    r2 = by_uid["img2.jpg"]
    assert r2["gt_label"] == "dog"
    assert r2["matched"] is False
    assert r2["match_iou"] is None
    assert r2["det_box_xyxy_px"] is None
    assert r2["encoder_pred_label"] == "cat"
    assert r2["encoder_pred_correct"] is False        # GT is "dog", FakeEncoder still says "cat"


def test_task_region_recognition_skips_failure_jsonl_for_gt_source(tmp_path):
    # region_source="gt" (the default) has no detector-vs-encoder story — the
    # sidecar must not be written at all, even with save_failures_dir set.
    enc, cache, s1, s2 = _two_image_setup()
    save_dir = tmp_path / "failures"
    task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0,
        save_failures_dir=save_dir,
    )
    assert not save_dir.exists()


def test_task_region_recognition_skips_failure_jsonl_for_sam3_gtbox_mask_source(monkeypatch, tmp_path):
    # region_source="sam3_gtbox_mask" is prompted with the exact GT box — never a
    # localization miss — so it is excluded from _FAILURE_ELIGIBLE_REGION_SOURCES
    # and must also be skipped silently. resolve_region is monkeypatched (as in
    # the other region_source!="gt" tests above) purely so this doesn't need a
    # real SAM3 localizer — the point under test is the skip, not resolution.
    import evaluation.dense.region_recognition.runner as rr

    monkeypatch.setattr(
        rr, "resolve_region",
        lambda sample, idx, instance, opts: (instance.box_xywh_norm, None, False),
    )
    enc, cache, s1, s2 = _two_image_setup()
    save_dir = tmp_path / "failures"
    opts = RegionSourceOptions(region_source="sam3_gtbox_mask")
    rr.task_region_recognition(
        [enc], [s1, s2], "test-ds", ["cat", "dog"], cache=cache,
        source="box", mask_threshold=0.25, viz_examples=0, region_opts=opts,
        save_failures_dir=save_dir,
    )
    assert not save_dir.exists()

def test_multi_label_region_hit_if_any_admissible_label_matches():
    """A region admissible for columns {0, 2}; argmax lands on column 2 —
    the ReImageNet-style "any admissible label counts as correct" case."""
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    logits = torch.tensor([[1.0, 0, 5, 0, 0, 0]])
    preds = m.update(logits, [[0, 2]], neg_cols=[])
    assert preds == [2]
    out = m.compute()
    assert out["region_top1"] == 1.0


def test_multi_label_region_top5_membership():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Top-5 (of 6) columns are 0,1,2,3,5 (col 4 excluded); admissible {4} misses.
    logits = torch.tensor([[5.0, 4, 3, 2, 0, 1]])
    m.update(logits, [[4]], neg_cols=[])
    out = m.compute()
    assert out["region_top1"] == 0.0
    assert out["region_top5"] == 0.0


def test_multi_label_neg_outrank_uses_max_admissible_score():
    """neg_outrank compares against the BEST admissible column's score, not
    an arbitrary one — a hard negative must beat every admissible label to
    count as an outrank."""
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Admissible {0, 2}; best admissible score is col 2's 5.0. Negative col 1
    # scores 3.0 — does not outrank the best admissible score.
    logits = torch.tensor([[1.0, 3, 5, 0, 0, 0]])
    m.update(logits, [[0, 2]], neg_cols=[1])
    out = m.compute()
    assert out["neg_outrank_rate"] == 0.0


def test_macro_macc_is_per_class_mean_not_micro():
    """CLIPSelf "mAcc": unweighted mean of per-class accuracies (COCO-panoptic)."""
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    # Class "cat": 3 regions, all top-1 correct. Class "dog": 1 region, wrong
    # at top-1 but inside top-5. Micro top1 = 3/4; macro = (1.0 + 0.0)/2.
    logits = torch.tensor([[5.0, 4, 3, 2, 1, 0],
                           [5.0, 4, 3, 2, 1, 0],
                           [5.0, 4, 3, 2, 1, 0],
                           [5.0, 4, 3, 2, 1, 0]])
    m.update(logits, [[0], [0], [0], [1]], neg_cols=[],
             labels=["cat", "cat", "cat", "dog"])
    out = m.compute()
    assert out["region_top1"] == pytest.approx(0.75)
    assert out["region_top1_macro"] == pytest.approx(0.5)
    assert out["region_top5_macro"] == pytest.approx(1.0)   # dog hit within top-5
    assert out["n_classes_scored"] == 2.0


def test_macro_absent_without_labels():
    m = RegionRecognitionMeter()
    m.note_candidates(6)
    m.update(torch.tensor([[5.0, 4, 3, 2, 1, 0]]), [[0]], neg_cols=[])
    out = m.compute()
    assert "region_top1_macro" not in out
    assert "region_top5_macro" not in out


def test_macro_top5_only_over_regions_with_top5():
    """Per-class top-5 uses only regions scored with C > 5 (n5 denominator)."""
    m = RegionRecognitionMeter()
    m.note_candidates(4)
    # C=4 <= 5: contributes to macro top-1 but not macro top-5.
    m.update(torch.tensor([[3.0, 2, 1, 0]]), [[1]], neg_cols=[], labels=["cat"])
    out = m.compute()
    assert out["region_top1_macro"] == pytest.approx(0.0)
    assert "region_top5_macro" not in out
