"""Unit tests for the ovseg scoring + geometry (pure CPU, synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluation.dense.ovseg.miou import (
    ConfusionAccumulator,
    mask_to_grid_indices,
    paste_region_scores,
)
from evaluation.dense.ovseg.vocab import (
    collapse_queries_to_classes,
    load_vocab,
)


# --------------------------------------------------------------------------- #
# ConfusionAccumulator
# --------------------------------------------------------------------------- #

def test_miou_perfect_prediction():
    acc = ConfusionAccumulator(3)
    gt = np.array([[0, 1], [2, 255]])
    acc.update(gt.copy(), gt)
    m = acc.compute()
    assert m["mIoU"] == pytest.approx(1.0)
    assert m["aAcc"] == pytest.approx(1.0)
    assert m["n_classes_seen"] == 3


def test_miou_hand_computed():
    # gt: 2x2 all class 0; pred: half class 0, half class 1.
    acc = ConfusionAccumulator(2)
    gt = np.zeros((2, 2), dtype=np.int64)
    pred = np.array([[0, 0], [1, 1]])
    acc.update(pred, gt)
    m = acc.compute()
    # class0: TP=2 FN=2 FP=0 -> IoU .5 ; class1: TP=0 FP=2, union 2 -> 0.
    assert m["mIoU"] == pytest.approx(0.25)
    assert m["aAcc"] == pytest.approx(0.5)


def test_miou_ignore_and_unassigned():
    acc = ConfusionAccumulator(2)
    gt = np.array([[0, 255], [1, 1]])
    pred = np.array([[0, 1], [-1, 1]])  # ignore pixel + one unassigned
    acc.update(pred, gt)
    m = acc.compute()
    # class0: TP=1 (ignore pixel dropped) IoU 1.0; class1: TP=1 FN=1 -> 0.5.
    assert m["mIoU"] == pytest.approx(0.75)


def test_miou_absent_class_excluded():
    acc = ConfusionAccumulator(5)  # classes 2..4 never appear anywhere
    gt = np.array([[0, 1]])
    acc.update(gt.copy(), gt)
    assert acc.compute()["mIoU"] == pytest.approx(1.0)


def test_miou_shape_mismatch_raises():
    acc = ConfusionAccumulator(2)
    with pytest.raises(ValueError, match="shape mismatch"):
        acc.update(np.zeros((2, 2)), np.zeros((2, 3)))


def test_miou_bad_gt_label_raises():
    acc = ConfusionAccumulator(2)
    with pytest.raises(ValueError, match="GT labels"):
        acc.update(np.zeros((1, 1)), np.full((1, 1), 7))


# --------------------------------------------------------------------------- #
# mask -> patch-grid bags
# --------------------------------------------------------------------------- #

def test_mask_to_grid_full_and_quadrant():
    full = np.ones((32, 32), dtype=bool)
    assert mask_to_grid_indices(full, 4, 4, 0.0) == list(range(16))
    quad = np.zeros((32, 32), dtype=bool)
    quad[:16, :16] = True  # top-left quadrant -> patches (0,0),(0,1),(1,0),(1,1)
    assert mask_to_grid_indices(quad, 4, 4, 0.5) == [0, 1, 4, 5]


def test_mask_to_grid_thin_mask_falls_back_to_best_patch():
    thin = np.zeros((64, 64), dtype=bool)
    thin[33, 33] = True  # single pixel in patch (2,2) of a 4x4 grid
    idx = mask_to_grid_indices(thin, 4, 4, 0.9)  # coverage ≪ 0.9 everywhere
    assert idx == [10]


def test_mask_to_grid_empty_mask():
    assert mask_to_grid_indices(np.zeros((8, 8), dtype=bool), 2, 2, 0.0) == []


# --------------------------------------------------------------------------- #
# TextRegion-style pasting
# --------------------------------------------------------------------------- #

def _two_region_setup():
    h = w = 4
    m1 = np.zeros((h, w), dtype=bool); m1[:, :2] = True
    m2 = np.zeros((h, w), dtype=bool); m2[:, 2:] = True
    scores = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # region1 -> cls0, region2 -> cls1
    return scores, [m1, m2], (h, w)


def test_paste_argmax_and_uncovered():
    scores, masks, hw = _two_region_setup()
    masks[1][:, 3] = False  # last column uncovered now
    pred = paste_region_scores(scores, masks, hw, logit_scale=50.0,
                               prob_thd=0.0, has_background=False)
    assert (pred[:, :2] == 0).all() and (pred[:, 2] == 1).all()
    assert (pred[:, 3] == -1).all()  # no region -> no prediction


def test_paste_background_benchmark():
    scores, masks, hw = _two_region_setup()
    masks[1][:, 3] = False
    pred = paste_region_scores(scores, masks, hw, logit_scale=50.0,
                               prob_thd=0.0, has_background=True)
    assert (pred[:, 3] == 0).all()  # uncovered -> background class


def test_paste_prob_threshold_reassigns_low_confidence():
    # Two overlapping regions voting for different classes -> prob ~0.5 < 0.9.
    h = w = 2
    m = np.ones((h, w), dtype=bool)
    scores = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    pred = paste_region_scores(scores, [m, m], (h, w), logit_scale=1.0,
                               prob_thd=0.9, has_background=True)
    assert (pred == 0).all()


def test_paste_overlap_sums_scores():
    # Overlap region gets 2x cls0 votes vs 1x cls1 -> cls0 wins there.
    h = w = 2
    m_all = np.ones((h, w), dtype=bool)
    m_left = np.zeros((h, w), dtype=bool); m_left[:, 0] = True
    scores = torch.tensor([[0.0, 0.6], [1.0, 0.0]])  # all->cls1(.6), left->cls0(1.)
    pred = paste_region_scores(scores, [m_all, m_left], (h, w), logit_scale=50.0,
                               prob_thd=0.0, has_background=False)
    assert (pred[:, 0] == 0).all() and (pred[:, 1] == 1).all()


# --------------------------------------------------------------------------- #
# Vocabularies (vendored TextRegion files)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,n_cls,has_bg", [
    ("cocostuff", 171, False), ("coco_object", 81, True),
])
def test_vocab_counts(name, n_cls, has_bg):
    v = load_vocab(name)
    assert v.num_classes == n_cls
    assert v.has_background == has_bg
    assert len(v.query_words) == len(v.query_idx) >= n_cls


def test_vocab_coco_object_background_synonyms():
    v = load_vocab("coco_object")
    assert v.class_names[0] == "sky"          # first synonym of the bg line
    assert v.query_idx[:5] == (0, 0, 0, 0, 0)  # many queries -> class 0
    assert v.class_names[1] == "person"
    assert len(v.query_words) > v.num_classes


def test_vocab_unknown_benchmark_raises():
    with pytest.raises(ValueError, match="unknown semseg benchmark"):
        load_vocab("voc7")


def test_collapse_queries_max():
    v = load_vocab("coco_object")
    q = torch.zeros(2, len(v.query_words))
    q[0, 0], q[0, 1] = 0.2, 0.9   # two background synonyms
    person_col = v.query_idx.index(1)
    q[1, person_col] = 0.7
    c = collapse_queries_to_classes(q, v)
    assert c.shape == (2, 81)
    assert c[0, 0] == pytest.approx(0.9)      # max over synonyms
    assert c[1, 1] == pytest.approx(0.7)


def test_collapse_single_query_vocab_passthrough():
    v = load_vocab("cocostuff")
    q = torch.randn(3, 171)
    assert collapse_queries_to_classes(q, v) is q
