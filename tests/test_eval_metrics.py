"""Parity + unit tests for ``evaluation.metrics``.

The reference implementations below are verbatim copies of the metric code
they replace (the former multilabel metric implementation and
the original ReImageNet metric), kept here so the new
torchmetrics-style classes are pinned to the exact historical numerics.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluation.metrics import build_metrics, compute_all
from evaluation.metrics.classification import RealAccuracy
from evaluation.metrics.multilabel import (
    BestF1,
    ImageMAP,
    ThresholdPRF1,
    TopKPrecisionRecall,
    TopScoreStats,
)

# ---------------------------------------------------------------------------
# Reference: the former multilabel metric implementation, verbatim.
# ---------------------------------------------------------------------------


def _ref_average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    n_pos = int(labels.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores)
    lab = labels[order]
    tp = 0
    precisions = []
    for i, hit in enumerate(lab):
        if hit:
            tp += 1
            precisions.append(tp / (i + 1))
    return float(np.sum(precisions) / n_pos)


def _ref_multilabel_metrics(per_image, *, thresholds, top_ks) -> dict[str, float]:
    thr = sorted({float(t) for t in thresholds})
    ks = sorted({int(k) for k in top_ks})

    valid = []
    for scores, gt in per_image:
        scores = np.asarray(scores, dtype=np.float64).ravel()
        gt = np.asarray(gt).ravel().astype(bool)
        if int(gt.sum()) == 0:
            continue
        valid.append((scores, gt))
    n = len(valid)
    assert n > 0, "reference helper expects at least one valid image"

    aps = []
    cand_sizes = []
    top_scores = []
    prec_k = {k: [] for k in ks}
    rec_k = {k: [] for k in ks}
    for scores, gt in valid:
        n_pos = int(gt.sum())
        cand_sizes.append(int(scores.shape[0]))
        top_scores.append(float(scores.max()))
        ap = _ref_average_precision(scores, gt.astype(np.float64))
        if ap is not None:
            aps.append(ap)
        order = np.argsort(-scores)
        for k in ks:
            hit = int(gt[order[:k]].sum())
            prec_k[k].append(hit / k)
            rec_k[k].append(hit / n_pos)

    all_scores = np.concatenate([s for s, _ in valid])
    all_gt = np.concatenate([g for _, g in valid])
    pos_total = int(all_gt.sum())

    out = {
        "image_mAP": float(np.mean(aps)) if aps else 0.0,
        "n_images": float(n),
        "avg_candidates": float(np.mean(cand_sizes)),
    }
    for t in thr:
        tag = f"{t:g}"
        pred = all_scores >= t
        fired = int(pred.sum())
        tp = int((pred & all_gt).sum())
        prec = tp / fired if fired else 0.0
        rec = tp / pos_total if pos_total else 0.0
        out[f"prec@t{tag}"] = prec
        out[f"rec@t{tag}"] = rec
        out[f"f1@t{tag}"] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[f"npred@t{tag}"] = fired / n

    order = np.argsort(-all_scores)
    g = all_gt[order]
    tp_cum = np.cumsum(g)
    i = np.arange(1, g.size + 1)
    prec_c = tp_cum / i
    rec_c = tp_cum / pos_total if pos_total else np.zeros_like(tp_cum, dtype=float)
    denom = prec_c + rec_c
    f1_c = np.zeros_like(denom, dtype=float)
    nz = denom > 0
    f1_c[nz] = 2 * prec_c[nz] * rec_c[nz] / denom[nz]
    bi = int(np.argmax(f1_c))
    out["best_threshold"] = float(all_scores[order][bi])
    out["best_f1"] = float(f1_c[bi])
    out["best_prec"] = float(prec_c[bi])
    out["best_rec"] = float(rec_c[bi])
    out["best_npred"] = (bi + 1) / n

    for k in ks:
        out[f"prec@k{k}"] = float(np.mean(prec_k[k]))
        out[f"rec@k{k}"] = float(np.mean(rec_k[k]))

    ts = np.asarray(top_scores)
    for q, name in [(10, "p10"), (25, "p25"), (50, "p50"), (75, "p75"), (90, "p90")]:
        out[f"top_score_{name}"] = float(np.percentile(ts, q))
    out["top_score_mean"] = float(ts.mean())
    out["top_score_min"] = float(ts.min())
    out["top_score_max"] = float(ts.max())
    return out


# ---------------------------------------------------------------------------
# Reference: the original ReImageNet metric, condensed verbatim.
# ---------------------------------------------------------------------------


@torch.no_grad()
def _ref_real_multilabel_scores(img_features, label_sets, text_features, scaler, *, thresholds):
    n = int(img_features.shape[0])
    thr = sorted({float(t) for t in thresholds})
    txt_n = torch.nn.functional.normalize(text_features.float(), dim=-1)
    c = txt_n.shape[0]
    logit_scale, logit_bias = scaler

    rows, cols = [], []
    valid = torch.zeros(n, dtype=torch.bool)
    n_no_label = 0
    for i, s in enumerate(label_sets):
        if not s:
            n_no_label += 1
            continue
        valid[i] = True
        for col in {int(x) for x in s}:
            rows.append(i)
            cols.append(col)
    pos_mask = torch.zeros((n, c), dtype=torch.bool)
    if rows:
        pos_mask[torch.tensor(rows), torch.tensor(cols)] = True

    n_correct = int((~valid).sum().item())
    n_mlc = int(valid.sum().item())
    pos_total = int(pos_mask.sum().item())
    tp = {t: 0 for t in thr}
    fired = {t: 0 for t in thr}

    img_n = torch.nn.functional.normalize(img_features.float(), dim=-1)
    logits = logit_scale * (img_n @ txt_n.T)
    if logit_bias is not None:
        logits = logits + logit_bias
    probs = torch.sigmoid(logits)
    pred = logits.argmax(dim=-1)
    ar = torch.arange(n)
    n_correct += int((pos_mask[ar, pred] & valid).sum().item())
    vmask = valid.unsqueeze(1)
    for t in thr:
        fmask = (probs >= t) & vmask
        fired[t] += int(fmask.sum().item())
        tp[t] += int((fmask & pos_mask).sum().item())

    metrics = {
        "real_n": float(n),
        "real_n_no_label": float(n_no_label),
        "real_top1": n_correct / n,
        "mlc_n": float(n_mlc),
    }
    for t in thr:
        tag = f"{t:g}"
        precision = tp[t] / fired[t] if fired[t] else 0.0
        recall = tp[t] / pos_total if pos_total else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        metrics[f"mlc_precision@{tag}"] = precision
        metrics[f"mlc_recall@{tag}"] = recall
        metrics[f"mlc_f1@{tag}"] = f1
        metrics[f"mlc_preds_per_img@{tag}"] = (fired[t] / n_mlc) if n_mlc else 0.0
    return metrics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

THRESHOLDS = (0.05, 0.2, 0.5)
TOP_KS = (1, 3, 5)


def _ragged_per_image(seed: int = 0, n_images: int = 40):
    """Random ragged (scores, gt) pairs incl. some rows with no positives."""
    rng = np.random.default_rng(seed)
    per_image = []
    for i in range(n_images):
        c = int(rng.integers(4, 30))
        scores = rng.random(c)
        gt = rng.random(c) < 0.3
        if i % 9 == 0:
            gt[:] = False  # no-positive image: must be skipped
        per_image.append((scores, gt))
    assert any(g.any() for _, g in per_image)
    return per_image


def _multilabel_suite():
    return {
        "counts": None,
        "threshold_prf1": ThresholdPRF1(THRESHOLDS),
        "best_f1": BestF1(),
        "topk_prf": TopKPrecisionRecall(TOP_KS),
        "image_map": ImageMAP(),
        "top_score_stats": TopScoreStats(),
    }


def _update_all(metrics: dict, scores: torch.Tensor, target: torch.Tensor) -> None:
    for m in metrics.values():
        m.update(scores, target)


# ---------------------------------------------------------------------------
# Task 1: multilabel metric parity
# ---------------------------------------------------------------------------


def test_multilabel_parity_ragged_per_image_updates():
    per_image = _ragged_per_image()
    expected = _ref_multilabel_metrics(per_image, thresholds=THRESHOLDS, top_ks=TOP_KS)

    metrics = build_metrics(
        [
            {"name": "counts"},
            {"name": "threshold_prf1", "thresholds": list(THRESHOLDS)},
            {"name": "best_f1"},
            {"name": "topk_prf", "ks": list(TOP_KS)},
            {"name": "image_map"},
            {"name": "top_score_stats"},
        ]
    )
    for scores, gt in per_image:
        s = torch.from_numpy(np.asarray(scores, dtype=np.float64)).unsqueeze(0)
        t = torch.from_numpy(np.asarray(gt)).bool().unsqueeze(0)
        for m in metrics.values():
            m.update(s, t)
    got = compute_all(metrics)

    assert set(got) == set(expected)
    for key, val in expected.items():
        assert got[key] == pytest.approx(val, abs=1e-9), key


def test_multilabel_batched_equals_per_image():
    """Fixed-C data fed as one batch must equal per-image updates."""
    rng = np.random.default_rng(1)
    scores = rng.random((25, 12))
    gt = rng.random((25, 12)) < 0.25
    gt[3] = False

    batched = build_metrics(
        [{"name": "threshold_prf1", "thresholds": list(THRESHOLDS)}, {"name": "best_f1"},
         {"name": "topk_prf", "ks": list(TOP_KS)}, {"name": "image_map"},
         {"name": "top_score_stats"}, {"name": "counts"}]
    )
    for m in batched.values():
        m.update(torch.from_numpy(scores), torch.from_numpy(gt))
    ref = _ref_multilabel_metrics(list(zip(scores, gt)), thresholds=THRESHOLDS, top_ks=TOP_KS)
    got = compute_all(batched)
    for key, val in ref.items():
        assert got[key] == pytest.approx(val, abs=1e-9), key


def test_multilabel_empty_returns_zeros():
    metrics = build_metrics(
        [{"name": "threshold_prf1", "thresholds": [0.5]}, {"name": "best_f1"},
         {"name": "topk_prf", "ks": [1]}, {"name": "image_map"},
         {"name": "top_score_stats"}, {"name": "counts"}]
    )
    got = compute_all(metrics)
    assert got["n_images"] == 0.0
    assert all(v == 0.0 for v in got.values())


def test_topk_larger_than_candidates_uses_k_denominator():
    # 2 candidates, k=5: reference divides hits by k, not by min(k, C).
    metrics = TopKPrecisionRecall((5,))
    metrics.update(torch.tensor([[0.9, 0.1]]), torch.tensor([[True, False]]))
    got = metrics.compute()
    assert got["prec@k5"] == pytest.approx(1 / 5)
    assert got["rec@k5"] == pytest.approx(1.0)


def test_build_metrics_unknown_name_raises():
    with pytest.raises(ValueError, match="nope"):
        build_metrics([{"name": "nope"}])


def test_compute_all_key_collision_raises():
    metrics = {"a": ThresholdPRF1((0.5,)), "b": ThresholdPRF1((0.5,))}
    scores = torch.rand(2, 4)
    target = torch.tensor([[True, False, False, False]] * 2)
    for m in metrics.values():
        m.update(scores, target)
    with pytest.raises(ValueError, match="duplicate"):
        compute_all(metrics)


# ---------------------------------------------------------------------------
# Task 2: ReaL accuracy parity
# ---------------------------------------------------------------------------


def test_real_accuracy_parity_with_reimagenet_reference():
    torch.manual_seed(0)
    n, c, d = 60, 17, 32
    img = torch.randn(n, d)
    txt = torch.randn(c, d)
    rng = np.random.default_rng(2)
    label_sets: list[set[int]] = []
    for i in range(n):
        if i % 7 == 0:
            label_sets.append(set())  # category-N
        else:
            label_sets.append(set(rng.choice(c, size=rng.integers(1, 4), replace=False).tolist()))
    scale, bias = 10.0, -5.0

    expected = _ref_real_multilabel_scores(
        img, label_sets, txt, (scale, bias), thresholds=(0.3, 0.5)
    )

    # New path: caller computes calibrated probs, metrics consume (scores, target).
    img_n = torch.nn.functional.normalize(img.float(), dim=-1)
    txt_n = torch.nn.functional.normalize(txt.float(), dim=-1)
    probs = torch.sigmoid(scale * (img_n @ txt_n.T) + bias)
    target = torch.zeros(n, c, dtype=torch.bool)
    for i, s in enumerate(label_sets):
        for lab in s:
            target[i, lab] = True

    real = RealAccuracy()
    prf = ThresholdPRF1((0.3, 0.5))
    real.update(probs, target)
    prf.update(probs, target)
    got_real = real.compute()
    got_prf = prf.compute()

    assert got_real["real_top1"] == pytest.approx(expected["real_top1"])
    assert got_real["real_n_no_label"] == expected["real_n_no_label"]
    assert got_real["real_n"] == expected["real_n"]
    for t in ("0.3", "0.5"):
        assert got_prf[f"prec@t{t}"] == pytest.approx(expected[f"mlc_precision@{t}"]), t
        assert got_prf[f"rec@t{t}"] == pytest.approx(expected[f"mlc_recall@{t}"]), t
        assert got_prf[f"f1@t{t}"] == pytest.approx(expected[f"mlc_f1@{t}"]), t
        assert got_prf[f"npred@t{t}"] == pytest.approx(expected[f"mlc_preds_per_img@{t}"]), t


def test_real_accuracy_empty_admissible_counts_correct():
    real = RealAccuracy()
    scores = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    target = torch.tensor([[False, False], [True, False]])  # row0 = category-N, row1 miss
    real.update(scores, target)
    got = real.compute()
    assert got["real_top1"] == pytest.approx(0.5)
    assert got["real_n_no_label"] == 1.0


def test_real_accuracy_labeled_excludes_category_n():
    """real_top1_labeled follows the standard ReaL convention (Beyer et al. /
    timm RealLabelsImagenet): category-N rows are excluded from numerator and
    denominator, so it is never inflated by unlabeled images."""
    real = RealAccuracy()
    scores = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]])
    # row0 category-N (counts correct for real_top1, excluded for labeled);
    # row1 miss; row2 hit.
    target = torch.tensor([[False, False], [True, False], [True, False]])
    real.update(scores, target)
    got = real.compute()
    assert got["real_top1"] == pytest.approx(2 / 3)          # category-N counted correct
    assert got["real_top1_labeled"] == pytest.approx(1 / 2)  # 1 hit of 2 labeled rows

    # all-category-N edge: labeled accuracy has no support -> 0, not NaN
    real = RealAccuracy()
    real.update(torch.tensor([[0.9, 0.1]]), torch.tensor([[False, False]]))
    got = real.compute()
    assert got["real_top1"] == pytest.approx(1.0)
    assert got["real_top1_labeled"] == pytest.approx(0.0)


def test_topk_accuracy_collection_matches_manual():
    from evaluation.metrics.classification import topk_accuracy_collection

    torch.manual_seed(3)
    logits = torch.randn(50, 10)
    labels = torch.randint(0, 10, (50,))
    coll = topk_accuracy_collection(num_classes=10, ks=(1, 5))
    for m in coll.values():
        m.update(logits, labels)
    got = compute_all(coll)
    top1 = (logits.argmax(1) == labels).float().mean().item()
    top5 = (logits.topk(5, dim=1).indices == labels[:, None]).any(1).float().mean().item()
    assert got["top1"] == pytest.approx(top1)
    assert got["top5"] == pytest.approx(top5)


def test_val_mlc_bundle_key_set_is_stable():
    """finetune/tasks/crop_contrastive.py::_multilabel_scalars builds this
    exact bundle and prefixes val/mlc_ — the wandb key set must not drift."""
    thresholds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    top_ks = [1, 3, 5]
    metrics = build_metrics(
        [
            {"name": "counts"},
            {"name": "threshold_prf1", "thresholds": thresholds},
            {"name": "best_f1"},
            {"name": "topk_prf", "ks": top_ks},
            {"name": "image_map"},
            {"name": "top_score_stats"},
        ]
    )
    scores = torch.rand(4, 6)
    target = torch.rand(4, 6) < 0.4
    target[0, 0] = True  # ensure at least one valid row
    for m in metrics.values():
        m.update(scores, target)
    got = {f"val/mlc_{k}" for k in compute_all(metrics)}

    ref = _ref_multilabel_metrics(
        list(zip(scores.numpy(), target.numpy())),
        thresholds=thresholds, top_ks=top_ks,
    )
    assert got == {f"val/mlc_{k}" for k in ref}


def test_build_metrics_disables_cross_rank_sync():
    """Both consumers are rank-local by contract (offline = single process;
    training val scores the full unsharded carve on every rank) — a
    compute-time all-reduce would double-count."""
    metrics = build_metrics(
        [{"name": "counts"}, {"name": "accuracy", "ks": [1]}], num_classes=3
    )
    from torchmetrics import Metric

    for metric in metrics.values():
        for sub in metric.modules():
            if isinstance(sub, Metric):
                assert sub.sync_on_compute is False


def test_update_all_moves_batch_to_cpu_states():
    from evaluation.metrics import update_all

    metrics = build_metrics([{"name": "threshold_prf1", "thresholds": [0.5]}])
    scores = torch.rand(3, 4)
    target = torch.rand(3, 4) < 0.5
    target[0, 0] = True
    update_all(metrics, scores, target)   # CPU-to-CPU: must simply work
    got = compute_all(metrics)
    assert "prec@t0.5" in got


def test_compute_all_rejects_non_dict_compute():
    class _Bad(torch.nn.Module):
        def compute(self):
            return torch.zeros(())

    with pytest.raises(TypeError, match="mapping"):
        compute_all({"bad": _Bad()})


def test_accuracy_builder_requires_ks():
    with pytest.raises(ValueError, match="ks"):
        build_metrics([{"name": "accuracy"}], num_classes=3)
