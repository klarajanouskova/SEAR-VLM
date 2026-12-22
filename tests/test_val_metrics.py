"""Unit tests for finetune.val_metrics.multilabel_classification.

CPU-only correctness checks on synthetic crop features / labels:

- a perfectly-calibrated, perfectly-separated batch hits precision = recall =
  f1 = 1.0 and fires exactly one label per crop;
- a threshold above every confidence fires nothing (precision = recall = 0);
- crops sharing a caption collapse to one vocabulary column;
- the row-chunk size doesn't change the metrics.

The metric only reads ``scaler.logit_scale`` / ``scaler.logit_bias`` and the
``encode_text`` callable, so we stub both rather than spin up SigLIP2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from finetune.val_metrics import multilabel_classification  # noqa: E402


class _Scaler(nn.Module):
    """ContrastiveScaler-shaped stub: exposes logit_scale / logit_bias."""

    def __init__(self, scale: float = 10.0, bias: float | None = 0.0):
        super().__init__()
        self.logit_scale = torch.tensor(float(scale))
        self.logit_bias = None if bias is None else torch.tensor(float(bias))


def _onehot_encoder(vocab_size: int):
    """encode_text mapping the i-th distinct label to the i-th basis vector, so
    cosine(img_i, label_j) == 1 iff img is that label's one-hot and 0 otherwise.
    Relies on insertion-ordered vocab: label ``f"c{i}"`` -> column i."""
    def encode(texts):
        idx = [int(t[1:]) for t in texts]            # "c3" -> 3
        return torch.eye(vocab_size)[idx]
    return encode


class TestMultilabelClassification:
    def test_perfectly_separated_hits_one(self):
        """img one-hot == its label's text one-hot, big scale → every true pair
        has conf≈1 and every off pair conf≈0.5 (cos 0). Threshold 0.9 fires only
        the true pairs → precision = recall = f1 = 1, one pred per crop."""
        n = 6
        labels = [f"c{i}" for i in range(n)]
        img = torch.eye(n)
        out = multilabel_classification(
            img, labels, _Scaler(scale=20.0, bias=0.0), _onehot_encoder(n),
            thresholds=[0.9],
        )
        assert out["val/mlc_n"] == float(n)
        assert out["val/mlc_n_labels"] == float(n)
        assert out["val/mlc_precision@0.9"] == 1.0
        assert out["val/mlc_recall@0.9"] == 1.0
        assert out["val/mlc_f1@0.9"] == 1.0
        assert out["val/mlc_preds_per_img@0.9"] == 1.0
        assert out["val/mlc_pos_prob"] > 0.99

    def test_threshold_above_all_confidences_fires_nothing(self):
        """A threshold no confidence can reach → no predictions: precision,
        recall, f1 and preds/img all 0 (and precision degrades gracefully, no
        div-by-zero)."""
        n = 4
        labels = [f"c{i}" for i in range(n)]
        # scale 2 keeps the true-pair confidence at sigmoid(2)≈0.88 (off pairs
        # sigmoid(0)=0.5); a 0.99 threshold is above both, so nothing fires.
        out = multilabel_classification(
            torch.eye(n), labels, _Scaler(scale=2.0, bias=0.0), _onehot_encoder(n),
            thresholds=[0.99],
        )
        assert out["val/mlc_preds_per_img@0.99"] == 0.0
        assert out["val/mlc_precision@0.99"] == 0.0
        assert out["val/mlc_recall@0.99"] == 0.0
        assert out["val/mlc_f1@0.99"] == 0.0

    def test_shared_caption_collapses_to_one_column(self):
        """Two crops with the same caption share one vocab column; the vocab is
        the distinct-label count, not the crop count."""
        labels = ["c0", "c0", "c1"]
        img = torch.eye(2)[[0, 0, 1]]          # rows 0 and 1 identical (both c0)
        out = multilabel_classification(
            img, labels, _Scaler(scale=20.0, bias=0.0), _onehot_encoder(2),
            thresholds=[0.9],
        )
        assert out["val/mlc_n"] == 3.0
        assert out["val/mlc_n_labels"] == 2.0     # collapsed
        assert out["val/mlc_recall@0.9"] == 1.0   # each crop's true column fires

    def test_chunk_size_invariant(self):
        torch.manual_seed(0)
        n = 17
        labels = [f"c{i}" for i in range(n)]
        img = torch.eye(n) + 0.01 * torch.randn(n, n)
        kw = dict(
            labels=labels, scaler=_Scaler(scale=12.0, bias=-1.0),
            encode_text=_onehot_encoder(n), thresholds=[0.4, 0.6],
        )
        small = multilabel_classification(img, row_chunk=4, **kw)
        large = multilabel_classification(img, row_chunk=1024, **kw)
        assert small == large

    def test_empty_returns_empty(self):
        out = multilabel_classification(
            torch.empty(0, 4), [], _Scaler(), _onehot_encoder(1), thresholds=[0.5],
        )
        assert out == {}

    def test_bf16_region_features_with_fp32_text(self):
        """Region features pooled under a bf16 autocast must not clash with the
        fp32 text features encoded outside autocast (the GPU crash that took down
        the per_token owl runs). The metric forces fp32, so this just works."""
        n = 6
        labels = [f"c{i}" for i in range(n)]
        img = torch.eye(n).to(torch.bfloat16)        # bf16 region feats
        out = multilabel_classification(
            img, labels, _Scaler(scale=20.0, bias=0.0), _onehot_encoder(n),  # fp32 text
            thresholds=[0.9],
        )
        assert out["val/mlc_n"] == float(n)
        assert out["val/mlc_precision@0.9"] == 1.0
