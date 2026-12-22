"""Unit tests for the shared eval helpers.

CPU-only correctness checks for:

- ``gathered_accuracy``: top-1 / top-5 on a synthetic classifier (one
  process — no DDP gather to verify, just the counting).
- ``inbatch_retrieval`` with the world-size-1 path: diagonal-positives
  retrieval on a synthetic similarity matrix; perfectly-aligned
  features hit 100 %, fully-misaligned features hit 0 %.
- ``collate_classify_ow``: extracts ``meta["annotation"].label`` into
  ``text_labels``, raises clearly when the annotation is missing.

The full DDP path is exercised by the GPU smoke harnesses; here we just
verify the metric maths.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Stub Accelerator (single-process; gather/reduce are no-ops)
# ---------------------------------------------------------------------------

@dataclass
class _StubAccelerator:
    """Minimal Accelerator stand-in covering everything the helpers touch
    when world_size == 1. We deliberately don't pull in the real
    ``accelerate.Accelerator`` so these tests stay fast and CUDA-free."""

    device: torch.device = torch.device("cpu")
    num_processes: int = 1

    def gather_for_metrics(self, tensors):
        # Single-process: pass through.
        return tensors

    def gather(self, tensor):
        return tensor

    def reduce(self, tensor, reduction="sum"):
        return tensor


# ---------------------------------------------------------------------------
# gathered_accuracy
# ---------------------------------------------------------------------------

class _IdentityFeatures(nn.Module):
    """Returns the input as features (so head can see them directly)."""

    def forward(self, x):
        return x


class TestGatheredAccuracy:
    def test_top1_on_perfectly_separable_inputs(self):
        """A diagonal-eye logit matrix → top-1 = 1.0."""
        from finetune.evaluator import gathered_accuracy

        # 8 samples, 8 classes. Each sample's features are a one-hot at its
        # own label, and the "head" is an identity linear (eye weights) so
        # logits are also one-hot at the correct class.
        n = 8
        labels = torch.arange(n)
        features = F.one_hot(labels, num_classes=n).float()
        loader = [{"pixel_values": features, "label": labels}]

        head = nn.Linear(n, n, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(n))

        result = gathered_accuracy(_IdentityFeatures(), head, loader, _StubAccelerator())
        assert result.top1 == 1.0
        assert result.top5 == 1.0
        assert result.n == n

    def test_top5_includes_correct_label_in_topk(self):
        """Head produces logits where the correct label is rank 4
        (just inside top-5 but not top-1)."""
        from finetune.evaluator import gathered_accuracy

        n_samples = 4
        n_classes = 10
        labels = torch.tensor([0, 1, 2, 3])
        features = torch.zeros(n_samples, n_classes)
        # For each sample, place 4 distractors > correct label > rest.
        for i in range(n_samples):
            correct = labels[i].item()
            features[i, correct] = 1.0
            # 4 classes get a higher score than the correct one.
            distractors = [c for c in range(n_classes) if c != correct][:4]
            for j, d in enumerate(distractors):
                features[i, d] = 1.0 + 0.1 * (4 - j)
        loader = [{"pixel_values": features, "label": labels}]

        head = nn.Linear(n_classes, n_classes, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(n_classes))

        result = gathered_accuracy(_IdentityFeatures(), head, loader, _StubAccelerator())
        # Correct label sits at rank 4 (0-indexed) → not in top-1, in top-5.
        assert result.top1 == 0.0
        assert result.top5 == 1.0


# ---------------------------------------------------------------------------
# inbatch_retrieval
# ---------------------------------------------------------------------------

class _StubScaler(nn.Module):
    """Cosine-similarity scaler matching ContrastiveScaler's interface."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, img, txt):
        img = F.normalize(img, dim=-1)
        txt = F.normalize(txt, dim=-1)
        return self.scale * (img @ txt.T)


class _StubLossOnLogits(nn.Module):
    """Returns a scalar derivable from logits so the helper has something
    to record — value isn't asserted on, just finiteness."""

    def forward(self, logits, text_keys=None):
        return logits.mean()


class TestInBatchRetrieval:
    def test_perfectly_aligned_features_get_100pct(self):
        """When img[i] == txt[i] (orthonormal), every retrieval is
        diagonal → all top-k metrics = 1.0."""
        from finetune.evaluator import inbatch_retrieval

        n = 16
        # d == n so torch.eye(n) gives n orthonormal rows (the identity matrix).
        # Each sample's "features" are a unique one-hot vector → cosine
        # similarity matrix is exactly the identity → every diagonal wins.
        feats = torch.eye(n)

        batches = [
            {"img": feats[:8], "txt": feats[:8]},
            {"img": feats[8:], "txt": feats[8:]},
        ]
        loader = batches

        def encode_image(b): return b["img"]
        def encode_text(b): return b["txt"]

        out = inbatch_retrieval(
            encode_image, encode_text,
            scaler=_StubScaler(scale=100.0),  # any positive scale works
            loss_fn=_StubLossOnLogits(),
            dataloader=loader,
            accelerator=_StubAccelerator(),
            chunk_size=4,
        )
        assert out["val/i2t_top1"] == 1.0
        assert out["val/i2t_top5"] == 1.0
        assert out["val/t2i_top1"] == 1.0
        assert out["val/n"] == float(n)

    def test_fully_misaligned_features_get_zero(self):
        """Every image's true match is at a fixed wrong offset → top-1 = 0."""
        from finetune.evaluator import inbatch_retrieval

        n = 8
        d = n
        feats = F.normalize(torch.eye(n, d), dim=-1)
        img_feats = feats
        # Shift text features by one: img[i] pairs with txt[i+1 mod n] not txt[i].
        txt_feats = torch.roll(feats, shifts=1, dims=0)

        loader = [{"img": img_feats, "txt": txt_feats}]

        def encode_image(b): return b["img"]
        def encode_text(b): return b["txt"]

        out = inbatch_retrieval(
            encode_image, encode_text,
            scaler=_StubScaler(scale=100.0),
            loss_fn=_StubLossOnLogits(),
            dataloader=loader,
            accelerator=_StubAccelerator(),
            chunk_size=4,
        )
        # Best match for img[i] is txt[i+1], never txt[i] → top-1 = 0.
        assert out["val/i2t_top1"] == 0.0
        # txt[i] matches img[i-1], not img[i] → t2i top-1 = 0.
        assert out["val/t2i_top1"] == 0.0

    def test_chunking_invariant_to_chunk_size(self):
        """Same features → identical metrics regardless of chunk_size."""
        from finetune.evaluator import inbatch_retrieval

        torch.manual_seed(0)
        n = 32
        d = 16
        img = torch.randn(n, d)
        txt = img + 0.1 * torch.randn(n, d)   # noisy positive pairs

        loader = [{"img": img[:16], "txt": txt[:16]},
                  {"img": img[16:], "txt": txt[16:]}]

        def encode_image(b): return b["img"]
        def encode_text(b): return b["txt"]

        kwargs = dict(
            encode_image=encode_image, encode_text=encode_text,
            scaler=_StubScaler(scale=10.0), loss_fn=_StubLossOnLogits(),
            dataloader=loader, accelerator=_StubAccelerator(),
        )
        small = inbatch_retrieval(chunk_size=4, **kwargs)
        large = inbatch_retrieval(chunk_size=1024, **kwargs)
        assert small["val/i2t_top1"] == large["val/i2t_top1"]
        assert small["val/i2t_top5"] == large["val/i2t_top5"]
        assert small["val/t2i_top1"] == large["val/t2i_top1"]

    def test_val_loss_is_finite(self):
        from finetune.evaluator import inbatch_retrieval

        n = 8
        feats = F.normalize(torch.randn(n, 4), dim=-1)
        loader = [{"img": feats, "txt": feats}]

        out = inbatch_retrieval(
            encode_image=lambda b: b["img"],
            encode_text=lambda b: b["txt"],
            scaler=_StubScaler(),
            loss_fn=_StubLossOnLogits(),
            dataloader=loader,
            accelerator=_StubAccelerator(),
        )
        assert torch.isfinite(torch.tensor(out["val/loss"]))

    def test_return_features_matches_metrics_and_captures_local_img_labels(self):
        """return_features must not change the metrics, and must hand back the
        rank-local raw image features + labels (in loader order) so the hier
        probe can score them without re-encoding the crops (R3)."""
        from finetune.evaluator import inbatch_retrieval

        torch.manual_seed(0)
        img = torch.randn(20, 8)
        txt = img + 0.1 * torch.randn(20, 8)
        labels = [f"lab{i}" for i in range(20)]
        loader = [
            {"img": img[:12], "txt": txt[:12], "lab": labels[:12]},
            {"img": img[12:], "txt": txt[12:], "lab": labels[12:]},
        ]
        kwargs = dict(
            encode_image=lambda b: b["img"], encode_text=lambda b: b["txt"],
            scaler=_StubScaler(scale=10.0), loss_fn=_StubLossOnLogits(),
            dataloader=loader, accelerator=_StubAccelerator(),
        )
        plain = inbatch_retrieval(**kwargs)
        metrics, img_local, got_labels = inbatch_retrieval(
            label_fn=lambda b: b["lab"], return_features=True, **kwargs
        )
        assert metrics == plain                       # refactor leaves metrics intact
        assert got_labels == labels                   # collected in loader order
        # Returned features are the exact (concatenated, undivided) encode_image
        # outputs — what a fresh adapter(pixel_values) pass would produce.
        assert torch.equal(img_local, img)


# ---------------------------------------------------------------------------
# collate_classify_ow
# ---------------------------------------------------------------------------

class _StubAnn:
    """ClassifyOwAnnotation stand-in — same label-attr shape."""

    __slots__ = ("label",)

    def __init__(self, label: str):
        self.label = label


class TestCollateClassifyOw:
    def test_extracts_text_labels_from_annotation(self):
        from finetune.tasks.inbatch_contrastive import collate_classify_ow

        batch = [
            (torch.randn(3, 4, 4), 0, {"annotation": _StubAnn("a red apple")}),
            (torch.randn(3, 4, 4), 7, {"annotation": _StubAnn("a wooden chair")}),
        ]
        out = collate_classify_ow(batch)
        assert out["text_labels"] == ["a red apple", "a wooden chair"]
        assert out["pixel_values"].shape == (2, 3, 4, 4)

    def test_drops_integer_label(self):
        """The classify_ow path doesn't use the int label — the collate must
        not surface it as a 'label' key (which would collide with the
        classification collate's contract)."""
        from finetune.tasks.inbatch_contrastive import collate_classify_ow

        batch = [(torch.randn(3, 2, 2), 42, {"annotation": _StubAnn("x")})]
        out = collate_classify_ow(batch)
        assert "label" not in out

    def test_missing_annotation_raises(self):
        from finetune.tasks.inbatch_contrastive import collate_classify_ow

        batch = [
            (torch.randn(3, 2, 2), 0, {"annotation": _StubAnn("ok")}),
            (torch.randn(3, 2, 2), 1, {"annotation": None}),
        ]
        with pytest.raises(ValueError, match="only_annotated=true"):
            collate_classify_ow(batch)

    def test_non_dict_meta_raises(self):
        from finetune.tasks.inbatch_contrastive import collate_classify_ow

        batch = [(torch.randn(3, 2, 2), 0, None)]
        with pytest.raises(ValueError, match="only_annotated=true"):
            collate_classify_ow(batch)
