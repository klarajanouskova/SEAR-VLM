"""Protocol-level tests on a synthetic encoder (pure CPU, no model downloads).

A planted patch-token layout (left half of the grid embeds class A, right half
class B) must give perfect retrieval (Protocol B) and perfect mIoU (Protocol C).
Protocol A's SAM-independent pieces (proposal bags, fusion, RLE cache round-
trip, global-patch filter) are tested directly; the SAM2 forward itself is a
GPU concern exercised by the full benchmark run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from evaluation.dense.ovseg import regions as regions_mod
from evaluation.dense.ovseg.data import SegSample
from evaluation.dense.ovseg.miou import ConfusionAccumulator
from evaluation.dense.ovseg.regions import (
    AmgParams,
    Proposal,
    _fuse_masks,
    _global_patch_filter,
    _load_proposals,
    _proposal_bags,
    _save_proposals,
    task_ovseg_regions,
)
from evaluation.dense.ovseg.retrieval import task_seg_gtmask_retrieval
from evaluation.dense.ovseg.patchtext import task_patchtext_seg
from evaluation.dense.ovseg.vocab import PROMPT_TEMPLATE, load_vocab
from evaluation.dense.predictions_sink import (
    DenseBenchPredictions,
    confusion_from_records,
    load_seg_confusion,
)

GRID = 4
DIM = 171  # one basis dim per COCO-Stuff-171 class
CLS_A, CLS_B = 4, 11


class FakeEncoder:
    """Duck-typed dense-benchmark encoder with planted class-basis tokens."""

    name = "fake"
    device = torch.device("cpu")
    image_size = 64
    patch_size = 16
    grid_size = GRID

    def __init__(self):
        self.vocab = load_vocab("cocostuff")
        tok = torch.zeros(GRID, GRID, DIM)
        tok[:, : GRID // 2, CLS_A] = 1.0
        tok[:, GRID // 2 :, CLS_B] = 1.0
        self._tokens = tok.reshape(1, GRID * GRID, DIM)

    def patch_tokens(self, pixel_values):
        return self._tokens

    def dense_patch_features(self, patch_tokens):
        return patch_tokens[0]

    def region_pool(self, patch_tokens, pad, mask, image_idx):
        pooled = []
        for row, m in zip(pad, mask):
            pooled.append(patch_tokens[0][row[m]].mean(dim=0))
        return torch.stack(pooled)

    def text_features(self, texts):
        prompt_to_cls = {
            PROMPT_TEMPLATE.format(w): i
            for w, i in zip(self.vocab.query_words, self.vocab.query_idx)
        }
        out = torch.zeros(len(texts), DIM)
        for r, t in enumerate(texts):
            out[r, prompt_to_cls[t]] = 1.0
        return out

    def score(self, img, txt):
        return img @ txt.T


class FakeCache:
    """FeatureCache stand-in: no transforms, no PIL decode beyond one image."""

    def __init__(self):
        self._img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))

    def image(self, sample):
        return self._img

    def tokens(self, encoder, sample):
        return encoder.patch_tokens(None)

    def transform(self, encoder):
        # Only the sliding-window path calls this; FakeEncoder ignores pixel
        # values entirely (planted tokens), so the tensor just has to be shaped.
        return lambda image: torch.zeros(3, encoder.image_size, encoder.image_size)


def _sample() -> SegSample:
    lbl = np.full((64, 64), 255, dtype=np.int32)
    lbl[:, :32] = CLS_A
    lbl[:, 32:] = CLS_B
    return SegSample("cocostuff/synthetic", Path("/nonexistent.jpg"), "cocostuff", lambda: lbl)


def _sample_with_ignore(image_id: str = "cocostuff/ignored") -> SegSample:
    """Same planted layout with a 255 band — the persistence tests need the
    ignore-drop path exercised, since dropped pixels must be absent from BOTH
    the accumulator and the stored rows for the round-trip to hold."""
    lbl = np.full((64, 64), 255, dtype=np.int32)
    lbl[:16, :32] = CLS_A
    lbl[:16, 32:] = CLS_B
    lbl[32:, :32] = CLS_B  # a genuine error region for the argmax readout
    return SegSample(image_id, Path("/nonexistent.jpg"), "cocostuff", lambda: lbl)


def test_protocol_b_perfect_retrieval():
    res = task_seg_gtmask_retrieval(
        [FakeEncoder()], [_sample()], "COCO-Stuff-171 (val)",
        cache=FakeCache(), mask_threshold=0.25, viz_examples=0,
    )
    m = res.metrics["fake"]
    assert m["top1"] == m["top5"] == m["top10"] == 1.0
    assert m["n_regions"] == 2
    assert res.task == "seg_gtmask_retrieval"


def test_protocol_c_perfect_miou():
    res = task_patchtext_seg(
        [FakeEncoder()], [_sample()], "COCO-Stuff-171 (val)",
        cache=FakeCache(), sliding_window=False, prob_thd=0.0, viz_examples=0,
    )
    m = res.metrics["fake"]
    assert m["mIoU"] == pytest.approx(1.0)
    assert m["aAcc"] == pytest.approx(1.0)
    assert res.variant == "single"


# --------------------------------------------------------------------------- #
# Protocol A pieces (SAM-independent)
# --------------------------------------------------------------------------- #

def _proposal(cols: slice) -> Proposal:
    m = np.zeros((64, 64), dtype=bool)
    m[:, cols] = True
    return Proposal(mask=m, pred_iou=0.9, stability=0.95)


def test_proposal_bags_mask_vs_box():
    ring = np.zeros((64, 64), dtype=bool)
    ring[0:64, 0:8] = True   # left column band
    ring[0:8, 0:64] = True   # top row band  -> L-shape
    props = [Proposal(mask=ring, pred_iou=0.9, stability=0.9)]
    bags_mask, kept = _proposal_bags(props, GRID, GRID, conditioning="mask",
                                     mask_threshold=0.4)
    assert kept == props
    assert bags_mask[0] == [0, 1, 2, 3, 4, 8, 12]     # L-shape patches only
    bags_box, _ = _proposal_bags(props, GRID, GRID, conditioning="box",
                                 mask_threshold=0.4)
    assert bags_box[0] == list(range(16))             # bbox spans everything


def test_proposal_bags_drops_empty():
    empty = Proposal(mask=np.zeros((64, 64), dtype=bool), pred_iou=0.5, stability=0.5)
    bags, kept = _proposal_bags([empty, _proposal(slice(0, 32))], GRID, GRID,
                                conditioning="mask", mask_threshold=0.0)
    assert len(bags) == len(kept) == 1


def test_proposal_bags_unknown_conditioning():
    with pytest.raises(ValueError, match="unknown conditioning"):
        _proposal_bags([_proposal(slice(0, 8))], GRID, GRID,
                       conditioning="ellipse", mask_threshold=0.0)


def test_fuse_masks_merges_duplicates():
    a = torch.zeros(3, 8, 8, dtype=torch.bool)
    a[0, :, :4] = True
    a[1, :, :4] = True; a[1, 0, 4] = True   # near-duplicate of 0
    a[2, :, 6:] = True                       # distinct
    fused, seeds = _fuse_masks(a, torch.tensor([0.9, 0.8, 0.7]), thr=0.8)
    assert fused.shape[0] == 2
    assert seeds.tolist()[0] == 0            # highest-scoring seed first
    assert bool(fused[0, 0, 4])              # union kept the extra pixel


def test_proposal_cache_roundtrip(tmp_path):
    props = [_proposal(slice(0, 16)), _proposal(slice(16, 48))]
    path = tmp_path / "img.npz"
    _save_proposals(path, props)
    loaded = _load_proposals(path)
    assert len(loaded) == 2
    for orig, back in zip(props, loaded):
        assert (orig.mask == back.mask).all()
        assert back.pred_iou == pytest.approx(orig.pred_iou)


def test_amg_params_cache_key_tracks_params():
    a, b = AmgParams(), AmgParams(points_per_side=36)
    assert a.cache_key() != b.cache_key()
    assert a.cache_key().startswith("sam2.1-hiera-large-")


def test_global_patch_filter_removes_sink_patch():
    # Two 8-patch regions of locally-similar tokens + one "global" patch that
    # is equally similar to EVERYTHING (attention-sink signature) sitting in
    # bag 0. Its within-region minus across-region similarity difference is
    # (1 - cos)/9 ≈ 0.047 < the pinned 0.07 threshold, while genuine members
    # score ≈ 0.95 — the filter must drop exactly the sink.
    d = 3
    tokens = torch.zeros(1, 17, d)
    tokens[0, 0:8, 0] = 1.0                         # region A patches (e0)
    tokens[0, 8:16, 1] = 1.0                        # region B patches (e1)
    tokens[0, 16] = 1.0                             # sink: similar to all
    bags = [list(range(8)) + [16], list(range(8, 16))]
    out = _global_patch_filter(tokens, bags, threshold=0.07)
    assert out[0] == list(range(8))                 # sink removed from bag 0
    assert out[1] == list(range(8, 16))


# --------------------------------------------------------------------------- #
# Per-image prediction persistence (evaluation.dense.predictions_sink)
# --------------------------------------------------------------------------- #

DATASET_LABEL = "COCO-Stuff-171 (val)"


def _sink(tmp_path):
    """A sink + the ``_TaskCtx.open_predictions``-shaped forwarder the runners
    are handed (defaults the dataset keys exactly as the real ctx does)."""
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=5, limit=0, seed=0)

    def open_predictions(task, encoder, **kw):
        kw.setdefault("dataset", DATASET_LABEL)
        kw.setdefault("dataset_key", "cocostuff")
        return sink.open(task=task, encoder=encoder, **kw)

    return sink, open_predictions


def _recompute(records, num_classes) -> dict[str, float]:
    """Metrics rebuilt from stored rows alone — the offline-recompute path."""
    accum = ConfusionAccumulator(num_classes)
    accum.cm = confusion_from_records(records, num_classes)
    return accum.compute()


def _run_regions(monkeypatch, samples, props, *, open_predictions, tmp_path,
                 conditioning="mask"):
    """Protocol A on synthetic proposals — SAM's forward is a GPU concern, so the
    generator's cached-proposal entry point is stubbed out entirely."""
    monkeypatch.setattr(regions_mod.SamProposalGenerator, "proposals",
                        lambda self, image_id, image: props)
    return task_ovseg_regions(
        [FakeEncoder()], samples, DATASET_LABEL, cache=FakeCache(), sam={},
        sam_cache_root=tmp_path / "sam", device=torch.device("cpu"),
        conditioning=conditioning, mask_threshold=0.0, viz_examples=0,
        open_predictions=open_predictions,
    )


def test_no_sink_records_nothing(tmp_path, monkeypatch):
    """Default (``open_predictions=None``) must stay a pure no-op on all three."""
    sink, _ = _sink(tmp_path)
    samples = [_sample_with_ignore()]
    task_seg_gtmask_retrieval([FakeEncoder()], samples, DATASET_LABEL,
                              cache=FakeCache(), mask_threshold=0.0, viz_examples=0)
    task_patchtext_seg([FakeEncoder()], samples, DATASET_LABEL, cache=FakeCache(),
                       sliding_window=False, prob_thd=0.0, viz_examples=0)
    _run_regions(monkeypatch, samples, [_proposal(slice(0, 32))],
                 open_predictions=None, tmp_path=tmp_path)
    assert sink._cells == {}
    assert sink.summary() == "predictions: nothing recorded"
    assert sink.flush() == []


def test_protocol_b_records_one_per_gt_mask(tmp_path):
    sink, open_predictions = _sink(tmp_path)
    samples = [_sample_with_ignore("img0"), _sample_with_ignore("img1")]
    task_seg_gtmask_retrieval(
        [FakeEncoder()], samples, DATASET_LABEL, cache=FakeCache(),
        mask_threshold=0.0, viz_examples=0, open_predictions=open_predictions,
        predictions_topk=3,
    )
    assert list(sink._cells) == [
        ("seg_gtmask_retrieval", DATASET_LABEL, "default", "fake")]
    recs = sink._cells[("seg_gtmask_retrieval", DATASET_LABEL, "default", "fake")].records
    assert [r.id for r in recs] == ["img0#0", "img0#1", "img1#0", "img1#1"]
    # target = the mask's GT class; scores span the full vocabulary.
    assert [r.target for r in recs] == [CLS_A, CLS_B, CLS_A, CLS_B]
    assert all(r.n_candidates == DIM for r in recs)
    assert all(len(r.topk_idx) == 3 for r in recs)        # honoured predictions_topk
    # rank rides along because top-10 is not recoverable from a 3-wide top-k.
    assert all(1 <= r.extra["rank"] <= DIM for r in recs)


def test_protocol_c_confusion_roundtrip(tmp_path):
    """THE seg property: summing the stored per-image rows reproduces the run's
    confusion matrix, so mIoU/mAcc/aAcc recompute bit-exact offline."""
    sink, open_predictions = _sink(tmp_path)
    samples = [_sample_with_ignore("img0"), _sample_with_ignore("img1"), _sample()]
    res = task_patchtext_seg(
        [FakeEncoder()], samples, DATASET_LABEL, cache=FakeCache(),
        sliding_window=False, prob_thd=0.0, viz_examples=0,
        open_predictions=open_predictions,
    )
    key = ("patchtext_seg", DATASET_LABEL, "single", "fake")
    assert res.variant == "single" and list(sink._cells) == [key]
    recs = sink._cells[key].records
    assert [r["id"] for r in recs] == ["img0", "img1", "cocostuff/synthetic"]
    # Ignore pixels are dropped identically on both sides.
    assert recs[0]["n_pixels"] == int((samples[0].label_map() != 255).sum())

    rebuilt = _recompute(recs, load_vocab("cocostuff").num_classes)
    for k, v in rebuilt.items():
        assert res.metrics["fake"][k] == pytest.approx(v)
    # A non-trivial matrix, otherwise the round-trip proves nothing.
    assert res.metrics["fake"]["mIoU"] < 1.0


def test_protocol_c_variant_separates_window_from_single(tmp_path):
    sink, open_predictions = _sink(tmp_path)
    for sliding in (False, True):
        task_patchtext_seg(
            [FakeEncoder()], [_sample()], DATASET_LABEL, cache=FakeCache(),
            sliding_window=sliding, prob_thd=0.0, viz_examples=0,
            open_predictions=open_predictions,
        )
    assert sorted(k[2] for k in sink._cells) == ["single", "window"]


def test_protocol_a_confusion_roundtrip_and_proposal_extra(tmp_path, monkeypatch):
    sink, open_predictions = _sink(tmp_path)
    samples = [_sample_with_ignore("img0"), _sample_with_ignore("img1")]
    # One usable proposal (left half) + one that vanishes at grid resolution, so
    # the dropped-region bookkeeping and the "-1 = no prediction" row both fire.
    props = [_proposal(slice(0, 32)),
             Proposal(mask=np.zeros((64, 64), dtype=bool), pred_iou=0.5, stability=0.5)]
    res = _run_regions(monkeypatch, samples, props, open_predictions=open_predictions,
                       tmp_path=tmp_path)
    key = ("ovseg_regions", DATASET_LABEL, "mask", "fake")
    assert res.variant == "mask" and list(sink._cells) == [key]
    recs = sink._cells[key].records
    assert [r["id"] for r in recs] == ["img0", "img1"]
    assert all(r["extra"] == {"n_proposals": 2, "n_dropped": 1} for r in recs)
    # Their means are exactly the aggregate row this task already reports.
    assert res.metrics["fake"]["proposals_per_image"] == pytest.approx(2.0)
    assert res.metrics["fake"]["dropped_regions_per_image"] == pytest.approx(1.0)

    ncls = load_vocab("cocostuff").num_classes
    cm = confusion_from_records(recs, ncls)
    assert cm[ncls].sum() > 0  # uncovered pixels landed in the "no prediction" row
    for k, v in _recompute(recs, ncls).items():
        assert res.metrics["fake"][k] == pytest.approx(v)


def test_protocol_a_box_and_mask_conditioning_are_separate_cells(tmp_path, monkeypatch):
    sink, open_predictions = _sink(tmp_path)
    for cond in ("mask", "box"):
        _run_regions(monkeypatch, [_sample_with_ignore()], [_proposal(slice(0, 32))],
                     open_predictions=open_predictions, tmp_path=tmp_path,
                     conditioning=cond)
    assert sorted(k[2] for k in sink._cells) == ["box", "mask"]


def test_seg_cells_flush_and_reload(tmp_path):
    """Written store must reload to the same rows (the offline entry point)."""
    sink, open_predictions = _sink(tmp_path)
    res = task_patchtext_seg(
        [FakeEncoder()], [_sample_with_ignore()], DATASET_LABEL, cache=FakeCache(),
        sliding_window=False, prob_thd=0.0, viz_examples=0,
        open_predictions=open_predictions,
    )
    written = sink.flush()
    assert [p.name for p in written] == ["per_image_confusion.jsonl"]
    records, meta = load_seg_confusion(written[0].parent)
    assert meta["record_kind"] == "seg_confusion" and meta["task"] == "patchtext_seg"
    ncls = load_vocab("cocostuff").num_classes
    for k, v in _recompute(records, ncls).items():
        assert res.metrics["fake"][k] == pytest.approx(v)
