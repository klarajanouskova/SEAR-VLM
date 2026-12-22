"""Tests for the FG-OVD fine-grained caption-ranking benchmark (CPU-only).

Covers the fragile pieces of the GT-box ranking task:
- benchmark JSON parsing (positive + per-object hard-negative captions resolved
  to strings, box normalisation, lazy masks, min_negatives filtering, track
  mapping, namespaced image ids);
- the COCO image-path resolver (split-prefixed file_name + coco_url fallback,
  spanning train2017 and val2017);
- the ranking metrics (pessimistic rank with ties, median_rank / rank@1 / map,
  macro-over-tracks aggregation);
- the runner end-to-end on a stub encoder (grouping by track, per-track + macro
  rows, one TaskResult per source);
- the per-object prediction sink wiring (joinable ids, positive-at-0 target,
  per-image candidates, the true rank in `extra`, one cell per track);
- config-validation wiring (fail-fast on the fg_ovd benchmark entry).

All fixtures are synthetic/tiny — no real dataset or model is touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.dense.config import validate_eval_config  # noqa: E402
from evaluation.dense.fg_ovd.loader import (  # noqa: E402
    TRACK_FILES,
    TRACK_ORDER,
    FgOvdInstance,
    load_fg_ovd,
    resolve_coco_image_path,
)
from evaluation.dense.fg_ovd.metrics import (  # noqa: E402
    FgOvdRankMeter,
    macro_over_tracks,
    rank_of_positive,
)
from evaluation.dense.fg_ovd.runner import encode_captions, task_fg_ovd_ranking  # noqa: E402
from evaluation.dense.predictions_sink import DenseBenchPredictions  # noqa: E402
from evaluation.dense.report import _lower_better  # noqa: E402
from evaluation.predictions import PredictionsStore  # noqa: E402


# --------------------------------------------------------------------------- #
# Ranking metrics
# --------------------------------------------------------------------------- #

def test_rank_of_positive_pessimistic_ties():
    # positive at index 0. Strictly best -> rank 1.
    assert rank_of_positive([0.9, 0.5, 0.1]) == 1
    # one negative beats it -> rank 2.
    assert rank_of_positive([0.4, 0.9, 0.1]) == 2
    # both negatives beat it -> rank 3.
    assert rank_of_positive([0.1, 0.9, 0.5]) == 3
    # a TIE counts against the positive (>=), matching FG-OVD ranks.py.
    assert rank_of_positive([0.5, 0.5, 0.1]) == 2
    # no negatives (edge) -> always rank 1.
    assert rank_of_positive([0.3]) == 1


def test_rank_of_positive_rejects_bad_shape():
    with pytest.raises(ValueError):
        rank_of_positive(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        rank_of_positive([])


def test_meter_compute():
    meter = FgOvdRankMeter()
    for rank, n in [(1, 3), (3, 3), (1, 2)]:
        meter.add(rank, n)
    m = meter.compute()
    # map = mean per-object retrieval AP = mean(1/rank).
    assert m["map"] == pytest.approx(np.mean([1.0, 1 / 3, 1.0]))
    assert m["rank@1"] == pytest.approx(2 / 3)
    assert m["median_rank"] == pytest.approx(1.0)
    assert m["mean_rank"] == pytest.approx(5 / 3)
    assert m["n_objects"] == 3
    assert m["neg_per_obj_mean"] == pytest.approx(8 / 3)


def test_meter_update_from_sims():
    meter = FgOvdRankMeter()
    assert meter.update_from_sims([0.4, 0.9, 0.1]) == 2  # rank returned
    assert meter.ranks == [2] and meter.n_neg == [2]     # 2 negatives recorded


def test_meter_empty_raises():
    with pytest.raises(ValueError, match="no objects"):
        FgOvdRankMeter().compute()
    with pytest.raises(ValueError, match=">= 1"):
        FgOvdRankMeter().add(0, 3)


def test_report_marks_rank_metrics_lower_better():
    # FG-OVD emits median_rank / mean_rank where rank 1 is perfect (lower is
    # better), so the multi-encoder report must highlight the *min* cell. The
    # higher-is-better keys rank@1 / map must stay max-highlighted — guard against
    # a naive bare "rank" substring that would wrongly flip rank@1.
    assert _lower_better("median_rank") is True
    assert _lower_better("mean_rank") is True
    assert _lower_better("rank@1") is False
    assert _lower_better("map") is False


def test_macro_over_tracks():
    per_track = {
        "hard": {"map": 0.4, "rank@1": 0.2, "median_rank": 3.0, "mean_rank": 3.0, "n_objects": 10.0},
        "easy": {"map": 0.8, "rank@1": 0.6, "median_rank": 1.0, "mean_rank": 1.5, "n_objects": 20.0},
    }
    macro = macro_over_tracks(per_track)
    assert macro["map"] == pytest.approx(0.6)          # unweighted mean over tracks
    assert macro["rank@1"] == pytest.approx(0.4)
    assert macro["median_rank"] == pytest.approx(2.0)
    assert macro["n_objects"] == 30.0                  # summed
    assert macro["n_tracks"] == 2.0


# --------------------------------------------------------------------------- #
# Synthetic FG-OVD benchmark tree + loader
# --------------------------------------------------------------------------- #

@pytest.fixture()
def fg_ovd_tree(tmp_path):
    """Tiny FG-OVD `color` track JSON + fake COCO image tree (val + train)."""
    coco_root = tmp_path / "COCO"
    (coco_root / "train2017").mkdir(parents=True)
    (coco_root / "val2017").mkdir(parents=True)
    Image.new("RGB", (64, 48), (10, 20, 30)).save(coco_root / "train2017" / "000000000010.jpg")
    Image.new("RGB", (32, 32), (40, 50, 60)).save(coco_root / "val2017" / "000000000011.jpg")

    root = tmp_path / "FG-OVD"
    (root / "benchmarks").mkdir(parents=True)
    data = {
        "images": [
            {"id": 10, "width": 64, "height": 48,
             "coco_url": "http://images.cocodataset.org/train2017/000000000010.jpg",
             "file_name": "train2017/000000000010.jpg"},
            {"id": 11, "width": 32, "height": 32,
             "coco_url": "http://images.cocodataset.org/val2017/000000000011.jpg",
             "file_name": "val2017/000000000011.jpg"},
        ],
        "categories": [
            {"id": 1, "name": "a red car", "instance_count": 1, "image_count": 1},
            {"id": 2, "name": "a blue car", "instance_count": 0, "image_count": 0},
            {"id": 3, "name": "a green car", "instance_count": 0, "image_count": 0},
            {"id": 4, "name": "a white dog", "instance_count": 1, "image_count": 1},
            {"id": 5, "name": "a black dog", "instance_count": 0, "image_count": 0},
        ],
        "annotations": [
            # image 10: a red car (2 negs) + a white dog (1 neg — below min if raised).
            {"id": 100, "image_id": 10, "category_id": 1, "neg_category_ids": [2, 3],
             "area": 192.0, "bbox": [8.0, 6.0, 16.0, 12.0],
             "segmentation": [[8.0, 6.0, 24.0, 6.0, 24.0, 18.0, 8.0, 18.0]]},
            {"id": 101, "image_id": 10, "category_id": 4, "neg_category_ids": [5],
             "area": 40.0, "bbox": [0.0, 0.0, 10.0, 8.0],
             "segmentation": [[0.0, 0.0, 10.0, 0.0, 10.0, 8.0, 0.0, 8.0]]},
            # image 11: a red car again (2 negs).
            {"id": 102, "image_id": 11, "category_id": 1, "neg_category_ids": [2, 3],
             "area": 64.0, "bbox": [4.0, 4.0, 8.0, 8.0],
             "segmentation": [[4.0, 4.0, 12.0, 4.0, 12.0, 12.0, 4.0, 12.0]]},
        ],
    }
    (root / "benchmarks" / "color.json").write_text(json.dumps(data))
    return root, coco_root


def test_load_fg_ovd_samples(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    samples, vocab = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0)
    assert [s.image_id for s in samples] == ["color:10", "color:11"]   # namespaced ids
    assert all(s.track == "color" for s in samples)
    s10 = samples[0]
    assert s10.image_path.endswith("train2017/000000000010.jpg")       # cross-split resolve
    assert samples[1].image_path.endswith("val2017/000000000011.jpg")
    car = s10.instances[0]
    assert car.label == "a red car"
    assert car.negatives == ["a blue car", "a green car"]              # resolved to strings
    assert car.box_xywh_norm == (8.0 / 64, 6.0 / 48, 16.0 / 64, 12.0 / 48)
    assert car.area == 192.0
    # vocab = sorted unique caption strings over all kept objects.
    assert vocab == sorted({"a red car", "a blue car", "a green car", "a white dog", "a black dog"})


def test_load_fg_ovd_min_negatives_filters(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    # min_negatives=2 drops the white-dog object (1 negative); image 10 keeps only the car.
    samples, _ = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0, min_negatives=2)
    s10 = next(s for s in samples if s.image_id == "color:10")
    assert [ins.label for ins in s10.instances] == ["a red car"]


def test_load_fg_ovd_lazy_mask(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    samples, _ = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0)
    m = samples[0].instances[0].mask
    assert m is not None and m.shape == (48, 64) and m.dtype == bool
    assert m[12, 16]                     # inside the 8..24 × 6..18 rectangle
    # load_masks=False -> no decode.
    samples2, _ = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0, load_masks=False)
    assert samples2[0].instances[0].mask is None


def test_load_fg_ovd_track_order_normalised(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    # Only `color` exists on disk; a two-track request needs both files, so build
    # a second (transparency) file and check the load order follows TRACK_ORDER.
    (root / "benchmarks" / "transparency.json").write_text(
        (root / "benchmarks" / "color.json").read_text())
    samples, _ = load_fg_ovd(root, coco_root, tracks=["transparency", "color"], limit=-1, seed=0)
    seen = list(dict.fromkeys(s.track for s in samples))
    assert seen == [t for t in TRACK_ORDER if t in {"color", "transparency"}]  # color before transparency


def test_load_fg_ovd_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_fg_ovd"):
        load_fg_ovd(tmp_path / "FG-OVD", tmp_path / "COCO", tracks=["hard"], limit=-1, seed=0)


def test_load_fg_ovd_unknown_track_raises(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    with pytest.raises(ValueError, match="unknown"):
        load_fg_ovd(root, coco_root, tracks=["nonsense"], limit=-1, seed=0)


# --------------------------------------------------------------------------- #
# Image-path resolver
# --------------------------------------------------------------------------- #

def test_resolver_prefers_file_name(fg_ovd_tree):
    _, coco_root = fg_ovd_tree
    p = resolve_coco_image_path("train2017/000000000010.jpg", "", coco_root)
    assert p == coco_root / "train2017" / "000000000010.jpg"


def test_resolver_coco_url_fallback(fg_ovd_tree):
    _, coco_root = fg_ovd_tree
    # bare file_name -> parse coco_url.
    p = resolve_coco_image_path(
        "000000000011.jpg", "http://images.cocodataset.org/val2017/000000000011.jpg", coco_root)
    assert p == coco_root / "val2017" / "000000000011.jpg"


def test_resolver_rejects_unknown_split(fg_ovd_tree):
    _, coco_root = fg_ovd_tree
    # A bare file_name with an unknown-split coco_url falls through to the split check.
    with pytest.raises(ValueError, match="unknown COCO split"):
        resolve_coco_image_path("x.jpg", "http://images.cocodataset.org/train2014/x.jpg", coco_root)


def test_resolver_unresolvable_raises(fg_ovd_tree):
    _, coco_root = fg_ovd_tree
    with pytest.raises(ValueError, match="Unresolvable"):
        resolve_coco_image_path("x.jpg", "", coco_root)


def test_resolver_missing_file_raises(fg_ovd_tree):
    _, coco_root = fg_ovd_tree
    with pytest.raises(FileNotFoundError, match="not on disk"):
        resolve_coco_image_path("val2017/000000009999.jpg", "", coco_root)


# --------------------------------------------------------------------------- #
# Text encoding
# --------------------------------------------------------------------------- #

class _StubTextEnc:
    def __init__(self, table):
        self.table = table
        self.seen = []

    def text_features(self, texts):
        self.seen.extend(texts)
        return torch.stack([self.table[t] for t in texts])


def test_encode_captions_applies_template_and_normalizes():
    tpl = "{}"
    enc = _StubTextEnc({"a red car": torch.tensor([3.0, 4.0]), "a blue car": torch.tensor([0.0, 2.0])})
    mat = encode_captions(enc, ["a red car", "a blue car"], template=tpl)
    assert mat.shape == (2, 2)
    assert torch.allclose(mat[0], torch.tensor([0.6, 0.8]))   # L2-normalized
    assert torch.allclose(mat[1], torch.tensor([0.0, 1.0]))
    assert enc.seen == ["a red car", "a blue car"]


def test_encode_captions_requires_placeholder():
    with pytest.raises(ValueError, match="placeholder"):
        encode_captions(_StubTextEnc({}), ["x"], template="no slot")


# --------------------------------------------------------------------------- #
# Runner end-to-end on a stub encoder
# --------------------------------------------------------------------------- #

class _StubEnc:
    """Deterministic encoder: region embeddings injected in region order; text
    embeddings + scores are cosine over a one-hot caption table.

    ``n_forward`` counts ``patch_tokens`` calls (the shared-trunk reuse under
    test); ``trunk_key`` is the opt-in sharing key — absent ⇒ keyed by ``name``
    ⇒ nothing shared, i.e. one forward per (encoder, image) as before.
    """

    device = torch.device("cpu")
    image_size = 16
    patch_size = 16
    grid_size = 1

    def __init__(self, region_embs, table, *, name="stub", trunk_key=None):
        self._region_embs = list(region_embs)
        self._i = 0
        self.table = table
        self.name = name
        self.n_forward = 0
        if trunk_key is not None:
            self.trunk_key = trunk_key

    def patch_tokens(self, pix):
        self.n_forward += 1
        return torch.zeros(1, 1, next(iter(self.table.values())).shape[-1])

    def region_pool(self, tokens, pad, mask, image_idx):
        r = pad.shape[0]
        out = torch.stack(self._region_embs[self._i : self._i + r])
        self._i += r
        return out

    def text_features(self, texts):
        return torch.stack([self.table[t] for t in texts])

    def score(self, img, txt):
        return F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T


class _StubCache:
    def transform(self, enc):
        return lambda image: torch.zeros(3, 16, 16)


def _onehot(i, d=8):
    v = torch.zeros(d)
    v[i] = 1.0
    return v


def test_runner_ranks_and_macro(fg_ovd_tree):
    root, coco_root = fg_ovd_tree
    samples, _ = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0)
    # One-hot caption table (distinct basis per caption).
    caps = ["a red car", "a blue car", "a green car", "a white dog", "a black dog"]
    table = {c: _onehot(i) for i, c in enumerate(caps)}
    # Objects processed in order: img10[car, dog], img11[car].
    # Inject region embeddings: car#1 correct (=positive), dog matches its single
    # negative (-> rank 2), car#2 correct -> ranks [1, 2, 1].
    region_embs = [
        table["a red car"],    # img10 obj0 (red car) -> rank 1
        table["a black dog"],  # img10 obj1 (white dog) matches its 1 negative -> rank 2
        table["a red car"],    # img11 obj0 (red car) -> rank 1
    ]
    enc = _StubEnc(region_embs, table)
    results = task_fg_ovd_ranking(
        [enc], samples, "FG-OVD (1 tracks)", [], cache=_StubCache(),
        sources=["box"], mask_threshold=0.25, template="{}", viz_examples=2,
    )
    assert len(results) == 1                      # one source
    res = results[0]
    assert res.task == "fg_ovd_ranking" and res.variant == "box"
    rows = res.metrics
    color = rows["stub · Color"]
    # ranks = [1, 2, 1] (dog matched its single negative "a black dog").
    assert color["rank@1"] == pytest.approx(2 / 3)
    assert color["median_rank"] == pytest.approx(1.0)
    assert color["map"] == pytest.approx(np.mean([1.0, 1 / 2, 1.0]))
    assert color["n_objects"] == 3
    # macro row present (single track -> equals the per-track values).
    macro = rows["stub · macro (1 tracks)"]
    assert macro["n_tracks"] == 1.0
    assert macro["map"] == pytest.approx(color["map"])


# --------------------------------------------------------------------------- #
# Runner: ONE ViT forward per (trunk, image), not per (encoder, image)
#
# The loop is track-outer → sample-outer → encoder-inner so that columns sharing a
# bit-identical frozen trunk share the forward that dominates GPU cost, at O(1)
# token residency (this task deliberately bypasses the FeatureCache). The price
# is that the track's caption bank is held per column — see the runner docstring.
# --------------------------------------------------------------------------- #

def _two_column_run(fg_ovd_tree, *, trunk_key=None, viz_examples=0):
    """Same fixture as `test_runner_ranks_and_macro`, run with TWO columns.

    Both columns get the identical injected embedding sequence, which is what a
    genuinely shared trunk implies: reusing one column's tokens for the other
    must reproduce the single-column rows exactly.
    """
    root, coco_root = fg_ovd_tree
    samples, _ = load_fg_ovd(root, coco_root, tracks=["color"], limit=-1, seed=0)
    table = {c: _onehot(i) for i, c in enumerate(_CAPS)}
    embs = [table["a red car"], table["a black dog"], table["a red car"]]
    encs = [_StubEnc(embs, table, name="a", trunk_key=trunk_key),
            _StubEnc(embs, table, name="b", trunk_key=trunk_key)]
    results = task_fg_ovd_ranking(
        encs, samples, "FG-OVD (1 tracks)", [], cache=_StubCache(),
        sources=["box"], mask_threshold=0.25, template="{}",
        viz_examples=viz_examples,
    )
    return encs, results, len(samples)


def test_fg_ovd_shared_trunk_runs_one_forward_per_image(fg_ovd_tree):
    encs, _, n_images = _two_column_run(fg_ovd_tree, trunk_key="siglip2_l384")
    assert n_images == 2
    assert [e.n_forward for e in encs] == [n_images, 0]
    assert sum(e.n_forward for e in encs) == n_images


def test_fg_ovd_distinct_trunks_still_get_their_own_forward(fg_ovd_tree):
    encs, _, n_images = _two_column_run(fg_ovd_tree, trunk_key=None)
    assert [e.n_forward for e in encs] == [n_images, n_images]
    assert sum(e.n_forward for e in encs) == 2 * n_images


def test_fg_ovd_trunk_sharing_does_not_move_any_metric(fg_ovd_tree):
    """Pure performance change: shared and un-shared runs publish the identical
    rows, equal to the values pinned before the loop was inverted."""
    _, shared, _ = _two_column_run(fg_ovd_tree, trunk_key="t")
    _, plain, _ = _two_column_run(fg_ovd_tree, trunk_key=None)
    assert shared[0].metrics == plain[0].metrics
    for col in ("a", "b"):
        row = shared[0].metrics[f"{col} · Color"]
        # ranks = [1, 2, 1] — the same numbers test_runner_ranks_and_macro pins
        # for the single-column encoder-outer run.
        assert row["rank@1"] == pytest.approx(2 / 3)
        assert row["median_rank"] == pytest.approx(1.0)
        assert row["mean_rank"] == pytest.approx(4 / 3)
        assert row["map"] == pytest.approx(np.mean([1.0, 1 / 2, 1.0]))
        assert row["n_objects"] == 3
        assert shared[0].metrics[f"{col} · macro (1 tracks)"]["map"] == pytest.approx(row["map"])


def test_fg_ovd_viz_records_survive_the_inversion(fg_ovd_tree):
    # viz gating is `s_i < viz_examples` over the FIRST track's samples, which the
    # inversion must not perturb: both columns still get a panel per image.
    _, results, _ = _two_column_run(fg_ovd_tree, trunk_key="t", viz_examples=2)
    items = results[0].viz
    assert [i.title for i in items] == ["color:10", "color:11"]
    for item in items:
        assert "<b>a</b>" in item.caption and "<b>b</b>" in item.caption


# --------------------------------------------------------------------------- #
# Per-object prediction sink (evaluation/dense/predictions_sink.py)
# --------------------------------------------------------------------------- #

_CAPS = ["a red car", "a blue car", "a green car", "a white dog", "a black dog"]


def _two_track_run(fg_ovd_tree, *, sink, topk=5):
    """Run the task over two identical tracks with a fixed embedding sequence.

    Objects are consumed in load order — color[car, dog, car] then
    transparency[car, dog, car] (TRACK_ORDER puts color first) — so the injected
    ranks are color [1, 2, 1] and transparency [3, 1, 1]: two tracks whose
    per-object ranks differ, which is what makes a merged cell detectable.
    """
    root, coco_root = fg_ovd_tree
    (root / "benchmarks" / "transparency.json").write_text(
        (root / "benchmarks" / "color.json").read_text())
    samples, _ = load_fg_ovd(
        root, coco_root, tracks=["color", "transparency"], limit=-1, seed=0)
    table = {c: _onehot(i) for i, c in enumerate(_CAPS)}
    region_embs = [
        table["a red car"], table["a black dog"], table["a red car"],    # color
        table["a blue car"], table["a white dog"], table["a red car"],   # transparency
    ]
    enc = _StubEnc(region_embs, table)

    def _open(task, encoder, **kw):
        # Mirrors evaluation.dense.runner._TaskCtx.open_predictions.
        kw.setdefault("dataset", "FG-OVD (2 tracks)")
        return sink.open(task=task, encoder=encoder, **kw)

    results = task_fg_ovd_ranking(
        [enc], samples, "FG-OVD (2 tracks)", [], cache=_StubCache(),
        sources=["box"], mask_threshold=0.25, template="{}", viz_examples=0,
        open_predictions=_open if sink is not None else None, predictions_topk=topk,
    )
    return results


def test_runner_records_per_object_predictions(fg_ovd_tree, tmp_path):
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=5, limit=-1, seed=0)
    _two_track_run(fg_ovd_tree, sink=sink)

    color = sink.open(task="fg_ovd_ranking", dataset="FG-OVD (2 tracks)",
                      encoder="stub", variant="box_color", vocab=None)
    transp = sink.open(task="fg_ovd_ranking", dataset="FG-OVD (2 tracks)",
                       encoder="stub", variant="box_transparency", vocab=None)
    # One cell per track — reopening returns the SAME list, and the two tracks
    # never share one (a merged cell would show 6 records in each).
    assert color is not transp
    assert len(color) == 3 and len(transp) == 3

    # id = "<track>:<coco image>#<object index>", joinable with the GT samples.
    assert [r.id for r in color] == ["color:10#0", "color:10#1", "color:11#0"]
    assert [r.id for r in transp] == [
        "transparency:10#0", "transparency:10#1", "transparency:11#0"]

    car = color[0]
    assert car.target == 0                       # positive is candidate index 0
    assert car.candidates == ["a red car", "a blue car", "a green car"]
    assert car.n_candidates == 3                 # full score space, not the top-k
    assert car.candidates[car.target] == "a red car"
    assert car.candidates[car.topk_idx[0]] == "a red car"   # stub scored it top-1
    assert car.extra["track"] == "color" and car.extra["source"] == "box"
    assert car.extra["n_negatives"] == 2
    # The dog object carries its own (shorter) candidate list — per-image vocab.
    assert color[1].candidates == ["a white dog", "a black dog"]
    assert color[1].extra["n_negatives"] == 1


def test_recorded_ranks_match_the_meter(fg_ovd_tree, tmp_path):
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=5, limit=-1, seed=0)
    results = _two_track_run(fg_ovd_tree, sink=sink)
    rows = results[0].metrics

    for track, display, expect in [("color", "Color", [1, 2, 1]),
                                   ("transparency", "Transparency", [3, 1, 1])]:
        recs = sink.open(task="fg_ovd_ranking", dataset="FG-OVD (2 tracks)",
                         encoder="stub", variant=f"box_{track}", vocab=None)
        ranks = [r.extra["rank"] for r in recs]
        assert ranks == expect
        # The stored ranks reproduce the published row exactly — the whole point
        # of persisting `rank` rather than re-deriving it from the top-k scores.
        row = rows[f"stub · {display}"]
        assert row["mean_rank"] == pytest.approx(np.mean(ranks))
        assert row["median_rank"] == pytest.approx(np.median(ranks))
        assert row["map"] == pytest.approx(np.mean([1 / r for r in ranks]))
        assert row["rank@1"] == pytest.approx(np.mean([r == 1 for r in ranks]))


def test_rank_survives_a_topk_shallower_than_the_rank(fg_ovd_tree, tmp_path):
    # topk=1 stores a single score per object, so rank 3 is unreachable from the
    # scores alone; extra["rank"] must still carry it.
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=1, limit=-1, seed=0)
    _two_track_run(fg_ovd_tree, sink=sink, topk=1)
    recs = sink.open(task="fg_ovd_ranking", dataset="FG-OVD (2 tracks)",
                     encoder="stub", variant="box_transparency", vocab=None)
    assert [len(r.topk_score) for r in recs] == [1, 1, 1]
    assert recs[0].extra["rank"] == 3


def test_predictions_roundtrip_through_the_store(fg_ovd_tree, tmp_path):
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=5, limit=-1, seed=0)
    _two_track_run(fg_ovd_tree, sink=sink)
    written = sink.flush()
    assert len(written) == 2                       # one store per track cell
    recs, meta = PredictionsStore(written[0].parent).load()
    assert meta.task == "fg_ovd_ranking" and meta.target_kind == "single"
    assert meta.vocab is None and meta.n_candidates == 0   # per-object candidates
    # Self-describing on disk: candidates + rank survive the JSON roundtrip, so
    # median_rank recomputes without the model.
    assert recs[0].candidates == ["a red car", "a blue car", "a green car"]
    assert np.median([r.extra["rank"] for r in recs]) == 1.0


def test_no_sink_records_nothing(fg_ovd_tree, tmp_path):
    sink = DenseBenchPredictions(tmp_path / "predictions", topk=5, limit=-1, seed=0)
    # The sink exists but is never handed to the task (open_predictions=None).
    results = _two_track_run(fg_ovd_tree, sink=None)
    assert results[0].metrics["stub · Color"]["n_objects"] == 3   # still scored
    assert sink.summary() == "predictions: nothing recorded"
    assert sink.flush() == []


# --------------------------------------------------------------------------- #
# Config validation wiring
# --------------------------------------------------------------------------- #

_FG_OVD_TASK_OK = {"sources": ["box", "mask"], "mask_threshold": 0.25, "template": "{}"}


def _cfg(bench):
    return OmegaConf.create({
        "benchmarks": [bench],
        "limit": -1,
        "seed": 0,
        "viz_examples": 0,
        "unsupported_readouts": "error",
        "encoders": {"base": [{"backbone": "siglip2_base", "label": "b"}], "finetuned": []},
    })


def _bench(tasks, tracks=("hard", "color"), min_negatives=1):
    return {"dataset": "fg_ovd", "tracks": list(tracks), "min_negatives": min_negatives, "tasks": tasks}


def test_fg_ovd_benchmark_entry_validates():
    validate_eval_config(_cfg(_bench({"fg_ovd_ranking": _FG_OVD_TASK_OK})))


def test_fg_ovd_requires_tracks_and_min_negatives():
    bench = _bench({"fg_ovd_ranking": _FG_OVD_TASK_OK})
    del bench["min_negatives"]
    with pytest.raises(ValueError, match="missing dataset key.*min_negatives"):
        validate_eval_config(_cfg(bench))


def test_fg_ovd_rejects_generic_region_recognition():
    with pytest.raises(ValueError, match="not supported on 'fg_ovd'"):
        validate_eval_config(_cfg(_bench({"region_recognition": {"source": "mask", "mask_threshold": 0.25}})))


def test_fg_ovd_task_missing_option_raises():
    opts = {k: v for k, v in _FG_OVD_TASK_OK.items() if k != "template"}
    with pytest.raises(ValueError, match="missing option.*template"):
        validate_eval_config(_cfg(_bench({"fg_ovd_ranking": opts})))


def test_fg_ovd_task_unknown_option_raises():
    with pytest.raises(ValueError, match="unknown option"):
        validate_eval_config(_cfg(_bench({"fg_ovd_ranking": {**_FG_OVD_TASK_OK, "top_k": 5}})))


def test_track_files_cover_eight():
    assert len(TRACK_FILES) == 8 and len(TRACK_ORDER) == 8
