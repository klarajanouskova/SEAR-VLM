"""Referring-expression benchmark units: parsers, resolvers, loaders, metrics.

Pure CPU, synthetic fixtures — no model, no real dataset. Covers the
parity-critical pieces: the refs-pickle/instances
parsing (no ``refer`` lib), the 2014→2017 image resolver, the ReCLIP dets
format, PhraseCut polygon rasterization, the REC / MaskInversion metric math
(mIoU vs oIoU), the tiny-box patch-bag fallback, and the registry wiring.

Run::

    python -m pytest tests/test_refexp.py -q
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.dense.cache import FeatureCache  # noqa: E402
from evaluation.dense.refexp import phrasecut_parser, refer_parser  # noqa: E402
from evaluation.dense.refexp.metrics import MaskClsMeter, RecMeter, box_iou_xywh  # noqa: E402
from evaluation.dense.refexp.samples_refexp import (  # noqa: E402
    load_phrasecut_dataset,
    load_refexp_dataset,
)


# --------------------------------------------------------------------------- #
# Fixtures: a miniature RefCOCO variant + PhraseCut split on tmp_path
# --------------------------------------------------------------------------- #

@pytest.fixture()
def refcoco_root(tmp_path: Path) -> Path:
    """``<root>/RefCOCO/refcoco`` with 2 images, 3 anns, 2 val refs (+dets)."""
    ds = tmp_path / "RefCOCO" / "refcoco"
    ds.mkdir(parents=True)
    instances = {
        "images": [
            {"id": 1, "width": 100, "height": 80, "file_name": "COCO_train2014_000000000001.jpg"},
            {"id": 2, "width": 60, "height": 60, "file_name": "COCO_train2014_000000000002.jpg"},
        ],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "bbox": [10, 10, 30, 20], "segmentation": [[10, 10, 40, 10, 40, 30, 10, 30]]},
            {"id": 12, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "bbox": [60, 40, 20, 20], "segmentation": [[60, 40, 80, 40, 80, 60, 60, 60]]},
            {"id": 21, "image_id": 2, "category_id": 2, "iscrowd": 0,
             "bbox": [0, 0, 30, 30], "segmentation": [[0, 0, 30, 0, 30, 30, 0, 30]]},
        ],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
    }
    (ds / "instances.json").write_text(json.dumps(instances))
    refs = [
        {"ref_id": 0, "ann_id": 11, "image_id": 1, "category_id": 1, "split": "val",
         "file_name": "COCO_train2014_000000000001_11.jpg", "sent_ids": [0, 1],
         "sentences": [{"sent": "left person"}, {"sent": "person on the left"}]},
        {"ref_id": 1, "ann_id": 12, "image_id": 1, "category_id": 1, "split": "val",
         "file_name": "COCO_train2014_000000000001_12.jpg", "sent_ids": [2],
         "sentences": [{"sent": "right person"}]},
        {"ref_id": 2, "ann_id": 21, "image_id": 2, "category_id": 2, "split": "train",
         "file_name": "COCO_train2014_000000000002_21.jpg", "sent_ids": [3],
         "sentences": [{"sent": "the dog"}]},
    ]
    with open(ds / "refs(unc).p", "wb") as f:
        pickle.dump(refs, f)
    dets = {"1": [[8.0, 12.0, 32.0, 18.0], [55.0, 38.0, 25.0, 24.0]]}
    reclip = tmp_path / "RefCOCO" / "reclip_data"
    reclip.mkdir()
    (reclip / "refcoco_dets_dict.json").write_text(json.dumps(dets))
    # COCO 2017-layout image tree (id 1 in train2017, id 2 in val2017 to
    # exercise the fallback).
    (tmp_path / "COCO" / "train2017").mkdir(parents=True)
    (tmp_path / "COCO" / "val2017").mkdir(parents=True)
    Image.new("RGB", (100, 80)).save(tmp_path / "COCO" / "train2017" / "000000000001.jpg")
    Image.new("RGB", (60, 60)).save(tmp_path / "COCO" / "val2017" / "000000000002.jpg")
    return tmp_path


@pytest.fixture()
def phrasecut_root(tmp_path: Path) -> Path:
    """``<root>/PhraseCut`` with one image / two tasks + a VG image tree."""
    pc = tmp_path / "PhraseCut"
    pc.mkdir(parents=True)
    tasks = [
        {"task_id": "5__100", "image_id": 5, "phrase": "red mug",
         "ann_ids": [100], "phrase_structure": {"name": "mug", "attributes": ["red"], "type": "attribute"},
         "Polygons": [[[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]]],
         "instance_boxes": [[10.0, 10.0, 20.0, 20.0]]},
        {"task_id": "5__101", "image_id": 5, "phrase": "wooden table",
         "ann_ids": [101], "phrase_structure": {"name": "table", "attributes": ["wooden"], "type": "attribute"},
         "Polygons": [[[[0.0, 40.0], [50.0, 40.0], [50.0, 50.0], [0.0, 50.0]],
                       [[0.0, 0.0]]]],  # degenerate ring — must be skipped
         "instance_boxes": [[0.0, 40.0, 50.0, 10.0]]},
    ]
    (pc / "refer_val.json").write_text(json.dumps(tasks))
    info = [{"image_id": 5, "width": 50, "height": 50, "split": "val",
             "coco_id": None, "flickr_id": None, "url": "", "refvg_version": 3}]
    (pc / "image_data_split3000_100_slic.json").write_text(json.dumps(info))
    vg = tmp_path / "visual_genome" / "images" / "VG_100K_2"
    vg.mkdir(parents=True)
    Image.new("RGB", (50, 50)).save(vg / "5.jpg")
    return tmp_path


# --------------------------------------------------------------------------- #
# refer_parser
# --------------------------------------------------------------------------- #

class TestReferParser:
    def test_refs_and_split_filter(self, refcoco_root):
        refs = refer_parser.load_refs(refcoco_root / "RefCOCO" / "refcoco", "refcoco")
        assert len(refs) == 3
        val = refer_parser.refs_of_split(refs, "val", "refcoco")
        assert {r["ref_id"] for r in val} == {0, 1}

    def test_unknown_split_raises(self, refcoco_root):
        refs = refer_parser.load_refs(refcoco_root / "RefCOCO" / "refcoco", "refcoco")
        with pytest.raises(ValueError, match="unknown split"):
            refer_parser.refs_of_split(refs, "test", "refcoco")  # test is RefCOCOg-only

    def test_unknown_variant_raises(self, tmp_path):
        with pytest.raises(ValueError, match="unknown refexp variant"):
            refer_parser.load_refs(tmp_path, "refclef")

    def test_missing_refs_fail_fast(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="refs pickle not found"):
            refer_parser.load_refs(tmp_path, "refcoco")

    def test_image_resolver_train_val_fallback(self, refcoco_root):
        coco = refcoco_root / "COCO"
        assert refer_parser.resolve_coco_image_path(1, coco).parent.name == "train2017"
        assert refer_parser.resolve_coco_image_path(2, coco).parent.name == "val2017"
        with pytest.raises(FileNotFoundError):
            refer_parser.resolve_coco_image_path(999, coco)

    def test_reclip_dets(self, refcoco_root):
        dets = refer_parser.load_reclip_dets(
            refcoco_root / "RefCOCO" / "reclip_data" / "refcoco_dets_dict.json")
        assert set(dets) == {1} and len(dets[1]) == 2
        with pytest.raises(FileNotFoundError, match=r"MAttNet detection file not found.*reclip_data\.tar\.gz"):
            refer_parser.load_reclip_dets(refcoco_root / "nope.json")

    def test_eval_split_image_ids_excludes_train(self, refcoco_root):
        ids = refer_parser.eval_split_image_ids(refcoco_root / "RefCOCO", "refcoco")
        assert ids == {1}  # image 2 is train-only


# --------------------------------------------------------------------------- #
# RefCOCO loader
# --------------------------------------------------------------------------- #

class TestRefExpLoader:
    def test_grouping_candidates_and_dets(self, refcoco_root):
        samples, vocab = load_refexp_dataset(
            refcoco_root / "RefCOCO", refcoco_root / "COCO", "refcoco", "val",
            limit=-1, seed=0, load_masks=False,
        )
        assert vocab == []
        assert len(samples) == 1  # one val image, refs grouped
        s = samples[0]
        assert len(s.expressions) == 2
        assert sum(len(e.sentences) for e in s.expressions) == 3
        assert [c.region_id for c in s.gt_candidates] == [11, 12]
        # normalised boxes: ann 11 bbox [10,10,30,20] on 100x80
        assert s.gt_candidates[0].box_xywh_norm == pytest.approx((0.1, 0.125, 0.3, 0.25))
        assert len(s.det_boxes_xywh_norm) == 2
        assert s.det_boxes_xywh_norm[0] == pytest.approx((0.08, 0.15, 0.32, 0.225))

    def test_masks_decoded_when_requested(self, refcoco_root):
        samples, _ = load_refexp_dataset(
            refcoco_root / "RefCOCO", refcoco_root / "COCO", "refcoco", "val",
            limit=-1, seed=0, load_masks=True,
        )
        m = samples[0].gt_candidates[0].mask
        assert m is not None and m.shape == (80, 100)
        assert m.sum() > 0

    def test_candidate_by_id_fail_fast(self, refcoco_root):
        samples, _ = load_refexp_dataset(
            refcoco_root / "RefCOCO", refcoco_root / "COCO", "refcoco", "val",
            limit=-1, seed=0, load_masks=False,
        )
        with pytest.raises(KeyError):
            samples[0].candidate_by_id(999)


# --------------------------------------------------------------------------- #
# PhraseCut parser + loader
# --------------------------------------------------------------------------- #

class TestPhraseCut:
    def test_rasterize_square(self):
        polys = [[[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]]]
        m = phrasecut_parser.rasterize_task_polygons(polys, 50, 50)
        assert m.shape == (50, 50)
        assert 350 <= int(m.sum()) <= 450  # ~20x20 square, rasterisation tolerance

    def test_rasterize_skips_degenerate_rings(self):
        polys = [[[[0.0, 0.0]]]]  # single point — nothing rasterisable
        assert phrasecut_parser.rasterize_task_polygons(polys, 50, 50) is None

    def test_union_box(self):
        assert phrasecut_parser.union_box_xywh(
            [[0, 0, 10, 10], [20, 20, 10, 10]]) == (0, 0, 30, 30)

    def test_loader(self, phrasecut_root):
        samples, vocab = load_phrasecut_dataset(
            phrasecut_root / "PhraseCut", phrasecut_root / "visual_genome" / "images",
            "val", limit=-1, seed=0, load_masks=True,
        )
        assert vocab == [] and len(samples) == 1
        s = samples[0]
        assert len(s.expressions) == 2 and len(s.gt_candidates) == 2
        assert s.expressions[0].sentences == ["red mug"]
        assert s.gt_candidates[0].mask is not None
        # the degenerate ring in task 2 is skipped but the valid ring survives
        assert s.gt_candidates[1].mask is not None and s.gt_candidates[1].mask.sum() > 0
        assert Path(s.image_path).is_file()

    def test_missing_split_fail_fast(self, phrasecut_root):
        with pytest.raises(FileNotFoundError, match="deferred"):
            phrasecut_parser.load_phrasecut_tasks(phrasecut_root / "PhraseCut", "train")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

class TestRecMeter:
    def test_box_iou(self):
        assert box_iou_xywh((0, 0, 2, 2), (0, 0, 2, 2)) == pytest.approx(1.0)
        assert box_iou_xywh((0, 0, 2, 2), (1, 0, 2, 2)) == pytest.approx(1 / 3)
        assert box_iou_xywh((0, 0, 1, 1), (2, 2, 1, 1)) == 0.0

    def test_acc_and_acc_ann(self):
        meter = RecMeter(iou_thr=0.5)
        gold = [(0.1, 0.1, 0.4, 0.4)]
        # exact hit that IS the gold ann
        assert meter.update((0.1, 0.1, 0.4, 0.4), gold, selected_is_gold_ann=True)
        # overlapping-but-different candidate: IoU >= 0.5 counts, identity does not
        assert meter.update((0.12, 0.1, 0.4, 0.4), gold, selected_is_gold_ann=False)
        # miss
        assert not meter.update((0.6, 0.6, 0.2, 0.2), gold, selected_is_gold_ann=False)
        meter.note_candidates(3)
        m = meter.compute()
        assert m["acc"] == pytest.approx(2 / 3)
        assert m["acc_ann"] == pytest.approx(1 / 3)
        assert m["n_expressions"] == 3

    def test_dets_row_has_no_acc_ann(self):
        meter = RecMeter()
        meter.update((0, 0, 1, 1), [(0, 0, 1, 1)], selected_is_gold_ann=None)
        assert "acc_ann" not in meter.compute()


class TestMaskClsMeter:
    def test_topk_miou_oiou(self):
        meter = MaskClsMeter()
        a = np.zeros((10, 10), bool); a[:2] = True         # 20 px
        b = np.zeros((10, 10), bool); b[1:3] = True        # 20 px, IoU(a,b)=1/3
        big = np.zeros((10, 10), bool); big[:8] = True     # 80 px
        # expr 1: correct top-1 (IoU 1.0)
        meter.update(["x", "y"], ("x",), big, big)
        # expr 2: wrong top-1, gt at rank 2 (IoU 1/3)
        meter.update(["a_sel", "gt"], ("gt",), a, b)
        meter.note_candidates(2); meter.note_candidates(2)
        m = meter.compute()
        assert m["top1"] == 0.5 and m["top5"] == 1.0 and m["top10"] == 1.0
        assert m["mIoU"] == pytest.approx((1.0 + 1 / 3) / 2)
        # oIoU: (80 + 10) / (80 + 30)
        assert m["oIoU"] == pytest.approx(90 / 110)
        assert m["mIoU"] != pytest.approx(m["oIoU"])  # the two must differ

    def test_missing_mask_raises(self):
        meter = MaskClsMeter()
        with pytest.raises(ValueError, match="load_masks"):
            meter.update(["x"], ("x",), None, np.ones((2, 2), bool))


# --------------------------------------------------------------------------- #
# Patch-bag rule (tiny boxes must never produce an empty bag)
# --------------------------------------------------------------------------- #

class _GeomOnlyEncoder:
    image_size, patch_size, grid_size = 384, 16, 24


class TestBagRule:
    def test_tiny_box_falls_back_to_centre_patch(self):
        from evaluation.dense.refexp.readouts import region_bag_indices
        from evaluation.dense.refexp.samples_refexp import CandidateRegion

        tiny = CandidateRegion(region_id=0, box_xywh_norm=(0.5, 0.5, 1e-5, 1e-5))
        bags = region_bag_indices(
            _GeomOnlyEncoder(), [tiny], min_overlap=0.0, mask_threshold=0.25, use_masks=False,
        )
        assert len(bags) == 1 and len(bags[0]) >= 1

    def test_unknown_readout_rejected(self):
        from evaluation.dense.refexp.readouts import validate_readouts
        with pytest.raises(ValueError, match="unknown"):
            validate_readouts(["region_pool", "blur"])


# --------------------------------------------------------------------------- #
# Per-image prediction records (evaluation/dense/predictions_sink.py)
# --------------------------------------------------------------------------- #

class _StubCache(FeatureCache):
    """Real cache, fake pixels — the fixture images decode, the transform doesn't."""

    def transform(self, encoder):
        return lambda img: torch.zeros(3, encoder.image_size, encoder.image_size)


class _OneHotEncoder:
    """Duck-typed encoder: candidate *i* embeds to one-hot(i), and a sentence
    embeds to one-hot of the candidate ``picks`` says it should select — so the
    argmax/ranking of every scored expression is fixed by the fixture."""

    def __init__(self, name: str, picks: dict[str, int], dim: int = 8):
        self.name = name
        self.device = torch.device("cpu")
        self.image_size, self.patch_size, self.grid_size = 32, 16, 2
        self._picks = picks
        self._dim = dim

    def text_features(self, texts):
        return torch.stack([torch.eye(self._dim)[self._picks[t]] for t in texts])

    def patch_tokens(self, pix):
        return torch.zeros(1, self.grid_size ** 2, self._dim)

    def region_pool(self, tokens, pad, mask, img_idx):
        return torch.eye(self._dim)[: pad.shape[0]].clone()

    def dense_patch_features(self, tokens):
        return torch.zeros(self.grid_size ** 2, self._dim)

    def score(self, feats, txt):
        return feats @ txt.T


def _ctx(samples, encoders, *, sink, label="refcoco (val)"):
    """A ``_TaskCtx`` carrying only what the refexp tasks touch."""
    from omegaconf import OmegaConf

    from evaluation.dense.runner import _TaskCtx

    return _TaskCtx(
        encoders=encoders, samples=samples, label=label, vocab=[],
        cache=_StubCache(), cfg=OmegaConf.create({"viz_examples": 0}),
        owlv2=None, localizers=None, predicted_cache=None, predictions=sink,
    )


def _sink(tmp_path, *, topk=5):
    from evaluation.dense.predictions_sink import DenseBenchPredictions

    return DenseBenchPredictions(tmp_path / "predictions", topk=topk, limit=-1, seed=0)


_REC_PICKS = {"left person": 0, "person on the left": 0, "right person": 1}
_REC_OPTS = {"candidate_sources": ["gt"], "readouts": ["region_pool"],
             "iou_thr": 0.5, "min_overlap": 0.0}


def _rec_samples(refcoco_root, **kw):
    samples, _ = load_refexp_dataset(
        refcoco_root / "RefCOCO", refcoco_root / "COCO", "refcoco", "val",
        limit=-1, seed=0, **{"load_masks": False, **kw},
    )
    return samples


class TestRecPredictions:
    def _run(self, refcoco_root, sink, *, opts=None, encoders=None):
        from evaluation.dense.refexp.rec_runner import run_refexp_rec_entry

        samples = _rec_samples(refcoco_root)
        encoders = encoders or [_OneHotEncoder("enc", _REC_PICKS)]
        ctx = _ctx(samples, encoders, sink=sink)
        return run_refexp_rec_entry({**_REC_OPTS, **(opts or {})}, ctx), sink

    def test_records_ids_targets_and_candidates(self, refcoco_root, tmp_path):
        _, sink = self._run(refcoco_root, _sink(tmp_path))
        # One cell per (encoder, readout), variant = <TaskResult variant>_<readout>.
        assert set(sink._cells) == {
            ("refexp_rec", "refcoco (val)", "gt_candidates_region_pool", "enc")}
        recs = next(iter(sink._cells.values())).records
        # One record per referring SENTENCE (the meter's unit), joinable id.
        assert [r.id for r in recs] == ["coco/1#0", "coco/1#1", "coco/1#2"]
        # refs 0/0/1 → gold anns 11, 11, 12 = candidate indices 0, 0, 1.
        assert [r.target for r in recs] == [0, 0, 1]
        assert all(r.candidates == ["11", "12"] for r in recs)
        assert all(r.n_candidates == 2 for r in recs)
        extra = recs[0].extra
        assert extra["sentence"] == "left person"
        assert extra["ref_id"] == "0" and extra["candidate_source"] == "gt"
        assert extra["readout"] == "region_pool"
        # The stub picks the gold candidate for every sentence.
        assert all(r.extra["hit"] and r.extra["selected_is_gold_ann"] for r in recs)
        assert extra["selected_iou"] == pytest.approx(1.0)
        assert extra["target_iou"] == pytest.approx(1.0)

    def test_wrong_pick_is_recorded_as_a_miss(self, refcoco_root, tmp_path):
        picks = dict(_REC_PICKS, **{"left person": 1})  # select ann 12 for ref 0
        _, sink = self._run(refcoco_root, _sink(tmp_path),
                            encoders=[_OneHotEncoder("enc", picks)])
        recs = next(iter(sink._cells.values())).records
        assert recs[0].topk_idx[0] == 1          # the selected candidate
        assert recs[0].target == 0               # ... is not the gold one
        assert recs[0].extra["hit"] is False
        assert recs[0].extra["selected_is_gold_ann"] is False
        assert recs[0].extra["selected_iou"] == pytest.approx(0.0)

    def test_one_cell_per_readout(self, refcoco_root, tmp_path):
        # Readouts score the identical sentences: sharing a cell would give two
        # records the same id, so each readout must open its own.
        _, sink = self._run(refcoco_root, _sink(tmp_path),
                            opts={"readouts": ["region_pool", "gap"]})
        assert {k[2] for k in sink._cells} == {
            "gt_candidates_region_pool", "gt_candidates_gap"}
        assert all(len(c.records) == 3 for c in sink._cells.values())

    def test_mattnet_candidates_and_oracle_target(self, refcoco_root, tmp_path):
        # Proposals have no identity: target = the highest-IoU proposal, and its
        # IoU exposes the pool's recall ceiling. det0 covers ann 11, det1 ann 12.
        _, sink = self._run(refcoco_root, _sink(tmp_path),
                            opts={"candidate_sources": ["mattnet"]})
        cell = next(iter(sink._cells.values()))
        assert cell.key[2] == "mattnet_candidates_region_pool"
        recs = cell.records
        assert all(r.candidates == ["det0", "det1"] for r in recs)
        assert [r.target for r in recs] == [0, 0, 1]
        assert all(r.extra["target_iou"] > 0.5 for r in recs)
        # acc_ann does not exist for proposals — neither does its record field.
        assert all("selected_is_gold_ann" not in r.extra for r in recs)

    def test_topk_is_forwarded_from_the_sink(self, refcoco_root, tmp_path):
        _, sink = self._run(refcoco_root, _sink(tmp_path, topk=1))
        recs = next(iter(sink._cells.values())).records
        assert all(len(r.topk_idx) == 1 and len(r.topk_score) == 1 for r in recs)

    def test_no_sink_records_nothing_and_changes_no_metric(self, refcoco_root, tmp_path):
        on, sink = self._run(refcoco_root, _sink(tmp_path))
        off, _ = self._run(refcoco_root, None)
        assert [r.metrics for r in off] == [r.metrics for r in on]
        assert [r.variant for r in off] == ["gt_candidates"]
        assert sink._cells and not _sink(tmp_path)._cells  # the unused sink stays empty

    def test_flushed_store_round_trips(self, refcoco_root, tmp_path):
        from evaluation.predictions import PredictionsStore

        _, sink = self._run(refcoco_root, _sink(tmp_path))
        written = sink.flush()
        assert len(written) == 1
        records, meta = PredictionsStore(written[0].parent).load()
        assert [r.id for r in records] == ["coco/1#0", "coco/1#1", "coco/1#2"]
        # Per-image candidate sets: no global vocab, so n_candidates is 0 in the
        # meta and each record carries its own `candidates`.
        assert meta.vocab is None and meta.n_candidates == 0
        assert meta.target_kind == "single" and meta.n_records == 3


class TestMaskClsPredictions:
    _PICKS = {"red mug": 0, "wooden table": 1}
    _OPTS = {"readouts": ["region_pool"], "mask_threshold": 0.25}

    def _run(self, phrasecut_root, sink, *, opts=None):
        from evaluation.dense.refexp.mask_cls_runner import run_refexp_mask_cls_entry

        samples, _ = load_phrasecut_dataset(
            phrasecut_root / "PhraseCut", phrasecut_root / "visual_genome" / "images",
            "val", limit=-1, seed=0, load_masks=True,
        )
        ctx = _ctx(samples, [_OneHotEncoder("enc", self._PICKS)], sink=sink,
                   label="PhraseCut (val)")
        return run_refexp_mask_cls_entry({**self._OPTS, **(opts or {})}, ctx), sink

    def test_records_ids_targets_and_variant(self, phrasecut_root, tmp_path):
        _, sink = self._run(phrasecut_root, _sink(tmp_path))
        # The TaskResult has no variant, so the readout alone identifies the cell.
        assert set(sink._cells) == {
            ("refexp_mask_cls", "PhraseCut (val)", "region_pool", "enc")}
        recs = next(iter(sink._cells.values())).records
        assert [r.id for r in recs] == ["vg/5#0", "vg/5#1"]
        assert [r.target for r in recs] == [0, 1]        # each phrase's own region
        assert all(r.candidates == ["5__100", "5__101"] for r in recs)
        assert recs[0].extra["sentence"] == "red mug"
        assert recs[0].extra["gold_region_ids"] == ["5__100"]
        assert recs[0].extra["readout"] == "region_pool"

    def test_mask_overlap_counts_support_oiou(self, phrasecut_root, tmp_path):
        # oIoU = Σinter/Σunion is not an average of per-expression IoU, so the
        # raw pixel counts must be stored for a subset to reproduce it.
        results, sink = self._run(phrasecut_root, _sink(tmp_path))
        recs = next(iter(sink._cells.values())).records
        assert all(r.extra["inter"] == r.extra["union"] > 0 for r in recs)  # exact hits
        assert all(r.extra["selected_iou"] == pytest.approx(1.0) for r in recs)
        oiou = sum(r.extra["inter"] for r in recs) / sum(r.extra["union"] for r in recs)
        assert oiou == pytest.approx(results[0].metrics["enc · region_pool"]["oIoU"])

    def test_no_sink_records_nothing_and_changes_no_metric(self, phrasecut_root, tmp_path):
        on, sink = self._run(phrasecut_root, _sink(tmp_path))
        off, _ = self._run(phrasecut_root, None)
        assert off[0].metrics == on[0].metrics
        assert sink._cells and not _sink(tmp_path)._cells


class TestRegistry:
    def _cfg(self, tasks: dict, dataset="refcoco", split="val", **extra_keys):
        from omegaconf import OmegaConf
        return OmegaConf.create({
            "benchmarks": [{"dataset": dataset, "split": split, "tasks": tasks, **extra_keys}],
            "limit": -1,
            "seed": 0,
            "viz_examples": 0,
            "unsupported_readouts": "error",
            "encoders": {"base": [{"backbone": "b", "label": "l"}], "finetuned": []},
        })

    _REC_OPTS = {"candidate_sources": ["gt"], "readouts": ["region_pool"],
                 "iou_thr": 0.5, "min_overlap": 0.0}
    _MASK_OPTS = {"readouts": ["region_pool"], "mask_threshold": 0.25}

    def test_valid_config_passes(self):
        from evaluation.dense.config import validate_eval_config
        validate_eval_config(self._cfg({"refexp_rec": self._REC_OPTS}))

    def test_bad_split_rejected(self):
        # DatasetSpec.allowed_values enum-checks split at config time (additive
        # to the loaders' own fail-fast) — a bogus split fails before any build.
        from evaluation.dense.config import validate_eval_config
        with pytest.raises(ValueError, match="not valid"):
            validate_eval_config(self._cfg({"refexp_rec": self._REC_OPTS}, split="testC"))

    def test_split_enum_is_per_dataset(self):
        # The split sets mirror each release's provisioning: RefCOCO (UNC) has
        # testA/testB, RefCOCOg (UMD) does not, PhraseCut has its own "miniv".
        from evaluation.dense.config import validate_eval_config
        validate_eval_config(self._cfg({"refexp_rec": self._REC_OPTS},
                                       dataset="refcoco", split="testA"))
        with pytest.raises(ValueError, match="not valid"):
            validate_eval_config(self._cfg({"refexp_rec": self._REC_OPTS},
                                           dataset="refcocog", split="testA"))
        validate_eval_config(self._cfg({"refexp_mask_cls": self._MASK_OPTS},
                                       dataset="phrasecut", split="miniv"))

    def test_missing_option_fails(self):
        from evaluation.dense.config import validate_eval_config
        bad = {k: v for k, v in self._REC_OPTS.items() if k != "iou_thr"}
        with pytest.raises(ValueError, match="iou_thr"):
            validate_eval_config(self._cfg({"refexp_rec": bad}))

    def test_refexp_not_on_coco(self):
        from evaluation.dense.config import validate_eval_config
        with pytest.raises(ValueError, match="not supported"):
            validate_eval_config(self._cfg({"refexp_rec": self._REC_OPTS},
                                           dataset="coco", split="val", year=2017))

    def test_phrasecut_is_mask_cls_only(self):
        from evaluation.dense.config import DATASETS
        assert DATASETS["phrasecut"].supported_tasks == {"refexp_mask_cls"}
        assert "refexp_rec" in DATASETS["refcocog"].supported_tasks

    def test_loader_dispatch_registered(self):
        from evaluation.dense.samples import _BENCH_LOADERS
        for name in ("refcoco", "refcoco+", "refcocog", "phrasecut"):
            assert name in _BENCH_LOADERS
