"""Glue tests for the dense EvalTask registrations (evaluation/tasks/dense.py).

The per-task science code has its own tests (test_dense_eval_*); here we test
the adapter layer: registry wiring, option-key mirroring, the spec→bench-entry
decode, capability gating, EvalModel→Encoder bridging, TaskResult flattening,
the dataset-view registry, and the results-tree report.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from datasets.factory import get_dataset_view  # noqa: E402
from evaluation.dense.config import TASKS as DENSE_TASKS  # noqa: E402
from evaluation.dense.results import TaskResult  # noqa: E402
from evaluation.tasks import TASKS  # noqa: E402
from evaluation.tasks.dense import (  # noqa: E402
    DetectionEval,
    RegionMultilabelEval,
    RegionRecognitionEval,
    ZeroshotSegmentationEval,
    _DenseBenchTask,
)

_DENSE_EVAL_TASKS = (
    RegionRecognitionEval, DetectionEval, ZeroshotSegmentationEval, RegionMultilabelEval,
)


# ---------------------------------------------------------------------------
# Registry wiring
# ---------------------------------------------------------------------------

def test_dense_tasks_registered_under_dense_registry_names():
    for cls in _DENSE_EVAL_TASKS:
        assert TASKS[cls.name] is cls
        assert cls.name in DENSE_TASKS, cls.name


def test_option_keys_mirror_dense_registry():
    # The whitelist the runner validates specs against must be the dense
    # registry's — a key added on one side only would either be rejected as a
    # typo or silently never reach the runner.
    for cls in _DENSE_EVAL_TASKS:
        spec = DENSE_TASKS[cls.name]
        # OPTIONAL keys count too: the wrapper accepts them (readout /
        # crop_batch_size on region_recognition), so the mirror must as well.
        assert cls.OPTION_KEYS == frozenset(
            spec.option_keys | spec.optional_option_keys), cls.name


def test_detection_wrapper_forwards_every_option(monkeypatch):
    # An option key the wrapper accepts but never forwards is silently
    # replaced by the runner's default — the recorded metrics then lie about
    # the requested configuration (detection_score).
    import evaluation.dense.detection as detection_mod

    seen: dict = {}

    def _fake(encoders, samples, label, vocab, *, cache, top_k, iou_thr,
              detection_score, viz_examples):
        seen.update(top_k=top_k, iou_thr=iou_thr, detection_score=detection_score)
        return TaskResult("detection", label, {}, "")

    monkeypatch.setattr(detection_mod, "task_owl_localization", _fake)
    opts = {"top_k": 50, "iou_thr": 0.75, "detection_score": "class"}
    assert set(opts) == set(DetectionEval.OPTION_KEYS)
    DetectionEval()._run_dense(object(), [], [], "ds", None, opts)
    assert seen == {"top_k": 50, "iou_thr": 0.75, "detection_score": "class"}


# ---------------------------------------------------------------------------
# Spec → benchmark entry
# ---------------------------------------------------------------------------

def _spec(**kwargs):
    return OmegaConf.create(kwargs)


def test_bench_entry_decodes_required_keys():
    task = RegionRecognitionEval()
    bench = task._bench_entry("saco_gold", _spec(
        instances_dataset="saco_gold", split="metaclip_a", max_negatives=20,
    ))
    assert bench == {"dataset": "saco_gold", "split": "metaclip_a", "max_negatives": 20}
    bench = task._bench_entry("coco_instances", _spec(
        instances_dataset="coco", split="val", year=2017,
    ))
    assert bench == {"dataset": "coco", "split": "val", "year": 2017}


def test_bench_entry_fails_without_instances_dataset():
    with pytest.raises(ValueError, match="instances_dataset"):
        RegionRecognitionEval()._bench_entry("imagenet", _spec(split="test"))


def test_bench_entry_fails_on_unknown_dense_dataset():
    with pytest.raises(ValueError, match="not a dense dataset"):
        RegionRecognitionEval()._bench_entry("x", _spec(instances_dataset="nope", split="s"))


def test_bench_entry_fails_on_missing_required_key():
    with pytest.raises(ValueError, match="max_negatives"):
        RegionRecognitionEval()._bench_entry("saco_gold", _spec(
            instances_dataset="saco_gold", split="metaclip_a",
        ))


# ---------------------------------------------------------------------------
# EvalModel → Encoder bridge + capability gating
# ---------------------------------------------------------------------------

class _FakeAdapter:
    """Just enough FinetuneAdapter surface for encoder_from_eval_model."""

    def __init__(self):
        self.vlm = object()


class _FakeScaler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(10.0))
        self.logit_bias = torch.nn.Parameter(torch.tensor(-5.0))


def _fake_model(task=None, calibration=(4.6, -12.9), autocast_dtype=None):
    return types.SimpleNamespace(
        label="fake", adapter=_FakeAdapter(), calibration=calibration,
        device=torch.device("cpu"), _task=task, autocast_dtype=autocast_dtype,
    )


def test_encoder_from_eval_model_backbone_kind():
    from evaluation.dense.encoders import encoder_from_eval_model

    enc = encoder_from_eval_model(_fake_model())
    assert enc.name == "fake"
    assert enc.has_detection is False and enc.head is None
    assert float(enc.scaler.logit_scale) == pytest.approx(4.6)
    assert float(enc.scaler.logit_bias) == pytest.approx(-12.9)


def test_encoder_from_eval_model_carries_autocast_dtype():
    # The bridge must forward the eval model's mixed-precision dtype so the dense
    # forwards autocast — otherwise fp32 cache pixels hit bf16 weights unguarded
    #.
    from evaluation.dense.encoders import encoder_from_eval_model

    enc = encoder_from_eval_model(_fake_model(autocast_dtype=torch.bfloat16))
    assert enc.autocast_dtype is torch.bfloat16
    assert encoder_from_eval_model(_fake_model()).autocast_dtype is None


def test_encoder_forwards_autocast_and_return_fp32():
    # With a bf16-weight model and fp32 inputs (what FeatureCache feeds), the
    # unguarded matmul would raise a dtype-mismatch; autocast bridges it and the
    # boundary cast keeps outputs fp32 for the scaler/metrics/numpy downstream.
    from evaluation.dense.encoders import Encoder

    class _Bf16Adapter:
        def __init__(self):
            self.w = torch.eye(4, dtype=torch.bfloat16)

        def patch_tokens(self, pixel_values):
            return pixel_values @ self.w  # fp32 @ bf16 → needs autocast

    fp32_in = torch.randn(1, 4, 4, dtype=torch.float32)

    guarded = Encoder(name="bf16", vlm=object(), adapter=_Bf16Adapter(),
                      scaler=object(), device=torch.device("cpu"),
                      autocast_dtype=torch.bfloat16)
    out = guarded.patch_tokens(fp32_in)
    assert out.dtype == torch.float32

    # autocast disabled (the fp32 base-encoder path) reproduces the raw mismatch,
    # proving the guard is what makes the bf16 path work.
    unguarded = Encoder(name="fp32", vlm=object(), adapter=_Bf16Adapter(),
                        scaler=object(), device=torch.device("cpu"))
    with pytest.raises(RuntimeError):
        unguarded.patch_tokens(fp32_in)


def test_encoder_from_eval_model_prefers_trained_scaler_and_head():
    from evaluation.dense.encoders import encoder_from_eval_model

    scaler = _FakeScaler()
    head = types.SimpleNamespace(box_head=object())
    task = types.SimpleNamespace(scaler=scaler, head=head, semantic_variant="region_pool")
    enc = encoder_from_eval_model(_fake_model(task=task))
    assert enc.scaler is scaler                 # trained scaler, not calibration tuple
    assert enc.has_detection is True and enc.head is head
    assert enc.semantic_variant == "region_pool"


def test_supports_gates_on_dense_capability(monkeypatch):
    import evaluation.dense.encoders as encoders_mod

    class _NoDetection:
        has_detection = False

        def region_pool(self, *a):
            ...

    monkeypatch.setattr(encoders_mod, "encoder_from_eval_model", lambda m: _NoDetection())
    assert RegionRecognitionEval().supports(_fake_model()) is True
    assert DetectionEval().supports(_fake_model()) is False


# ---------------------------------------------------------------------------
# RegionRecognitionEval: predicted region_source wiring (the WiSE-FT rescoring
# path). The detector science is tested in test_dense_eval_*; here we test that
# _run_dense builds the right RegionSourceOptions and only loads the localizers
# / store a predicted source actually needs.
# ---------------------------------------------------------------------------

class _FakeLocalizers:
    """Minimal Localizers surface _ensure_region_machinery probes."""

    def __init__(self, needs):
        self._has_sam3, self._has_owlv2 = needs

    @property
    def has_sam3(self):
        return self._has_sam3

    @property
    def has_owlv2(self):
        return self._has_owlv2


def _rescoring_cfg():
    return OmegaConf.create({
        "models": {"device": "cpu"},
        "path": {"data": "/data", "predictions": "/preds"},
        "use_prediction_store": True,
        "encoders": {
            "sam3": {"model_id": "facebook/sam3", "hf_token": None},
            "owlv2_grounding": {"model_id": "owlv2", "objectness_top_k": 80, "nms_iou": 0.5},
        },
    })


def _predicted_opts(region_source="sam3_vocab_box", **over):
    opts = {
        "source": "box", "mask_threshold": 0.25, "region_source": region_source,
        "match_iou": 0.5, "sam_mask_threshold": 0.5, "sam_score_threshold": 0.5,
        "sam_chunk_size": 32,
    }
    opts.update(over)
    return opts


def _patch_region_recognition(monkeypatch):
    """Stub task_region_recognition to capture the region_opts it receives."""
    import evaluation.dense.region_recognition as rr_mod

    captured: dict = {}

    def _fake(encoders, samples, label, vocab, *, cache, source, mask_threshold,
              readout, crop_batch_size, viz_examples, region_opts, predictions,
              predictions_topk, image_keyer, token_batch_size, readout_options):
        captured["region_opts"] = region_opts
        captured["source"] = source
        return TaskResult("region_recognition", label,
                          {encoders[0].name: {"region_top1": 0.5}}, "")

    monkeypatch.setattr(rr_mod, "task_region_recognition", _fake)
    return captured


def test_region_recognition_predicted_source_wires_localizers_and_store(monkeypatch):
    import evaluation.dense.localizers as loc_mod
    from localization.detection_store import DetectionStore

    captured = _patch_region_recognition(monkeypatch)

    build_calls: list = []
    def _fake_build(cfg, device, *, needs=None):
        build_calls.append(needs)
        return _FakeLocalizers(needs)
    monkeypatch.setattr(loc_mod, "build_localizers", _fake_build)

    store_calls: list = []
    fake_store = object()
    def _fake_open(root, data_root):
        store_calls.append((str(root), str(data_root)))
        return fake_store
    monkeypatch.setattr(DetectionStore, "open_populated", staticmethod(_fake_open))

    task = RegionRecognitionEval()
    task._run_cfg = _rescoring_cfg()
    enc = types.SimpleNamespace(name="fake")
    cache = object()
    task._run_dense(enc, [], ["cat", "dog"], "lbl", cache, _predicted_opts(),
                    records=[], predictions_topk=5, image_keyer=None)

    ro = captured["region_opts"]
    # region_source + every SAM3 threshold forwarded verbatim (no dataclass default)
    assert ro.region_source == "sam3_vocab_box"
    assert (ro.match_iou, ro.sam_mask_threshold, ro.sam_score_threshold, ro.sam_chunk_size) == (
        0.5, 0.5, 0.5, 32)
    # localizers + read-through store + this run's cache/vocab all wired
    assert isinstance(ro.localizers, _FakeLocalizers) and ro.localizers.has_sam3
    assert ro.predicted_cache.store is fake_store
    assert ro.image_cache is cache and list(ro.global_vocab) == ["cat", "dog"]
    # only the SAM3 localizer was requested (sam3_vocab_box needs no OWLv2), and
    # the store was opened under ${path.predictions}/localization exactly once.
    assert build_calls == [(True, False)]
    assert store_calls == [("/preds/localization", "/data")]


def test_region_recognition_predicted_source_memoises_machinery(monkeypatch):
    """A second predicted-source call reuses the loaded localizers + store cache
    (the multi-GB checkpoints load once per run, across its datasets)."""
    import evaluation.dense.localizers as loc_mod
    from localization.detection_store import DetectionStore

    _patch_region_recognition(monkeypatch)
    build_calls: list = []
    monkeypatch.setattr(loc_mod, "build_localizers",
                        lambda cfg, device, *, needs=None: build_calls.append(needs) or _FakeLocalizers(needs))
    open_calls: list = []
    monkeypatch.setattr(DetectionStore, "open_populated",
                        staticmethod(lambda root, data_root: open_calls.append(1) or object()))

    task = RegionRecognitionEval()
    task._run_cfg = _rescoring_cfg()
    enc = types.SimpleNamespace(name="fake")
    for _ in range(2):
        task._run_dense(enc, [], ["cat"], "lbl", object(), _predicted_opts(),
                        records=None, predictions_topk=5, image_keyer=None)
    assert build_calls == [(True, False)]   # built once, reused
    assert open_calls == [1]                # store opened once


def test_region_recognition_gt_source_builds_no_localizers(monkeypatch):
    import evaluation.dense.localizers as loc_mod
    from localization.detection_store import DetectionStore

    captured = _patch_region_recognition(monkeypatch)
    built: list = []
    monkeypatch.setattr(loc_mod, "build_localizers",
                        lambda *a, **k: built.append(1) or _FakeLocalizers((True, True)))
    opened: list = []
    monkeypatch.setattr(DetectionStore, "open_populated",
                        staticmethod(lambda *a, **k: opened.append(1) or object()))

    task = RegionRecognitionEval()
    task._run_cfg = _rescoring_cfg()
    enc = types.SimpleNamespace(name="fake")
    # explicit gt AND absent region_source both take the no-localizer fast path.
    for opts in ({"source": "mask", "mask_threshold": 0.25, "region_source": "gt"},
                 {"source": "mask", "mask_threshold": 0.25}):
        task._run_dense(enc, [], [], "lbl", object(), opts,
                        records=None, predictions_topk=5, image_keyer=None)
        ro = captured["region_opts"]
        assert ro.region_source == "gt"
        assert ro.localizers is None and ro.predicted_cache is None
    assert built == [] and opened == []      # GT loads NOTHING


def test_region_recognition_predicted_source_fails_fast_on_missing_threshold(monkeypatch):
    _patch_region_recognition(monkeypatch)
    task = RegionRecognitionEval()
    task._run_cfg = _rescoring_cfg()
    opts = _predicted_opts()
    del opts["match_iou"]
    with pytest.raises(ValueError, match="match_iou"):
        task._run_dense(types.SimpleNamespace(name="fake"), [], [], "lbl", object(),
                        opts, records=None, predictions_topk=5, image_keyer=None)


def test_region_recognition_predicted_source_fails_fast_without_localizer_config():
    task = RegionRecognitionEval()
    # cfg has no encoders.sam3 -> a sam3 source must raise, never silently GT.
    task._run_cfg = OmegaConf.create({
        "models": {"device": "cpu"}, "path": {"data": "/d", "predictions": "/p"},
        "use_prediction_store": True, "encoders": {},
    })
    with pytest.raises(RuntimeError, match="SAM3"):
        task._region_opts(_predicted_opts(), [], object())


# ---------------------------------------------------------------------------
# run(): TaskResult flattening (runners stubbed — their science is tested
# in test_dense_eval_*)
# ---------------------------------------------------------------------------

class _StubbedSeg(ZeroshotSegmentationEval):
    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        assert list(opts["modes"]) == ["perpatch", "window3"]
        return [
            TaskResult("zeroshot_segmentation", label,
                       {encoder.name: {"mIoU_oracle": 0.5}}, "note-a", variant="perpatch"),
            TaskResult("zeroshot_segmentation", label,
                       {encoder.name: {"mIoU_oracle": 0.4}}, "note-b", variant="window3"),
        ]


def test_run_flattens_variants_and_records_context(monkeypatch, tmp_path):
    import evaluation.dense.encoders as encoders_mod
    import evaluation.dense.samples as samples_mod

    enc = types.SimpleNamespace(name="fake")
    monkeypatch.setattr(encoders_mod, "encoder_from_eval_model", lambda m: enc)
    monkeypatch.setattr(
        samples_mod, "load_benchmark_dataset",
        lambda bench, root, *, limit, seed, load_masks: ([object()] * 3, ["cat"]),
    )
    spec = _spec(
        instances_dataset="saco_gold", split="metaclip_a", max_negatives=20,
        tasks={"zeroshot_segmentation": {
            "modes": ["perpatch", "window3"], "n_thresholds": 21, "threshold_split": 0.5,
        }},
    )
    cfg = OmegaConf.create({
        "path": {"data": str(tmp_path)}, "limit": 0, "seed": 0,
    })
    result = _StubbedSeg().run(_fake_model(), "saco_gold", spec, cfg)
    assert result["metrics"] == {
        "perpatch/mIoU_oracle": 0.5, "window3/mIoU_oracle": 0.4,
    }
    assert result["n_images"] == 3
    assert result["score_space"] == "cosine"
    assert result["note"] == "[perpatch] note-a\n[window3] note-b"
    assert result["model"] == "fake" and result["dataset"] == "saco_gold"


def test_base_run_dense_is_abstract():
    with pytest.raises(NotImplementedError):
        _DenseBenchTask()._run_dense(None, [], [], "", None, {})


# ---------------------------------------------------------------------------
# Dataset-view registry
# ---------------------------------------------------------------------------

def test_dataset_view_registry_resolves_lazily():
    saco = get_dataset_view("saco_gold", "instances")
    coco = get_dataset_view("coco", "instances")
    cands = get_dataset_view("saco_gold", "multilabel_candidates")
    assert saco.__name__ == "load_saco_gold"
    assert coco.__name__ == "load_coco_instances"
    assert cands.__name__ == "saco_gold_multilabel_samples"


def test_dataset_view_registry_fails_fast():
    with pytest.raises(ValueError, match="Unknown dataset view"):
        get_dataset_view("saco_gold", "nope")
    with pytest.raises(ValueError, match="Unknown dataset view"):
        get_dataset_view("nope", "instances")


# ---------------------------------------------------------------------------
# Results-tree report
# ---------------------------------------------------------------------------

def _write_result(root: Path, task, dataset, model, *, limit=0, n=100, split="val",
                  seed=0, metrics=None, limited=False):
    d = root / task / dataset / model
    if limited:
        d = d / f"limit{limit}"
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({
        "schema_version": 1, "task": task, "dataset": dataset, "model": model,
        "split": split, "n_images": n, "limit": limit, "seed": seed,
        "score_space": "calibrated", "metrics": metrics or {"top1": 0.5},
    }))


def test_collect_results_tree(tmp_path):
    from evaluation.report_tree import collect_results

    _write_result(tmp_path, "region_recognition", "saco_gold", "base")
    _write_result(tmp_path, "region_recognition", "saco_gold", "tuned")
    _write_result(tmp_path, "detection", "coco_instances", "tuned")
    _write_result(tmp_path, "detection", "coco_instances", "smoke",
                  limit=10, n=10, limited=True)

    full = collect_results(tmp_path)
    assert {(r.task, r.model) for r in full} == {
        ("region_recognition", "base"), ("region_recognition", "tuned"),
        ("detection", "tuned"),
    }
    with_limited = collect_results(tmp_path, include_limited=True)
    assert len(with_limited) == 4
    only = collect_results(tmp_path, tasks=["detection"], models=["tuned"])
    assert len(only) == 1
    with pytest.raises(FileNotFoundError, match="no results.json"):
        collect_results(tmp_path, tasks=["nope"])


def test_collect_results_model_label_starting_with_limit(tmp_path):
    # A normal (non-smoke) run whose MODEL label starts with "limit" must not be
    # mistaken for a <model>/limit<N>/ smoke run — that would climb one level too
    # far and mislabel task/dataset/model.
    from evaluation.report_tree import collect_results

    _write_result(tmp_path, "region_recognition", "saco_gold", "limit_sweep")
    (r,) = collect_results(tmp_path)
    assert (r.task, r.dataset, r.model, r.limited) == (
        "region_recognition", "saco_gold", "limit_sweep", False,
    )


def test_tree_report_flags_incomparable_columns(tmp_path):
    from evaluation.report_tree import collect_results, render_tree_report

    _write_result(tmp_path, "region_recognition", "saco_gold", "base",
                  metrics={"region_top1": 0.4})
    _write_result(tmp_path, "region_recognition", "saco_gold", "tuned",
                  n=50, metrics={"region_top1": 0.6})   # different n_images
    html = render_tree_report(collect_results(tmp_path), title="t")
    assert "region_top1" in html and "base" in html and "tuned" in html
    assert "Not directly comparable" in html


def test_tree_report_clean_when_contexts_match(tmp_path):
    from evaluation.report_tree import collect_results, render_tree_report

    _write_result(tmp_path, "detection", "coco_instances", "a", metrics={"map": 0.1})
    _write_result(tmp_path, "detection", "coco_instances", "b", metrics={"map": 0.2})
    html = render_tree_report(collect_results(tmp_path), title="t")
    assert "Not directly comparable" not in html
    # Sidenav entries must be in-page fragment links to the task sections.
    assert 'href="#task-detection"' in html and '<section id="task-detection">' in html
