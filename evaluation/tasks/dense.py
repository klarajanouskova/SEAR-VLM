"""Dense benchmark tasks registered as :class:`EvalTask`\\ s.

The region-level tasks
(``region_recognition``, ``detection``, ``zeroshot_segmentation``,
``region_multilabel``) run under the task-based eval runner — one model per
run, results in the per-``(task, dataset, model)`` tree — instead of only
inside the ``dense_bench`` mega-run. The per-task science code is untouched:
each :class:`EvalTask` here is a thin adapter that

1. builds the benchmark samples through the dataset *instances view*
   (``spec.instances_dataset`` → ``evaluation.dense.samples``),
2. wraps the loaded :class:`~evaluation.model_loading.EvalModel` as a dense
   :class:`~evaluation.dense.encoders.Encoder` column
   (:func:`~evaluation.dense.encoders.encoder_from_eval_model`), and
3. dispatches to the existing ``evaluation/dense/<task>/runner.py`` with a
   single-encoder list, flattening the returned
   :class:`~evaluation.dense.results.TaskResult` into the flat metrics dict
   ``results.json`` records.

Capability gating uses the same predicates as the dense registry
(:data:`evaluation.dense.config.TASK_CAPABILITY`): ``supports(model)`` wraps
the model and probes the member the task needs, so e.g. ``task=detection``
with a checkpoint that has no OWL head fails fast with a clear error.

Multi-model comparison tables come from N accumulated runs. The
``dense_bench`` entry point (many encoder columns, shared feature cache, viz)
remains for the interactive HTML report; visualization is deliberately
disabled here (``viz_examples=0``) — the results tree is the machine layer.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from evaluation.dense.config import DATASETS as DENSE_DATASETS
from evaluation.dense.config import TASK_CAPABILITY
from evaluation.dense.config import TASKS as DENSE_TASKS
from evaluation.tasks.base import EvalTask, make_result


class _DenseBenchTask(EvalTask):
    """Shared adapter: instances view → single-encoder dense runner → result.

    Subclasses set ``name`` (the dense-registry task key), ``score_space``,
    and implement :meth:`_run_dense` (mirroring the per-task dispatch of
    ``evaluation/dense/runner.py``).
    """

    #: What the similarity scores mean for this task (recorded in results.json):
    #: "calibrated" = sigmoid(logit_scale*cos + logit_bias) with the model's
    #: own trained scaler; "cosine" = raw cosine (zeroshot_segmentation keeps
    #: absolute scale so absent concepts stay cold).
    score_space: str = "calibrated"

    #: Dense stores group under kind="dense" (evaluation/predictions.py).
    PREDICTIONS_KIND: str = "dense"

    def supports(self, model) -> bool:
        from evaluation.dense.encoders import encoder_from_eval_model

        return TASK_CAPABILITY[self.name](encoder_from_eval_model(model))

    # -- spec → benchmark entry -------------------------------------------

    def _bench_entry(self, ds_name: str, spec: DictConfig) -> dict:
        """Decode the dataset spec into a dense benchmark entry.

        ``spec.instances_dataset`` names the dense dataset key (the
        ``("<key>", "instances")`` view); the dense registry's required keys
        (``split``/``max_negatives``/``year``) are read from the spec
        top-level — all explicit, nothing defaulted.
        """
        dense_ds = spec.get("instances_dataset")
        if dense_ds is None:
            raise ValueError(
                f"dataset spec {ds_name!r} declares task {self.name!r} but has "
                "no `instances_dataset` key (the dense dataset providing the "
                f"instances view); known: {sorted(DENSE_DATASETS)}."
            )
        dense_ds = str(dense_ds)
        if dense_ds not in DENSE_DATASETS:
            raise ValueError(
                f"dataset spec {ds_name!r}: instances_dataset={dense_ds!r} is "
                f"not a dense dataset; known: {sorted(DENSE_DATASETS)}."
            )
        bench = {"dataset": dense_ds}
        for key in sorted(DENSE_DATASETS[dense_ds].required_keys):
            value = spec.get(key)
            if value is None:
                raise ValueError(
                    f"dataset spec {ds_name!r}: instances view {dense_ds!r} "
                    f"requires top-level key {key!r} (no silent default)."
                )
            bench[key] = value
        # Optional dataset keys (the loader defaults them when absent — e.g.
        # ReImageNet's min_distinct_classes / stratified / expand_equivalents,
        # which pick the hard multi-class / stratified subset the rescoring store
        # was precomputed over). Forwarded only when the spec declares them.
        for key in sorted(DENSE_DATASETS[dense_ds].optional_keys):
            value = spec.get(key)
            if value is not None:
                bench[key] = value
        return bench

    # -- the EvalTask contract ---------------------------------------------

    def run(self, model, ds_name: str, spec: DictConfig, cfg: DictConfig,
            *, records: list | None = None) -> dict:
        from evaluation.dense.cache import FeatureCache
        from evaluation.dense.encoders import encoder_from_eval_model
        from evaluation.dense.samples import load_benchmark_dataset

        # Stashed for _run_dense (which has no cfg param): the region-source
        # machinery (RegionRecognitionEval) reads the localizer/store config +
        # device off it, built lazily once and cached across this run's datasets.
        self._run_cfg = cfg
        bench = self._bench_entry(ds_name, spec)
        samples, vocab = load_benchmark_dataset(
            bench,
            Path(cfg.path.data),
            limit=int(cfg.limit) if int(cfg.limit) > 0 else -1,
            seed=int(cfg.seed),
            load_masks=DENSE_TASKS[self.name].consumes_masks,
        )
        encoder = encoder_from_eval_model(model)
        label = DENSE_DATASETS[bench["dataset"]].display_label(bench)
        opts = {
            k: v
            for k, v in dict(spec.tasks[self.name] or {}).items()
            if k not in ("metrics", "metrics_extra")
        }
        # Per-image prediction store plumbing (only when the runner asked for it):
        # top-k from the run config, and an ``image_key`` keyer rel to the data
        # root so records join the detector store (localization/detection_store.py).
        image_keyer = predictions_topk = None
        if records is not None:
            from localization.detection_store import image_key
            data_root = str(cfg.path.data)
            image_keyer = lambda p, _r=data_root: image_key(p, _r)  # noqa: E731
            predictions_topk = int(cfg.predictions.topk)
        task_results = self._run_dense(
            encoder, samples, vocab, label, FeatureCache(), opts,
            records=records, predictions_topk=predictions_topk, image_keyer=image_keyer,
        )

        metrics: dict[str, float] = {}
        notes: list[str] = []
        for tr in task_results:
            prefix = f"{tr.variant}/" if tr.variant else ""
            for key, value in tr.metrics.get(encoder.name, {}).items():
                metrics[f"{prefix}{key}"] = float(value)
            if tr.note:
                notes.append(f"[{tr.variant}] {tr.note}" if tr.variant else tr.note)

        result = make_result(
            self, ds_name, model, spec, cfg,
            n_images=len(samples), score_space=self.score_space, metrics=metrics,
        )
        result["note"] = "\n".join(dict.fromkeys(notes))
        return result

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None) -> list:
        raise NotImplementedError


class RegionRecognitionEval(_DenseBenchTask):
    """Region-pool recognition (region-pool vs candidate labels) — see
    ``evaluation/dense/region_recognition/``.

    Supports both GT geometry (``region_source`` absent / ``"gt"``, the default)
    and PREDICTED regions (SAM3 / OWLv2 detections — ``sam3_vocab_box`` etc.,
    the WiSE-FT rescoring eval). For a predicted source it builds the SAM3 /
    OWLv2-grounding localizers + the shared prediction store ONCE (lazily) and
    reuses them across this run's datasets; a GT-only run never loads either."""

    name = "region_recognition"
    OPTION_KEYS = frozenset(DENSE_TASKS["region_recognition"].option_keys
                           | DENSE_TASKS["region_recognition"].optional_option_keys)
    SUPPORTS_PREDICTIONS = True

    # The SAM3-threshold option keys a predicted region_source needs, forwarded
    # explicitly (never left to the RegionSourceOptions dataclass defaults — a
    # *_vocab_* source must sweep at the SAME acceptance bar the precompute /
    # detector_recognition used or the prediction store silently misses; see
    # evaluation.dense.runner._region_source_opts + the precompute contract).
    _PREDICTED_OPTION_KEYS = (
        "match_iou", "sam_mask_threshold", "sam_score_threshold", "sam_chunk_size",
    )

    # A readout is a ROW property in the unified report (model::readout), so a
    # model-native readout must announce itself in the results.json `readout`
    # field for harvest_region to key its own row — exactly the mechanism the
    # MaskInversion / Alpha-CLIP region-grid exports use (scripts/report_gen/
    # export_maskinversion_to_paper_eval.py writes the SAME kind of field).
    # pool / crop carry NO such field: pool is the report's default readout and
    # crop is harvested from its own tree with a per-root default, so both are
    # left untouched. The label strings are the report's canonical row labels
    # (paper_eval_unified_report.py `_BENCH_READOUTS` values) so a region-grid
    # cell lands on the SAME row as the refexp / LVIS / FG-OVD bench cells of
    # this readout — both bench spellings are those strings VERBATIM ("TextRegion
    # (multi-res + filter)" / "TextRegion (native res, no tricks)"; see
    # paper_eval_unified_report.py:_BENCH_READOUTS), so the region-grid cell keys
    # the identical row as the refexp / LVIS / FG-OVD bench cells.
    _TEXTREGION_READOUT_LABELS = {
        "textregion": "TextRegion (multi-res + filter)",
        "textregion_plain": "TextRegion (native res, no tricks)",
    }

    def run(self, model, ds_name, spec, cfg, *, records=None):
        """Base run, plus the model-native ``readout`` field for a TextRegion row.

        Everything the pooled / crop readouts do is unchanged (they get no
        ``readout`` field); only a ``textregion`` / ``textregion_plain`` run
        stamps the canonical row label so the report harvests it onto its own
        row without an export/merge step.
        """
        result = super().run(model, ds_name, spec, cfg, records=records)
        readout = str((spec.tasks[self.name] or {}).get("readout", "pool"))
        label = self._TEXTREGION_READOUT_LABELS.get(readout)
        if label is not None:
            result["readout"] = label
        return result

    def _ensure_region_machinery(self, region_source: str):
        """Lazily build + cache the localizers and the shared prediction-store
        cache this run needs for a PREDICTED ``region_source``.

        Called once per predicted source; the loaded backends + cache are stashed
        on the task instance (run_eval builds one task and loops its datasets), so
        the multi-GB SAM3 / OWLv2 checkpoints load at most once per run and the
        detector-store RAM cache is shared. Fails fast if the source needs a
        localizer the run config never declared — never silently falls back to GT.
        """
        import torch

        from evaluation.dense.localizers import build_localizers
        from evaluation.dense.region_source import (
            OWLV2_REGION_SOURCES,
            PredictedRegionCache,
            SAM3_REGION_SOURCES,
        )

        cfg = self._run_cfg
        need_sam3 = region_source in SAM3_REGION_SOURCES
        need_owlv2 = region_source in OWLV2_REGION_SOURCES
        enc = cfg.get("encoders")
        if need_sam3 and (enc is None or enc.get("sam3") is None):
            raise RuntimeError(
                f"region_source={region_source!r} needs SAM3 but cfg.encoders.sam3 "
                "is not configured — run this eval via conf/eval/run_region_rescoring.yaml "
                "(or add encoders.sam3.model_id). No silent fallback to GT."
            )
        if need_owlv2 and (enc is None or enc.get("owlv2_grounding") is None):
            raise RuntimeError(
                f"region_source={region_source!r} needs OWLv2 grounding but "
                "cfg.encoders.owlv2_grounding is not configured — run this eval via "
                "conf/eval/run_region_rescoring.yaml (or add encoders.owlv2_grounding."
                "model_id). No silent fallback to GT."
            )

        loc = getattr(self, "_localizers", None)
        have_sam3 = loc is not None and loc.has_sam3
        have_owlv2 = loc is not None and loc.has_owlv2
        if (need_sam3 and not have_sam3) or (need_owlv2 and not have_owlv2):
            # Union with what is already loaded so a mixed-source run only ever
            # grows the bundle; in the normal single-source run this builds once.
            self._localizers = build_localizers(
                cfg, torch.device(str(cfg.models.device)),
                needs=(need_sam3 or have_sam3, need_owlv2 or have_owlv2),
            )

        if getattr(self, "_predicted_cache", None) is None:
            store = None
            # Read-back of the precomputed detector predictions (the SAME store
            # the detector precompute fills). Opened once, only when a
            # predicted source is actually requested — a GT-only run never gets here.
            if bool(cfg.get("use_prediction_store", False)):
                from localization.detection_store import DetectionStore
                store = DetectionStore.open_populated(
                    Path(str(cfg.path.predictions)) / "localization",
                    Path(str(cfg.path.data)),
                )
            self._predicted_cache = PredictedRegionCache(store=store)
        return self._localizers, self._predicted_cache

    def _region_opts(self, opts, vocab, cache):
        """Build the ``RegionSourceOptions`` for this run's ``region_source``.

        GT (absent / ``"gt"``): a plain options bundle, no localizers/store. A
        predicted source: the same bundle ``dense_bench`` builds (mirrors
        ``evaluation.dense.runner._region_source_opts``) — cached localizers +
        predicted cache + this run's FeatureCache + candidate vocab."""
        from evaluation.dense.region_source import RegionSourceOptions

        region_source = str(opts.get("region_source", "gt"))
        if region_source == "gt":
            return RegionSourceOptions()
        missing = [k for k in self._PREDICTED_OPTION_KEYS if k not in opts]
        if missing:
            raise ValueError(
                f"region_source={region_source!r} requires option(s) {missing} in "
                f"the dataset spec's tasks.region_recognition block (no silent "
                f"defaults — see conf/eval/run_region_rescoring.yaml / the precompute "
                f"threshold contract)."
            )
        localizers, predicted_cache = self._ensure_region_machinery(region_source)
        return RegionSourceOptions(
            region_source=region_source,
            match_iou=float(opts["match_iou"]),
            sam_mask_threshold=float(opts["sam_mask_threshold"]),
            sam_score_threshold=float(opts["sam_score_threshold"]),
            sam_chunk_size=int(opts["sam_chunk_size"]),
            localizers=localizers,
            predicted_cache=predicted_cache,
            global_vocab=vocab,
            image_cache=cache,
        )

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        from evaluation.dense.region_recognition import task_region_recognition

        return [task_region_recognition(
            [encoder], samples, label, vocab, cache=cache,
            source=str(opts["source"]),
            mask_threshold=float(opts["mask_threshold"]),
            readout=str(opts.get("readout", "pool")),
            readout_options=opts.get("readout_options"),
            crop_batch_size=int(opts.get("crop_batch_size", 64)),
            viz_examples=0,
            region_opts=self._region_opts(opts, vocab, cache),
            predictions=records,
            predictions_topk=int(predictions_topk) if predictions_topk else 5,
            image_keyer=image_keyer,
            token_batch_size=int(OmegaConf.select(
                self._run_cfg, "token_batch_size", default=32)),
        )]


class DetectionEval(_DenseBenchTask):
    """OWL open-vocab detection (grounding recall@k + COCO mAP) — see
    ``evaluation/dense/detection/``. Requires an OWL detection head
    (``supports`` fails fast otherwise). The dense-bench-only OWLv2 reference
    column is not available here — it is its own model, not this run's."""

    name = "detection"
    OPTION_KEYS = frozenset(DENSE_TASKS["detection"].option_keys
                           | DENSE_TASKS["detection"].optional_option_keys)

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        from evaluation.dense.detection import task_owl_localization

        return [task_owl_localization(
            [encoder], samples, label, vocab, cache=cache,
            top_k=int(opts["top_k"]), iou_thr=float(opts["iou_thr"]),
            detection_score=str(opts["detection_score"]),
            viz_examples=0,
        )]


class ZeroshotSegmentationEval(_DenseBenchTask):
    """Zero-shot segmentation from dense features — see
    ``evaluation/dense/zeroshot_segmentation/``. One run covers every
    requested readout ``mode``; metric keys are prefixed ``<mode>/``."""

    name = "zeroshot_segmentation"
    OPTION_KEYS = frozenset(DENSE_TASKS["zeroshot_segmentation"].option_keys
                           | DENSE_TASKS["zeroshot_segmentation"].optional_option_keys)
    score_space = "cosine"

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        from evaluation.dense.zeroshot_segmentation import task_zeroshot_segmentation

        return [
            task_zeroshot_segmentation(
                [encoder], samples, label, cache=cache,
                n_thresholds=int(opts["n_thresholds"]),
                threshold_split=float(opts["threshold_split"]),
                viz_examples=0, mode=str(mode),
            )
            for mode in opts["modes"]
        ]


class MaskedClassificationEval(_DenseBenchTask):
    """ImageNet-S masked classification (Alpha-CLIP Table-3 head-to-head) — see
    ``evaluation/dense/imagenet_s/``.

    Fans out to ONE result per conditioning/readout row (``variant`` = method),
    so the flattened metrics read ``mask_map/top1_macro``, ``box_map/top1_macro``,
    … Note ``mask_map`` IS map-head mask region pooling — the same readout
    ``region_recognition`` applies to COCO/SACo, here over ImageNet-S's merged GT
    foreground; the other rows are the controlled ablation around it.

    Headline metric is ``top1_macro`` (mean per-class accuracy): ImageNet-S919's
    per-class validation counts are unequal, so micro over-weights the common
    classes. ``top1_micro`` is reported alongside.
    """

    name = "masked_classification"
    OPTION_KEYS = frozenset(DENSE_TASKS["masked_classification"].option_keys
                           | DENSE_TASKS["masked_classification"].optional_option_keys)

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        # Reuse dense_bench's own adapter (it owns the 919-wnid lookup + the
        # per-class / per-prediction dump routing) instead of restating it; it
        # reads only the ctx fields set below. viz_examples is 0 on the task
        # runner path (no HTML report to illustrate), merged in without mutating
        # the run config.
        from types import SimpleNamespace

        from evaluation.dense.imagenet_s import run_masked_classification

        ctx = SimpleNamespace(
            encoders=[encoder], samples=samples, label=label, vocab=vocab,
            cache=cache,
            cfg=OmegaConf.merge(self._run_cfg, {"viz_examples": 0}),
        )
        return run_masked_classification(opts, ctx)


class RegionMultilabelEval(_DenseBenchTask):
    """Region-level multilabel, byte-identical to training ``val/mlc`` — see
    ``evaluation/dense/multilabel/region_runner.py``."""

    name = "region_multilabel"
    OPTION_KEYS = frozenset(DENSE_TASKS["region_multilabel"].option_keys
                           | DENSE_TASKS["region_multilabel"].optional_option_keys)

    def _run_dense(self, encoder, samples, vocab, label, cache, opts,
                   *, records=None, predictions_topk=None, image_keyer=None):
        from evaluation.dense.multilabel import task_region_multilabel

        return [task_region_multilabel(
            [encoder], samples, label, cache=cache,
            source=str(opts["source"]),
            mask_threshold=float(opts["mask_threshold"]),
            thresholds=tuple(float(t) for t in opts["thresholds"]),
        )]
