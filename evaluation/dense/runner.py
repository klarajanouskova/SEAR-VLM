"""The benchmark driver: run the declared task×dataset matrix over encoders.

:func:`run_benchmarks` iterates ``cfg.benchmarks`` (validated by
:func:`evaluation.dense.config.validate_eval_config`), loads each dataset once
via the shared :func:`evaluation.dense.samples.load_benchmark_dataset`, filters
the encoder columns per task by capability
(:data:`~evaluation.dense.config.TASK_CAPABILITY` — e.g. the OWLv2 seg encoder
only supports the dense-seg surface), and dispatches to the per-task runners.
A requested task that no loaded encoder can serve raises — a benchmark entry is
a promise of a result column, not a hint.

Task order, mask consumption, and dispatch all derive from the
:data:`~evaluation.dense.config.TASKS` registry; there is no hand-kept parallel
list to drift.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from evaluation.dense.cache import FeatureCache
from evaluation.dense.config import (
    DATASETS,
    TASK_CAPABILITY,
    TASKS,
    check_encoder_readout_support,
    effective_task_options,
)
from evaluation.dense.detection import task_owl_localization
from evaluation.dense.detector_recognition import task_detector_recognition
from evaluation.dense.localizers import Localizers
from evaluation.dense.multilabel import task_multilabel, task_region_multilabel
from evaluation.dense.region_recognition import task_region_recognition
from evaluation.dense.region_source import PredictedRegionCache, RegionSourceOptions
from evaluation.dense.results import TaskResult
from evaluation.dense.samples import load_benchmark_dataset
from evaluation.dense.zeroshot_segmentation import task_zeroshot_segmentation

logger = logging.getLogger(__name__)


def _load_benchmark(bench, data_root: Path, *, default_limit: int, seed: int):
    """Load one benchmark entry's dataset → ``(label, samples, vocab)``."""
    ds = str(bench["dataset"])
    limit = int(bench.get("limit", default_limit))
    load_masks = any(TASKS[t].consumes_masks for t in bench["tasks"])
    samples, vocab = load_benchmark_dataset(
        bench, data_root, limit=limit, seed=seed, load_masks=load_masks,
    )
    label = DATASETS[ds].display_label(bench)
    logger.info("%s: %d images, %d instances, vocab=%d", label, len(samples),
                sum(len(s.instances) for s in samples), len(vocab))
    return label, samples, vocab


@dataclass
class _TaskCtx:
    """Everything a per-task runner needs for one benchmark entry."""

    encoders: list
    samples: list
    label: str
    vocab: list
    cache: FeatureCache
    cfg: object
    owlv2: object                        # Owlv2Reference (detection-table column) or None
    localizers: Localizers               # SAM3 / OWLv2-grounding handles (region_source, detector_recognition)
    predicted_cache: PredictedRegionCache  # region_source resolution cache (shared across this entry's tasks)
    save_failures_dir: Path | None = None  # per-instance JSONL sidecar dir (None = don't write; see run_benchmarks)
    predictions: object | None = None      # DenseBenchPredictions sink (None = don't record; see evaluation.dense.predictions_sink)

    def open_predictions(self, task: str, encoder: str, **kw) -> list | None:
        """Per-image record list for one output cell, or ``None`` when the run
        did not ask for prediction persistence.

        Thin forwarder so a task runner never has to null-check the sink itself:
        ``recs = ctx.open_predictions("lvis_region_recognition", enc.name, ...)``
        then ``if recs is not None: recs.append(...)``. ``dataset``/``split`` and
        the entry's dataset key default to this benchmark entry's, which is what
        every in-tree caller wants.
        """
        if self.predictions is None:
            return None
        kw.setdefault("dataset", self.label)
        kw.setdefault("dataset_key", getattr(self, "dataset_key", "") or self.label)
        return self.predictions.open(task=task, encoder=encoder, **kw)

    @property
    def predictions_topk(self) -> int:
        """How many scores per record the sink keeps (see the ``predictions_topk``
        knob); 5 when nothing is being recorded, so a runner can pass it
        unconditionally."""
        return 5 if self.predictions is None else int(self.predictions.topk)


# --------------------------------------------------------------------------- #
# Per-task dispatch — one small adapter each (owns its per-task quirks: the seg
# `modes` fan-out, the OWLv2 reference-column merge). Registered by task key;
# `_TASK_RUNNERS` is asserted below to cover exactly the `TASKS` registry.
# --------------------------------------------------------------------------- #

def _region_source_opts(opts, ctx: _TaskCtx) -> RegionSourceOptions:
    """Build the shared region_source knob bundle for region_recognition /
    region_multilabel (see evaluation.dense.region_source)."""
    return RegionSourceOptions(
        region_source=str(opts["region_source"]),
        match_iou=float(opts["match_iou"]),
        sam_mask_threshold=float(opts["sam_mask_threshold"]),
        # Must be forwarded, not left to the dataclass defaults: sam3_vocab_box/
        # sam3_vocab_mask re-score the SAME SAM3 detections detector_recognition
        # grades, so both consumers have to run the text sweep at the same
        # acceptance bar and batch size or the "identical localized subset"
        # guarantee (the entire basis of that comparison) silently breaks.
        sam_score_threshold=float(opts["sam_score_threshold"]),
        sam_chunk_size=int(opts["sam_chunk_size"]),
        localizers=ctx.localizers,
        predicted_cache=ctx.predicted_cache,
        global_vocab=ctx.vocab,
        image_cache=ctx.cache,
    )


def _run_region_recognition(opts, ctx: _TaskCtx) -> list[TaskResult]:
    return [task_region_recognition(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        source=str(opts["source"]), mask_threshold=float(opts["mask_threshold"]),
        # OPTIONAL task keys (see the TaskSpec): absent means the documented
        # defaults — this used to drop them on the floor, so a config asking for
        # readout=crop/value_pool silently ran (and was labelled as) "pool".
        readout=str(opts.get("readout", "pool")),
        crop_batch_size=int(opts.get("crop_batch_size", 64)),
        viz_examples=int(ctx.cfg.viz_examples),
        region_opts=_region_source_opts(opts, ctx),
        save_failures_dir=ctx.save_failures_dir,
    )]


def _run_detection(opts, ctx: _TaskCtx) -> list[TaskResult]:
    detection_score = str(opts["detection_score"])
    res = task_owl_localization(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        top_k=int(opts["top_k"]), iou_thr=float(opts["iou_thr"]),
        detection_score=detection_score,
        viz_examples=int(ctx.cfg.viz_examples),
    )
    if ctx.owlv2 is not None:
        # Merge the off-the-shelf OWLv2 reference as another column in the same
        # table (same samples / candidates / GT / accumulator / score rule).
        from evaluation.dense.detection.owlv2_ref import eval_owlv2_localization
        logger.info("OWLv2 reference (%s) on %s …", ctx.owlv2.name, ctx.label)
        res.metrics[ctx.owlv2.name] = eval_owlv2_localization(
            ctx.owlv2, ctx.samples, ctx.vocab,
            top_k=int(opts["top_k"]), iou_thr=float(opts["iou_thr"]),
            detection_score=detection_score,
        )
    return [res]


def _run_zeroshot_segmentation(opts, ctx: _TaskCtx) -> list[TaskResult]:
    return [
        task_zeroshot_segmentation(
            ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
            n_thresholds=int(opts["n_thresholds"]),
            threshold_split=float(opts["threshold_split"]),
            viz_examples=int(ctx.cfg.viz_examples), mode=str(mode),
        )
        for mode in opts["modes"]
    ]


def _run_region_multilabel(opts, ctx: _TaskCtx) -> list[TaskResult]:
    return [task_region_multilabel(
        ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
        source=str(opts["source"]), mask_threshold=float(opts["mask_threshold"]),
        thresholds=tuple(float(t) for t in opts["thresholds"]),
        region_opts=_region_source_opts(opts, ctx),
    )]


def _run_multilabel(opts, ctx: _TaskCtx) -> list[TaskResult]:
    return [task_multilabel(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        viz_examples=int(ctx.cfg.viz_examples),
    )]


def _run_detector_recognition(opts, ctx: _TaskCtx) -> list[TaskResult]:
    # No encoder surface needed (see config._no_encoder_needed) — ctx.encoders
    # is deliberately unused here; the "columns" are detector names, not
    # DenseEncoder instances.
    return task_detector_recognition(
        ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache, localizers=ctx.localizers,
        predicted_cache=ctx.predicted_cache,
        detectors=[str(d) for d in opts["detectors"]],
        match_iou=float(opts["match_iou"]),
        sam_score_threshold=float(opts["sam_score_threshold"]),
        sam_mask_threshold=float(opts["sam_mask_threshold"]),
        sam_chunk_size=int(opts["sam_chunk_size"]),
        viz_examples=int(ctx.cfg.viz_examples),
        save_failures_dir=ctx.save_failures_dir,
    )


_TASK_RUNNERS: dict[str, Callable[[object, _TaskCtx], list[TaskResult]]] = {
    "region_recognition": _run_region_recognition,
    "detection": _run_detection,
    "zeroshot_segmentation": _run_zeroshot_segmentation,
    "region_multilabel": _run_region_multilabel,
    "multilabel": _run_multilabel,
    "detector_recognition": _run_detector_recognition,
}


# --------------------------------------------------------------------------- #
# Referring-expression task runners (loaders/tasks in evaluation/dense/refexp/).
# Each lazy-imports its runner module so the shared import block above stays
# owl-only; both are registered into ``_TASK_RUNNERS`` so the drift assert below
# stays exact.
# --------------------------------------------------------------------------- #

def _run_refexp_rec(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """Protocol A — zero-shot REC (evaluation/dense/refexp/). Lazy import keeps
    the shared import block untouched; fans out to one result per candidate
    source (gt / mattnet proposals). The entry function forwards the prediction
    sink off the ``ctx`` it already receives."""
    from evaluation.dense.refexp.rec_runner import run_refexp_rec_entry

    return run_refexp_rec_entry(opts, ctx)


def _run_refexp_mask_cls(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """Protocol B — mask classification, MaskInversion protocol (refexp/). The
    entry function forwards the prediction sink off the ``ctx`` it receives."""
    from evaluation.dense.refexp.mask_cls_runner import run_refexp_mask_cls_entry

    return run_refexp_mask_cls_entry(opts, ctx)


_TASK_RUNNERS["refexp_rec"] = _run_refexp_rec
_TASK_RUNNERS["refexp_mask_cls"] = _run_refexp_mask_cls


# --------------------------------------------------------------------------- #
# LVIS v1 macro region-recognition (loader/task in evaluation/dense/lvis/).
# --------------------------------------------------------------------------- #

def _run_lvis_region_recognition(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """LVIS zero-shot region classification (evaluation/dense/lvis/).

    Lazy import keeps the shared import block untouched; the task fans out to
    one result per conditioning source (box/mask) plus the patches-per-region
    histogram sanity results.
    """
    from evaluation.dense.lvis import task_lvis_region_recognition

    return task_lvis_region_recognition(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        sources=[str(s) for s in opts["sources"]],
        mask_threshold=float(opts["mask_threshold"]),
        keep_parenthetical=bool(opts["keep_parenthetical"]),
        template=str(opts["template"]),
        baselines=[str(b) for b in opts["baselines"]],
        viz_examples=int(ctx.cfg.viz_examples),
        open_predictions=ctx.open_predictions, predictions_topk=ctx.predictions_topk,
        readout_options=opts.get("readout_options"),
    )


_TASK_RUNNERS["lvis_region_recognition"] = _run_lvis_region_recognition


# --------------------------------------------------------------------------- #
# FG-OVD fine-grained caption ranking (loader/task in evaluation/dense/fg_ovd/).
# --------------------------------------------------------------------------- #

def _run_fg_ovd_ranking(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """FG-OVD fine-grained caption ranking (evaluation/dense/fg_ovd/).

    Lazy import keeps the shared import block untouched; the task fans out to one
    result per conditioning source (box/mask), each table carrying per-track rows
    plus a macro-over-tracks row per encoder.
    """
    from evaluation.dense.fg_ovd import task_fg_ovd_ranking

    return task_fg_ovd_ranking(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        sources=[str(s) for s in opts["sources"]],
        mask_threshold=float(opts["mask_threshold"]),
        template=str(opts["template"]),
        # Optional readout axis (default: the historical region_pool) — see the
        # task spec's optional_option_keys.
        readouts=([str(r) for r in opts["readouts"]] if opts.get("readouts") else None),
        viz_examples=int(ctx.cfg.viz_examples),
        open_predictions=ctx.open_predictions, predictions_topk=ctx.predictions_topk,
        readout_options=opts.get("readout_options"),
    )


_TASK_RUNNERS["fg_ovd_ranking"] = _run_fg_ovd_ranking


# --------------------------------------------------------------------------- #
# Open-vocab semantic-segmentation task runners (tasks in evaluation/dense/ovseg/).
# Each lazy-imports its protocol module so the shared import block above stays
# owl-only; all three register into ``_TASK_RUNNERS`` so the drift assert stays
# exact.
# --------------------------------------------------------------------------- #

def _run_seg_gtmask_retrieval(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """Semseg Protocol B — GT-mask class retrieval (evaluation/dense/ovseg/).
    Lazy import keeps the shared import block untouched."""
    from evaluation.dense.ovseg.retrieval import task_seg_gtmask_retrieval

    return [task_seg_gtmask_retrieval(
        ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
        mask_threshold=float(opts["mask_threshold"]),
        readouts=[str(r) for r in opts["readouts"]] if "readouts" in opts else None,
        viz_examples=int(ctx.cfg.viz_examples),
        open_predictions=ctx.open_predictions, predictions_topk=ctx.predictions_topk,
        readout_options=opts.get("readout_options"),
    )]


def _run_patchtext_seg(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """Semseg Protocol C — patch-text argmax mIoU (evaluation/dense/ovseg/)."""
    from evaluation.dense.ovseg.patchtext import task_patchtext_seg

    return [task_patchtext_seg(
        ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
        sliding_window=bool(opts["sliding_window"]),
        prob_thd=float(opts["prob_thd"]),
        viz_examples=int(ctx.cfg.viz_examples),
        # No predictions_topk: seg records are sparse confusion rows, not top-k.
        open_predictions=ctx.open_predictions,
    )]


def _run_ovseg_regions(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """Semseg Protocol A — SAM2.1 region tokens (evaluation/dense/ovseg/).
    Fans out to one result per conditioning mode (mask / box ablation rows);
    SAM proposals are cached under ``<path.out>/ovseg_sam_cache``."""
    import torch

    from evaluation.dense.ovseg.regions import task_ovseg_regions

    return [
        task_ovseg_regions(
            ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
            sam=dict(opts["sam"]),
            sam_cache_root=Path(ctx.cfg.path.out) / "ovseg_sam_cache",
            device=torch.device(str(ctx.cfg.models.device)),
            conditioning=str(cond),
            mask_threshold=float(opts["mask_threshold"]),
            region_logit_scale=float(opts["region_logit_scale"]),
            prob_thd=float(opts["prob_thd"]),
            multi_resolution=bool(opts["multi_resolution"]),
            global_patch_filter=bool(opts["global_patch_filter"]),
            global_patch_threshold=float(opts["global_patch_threshold"]),
            viz_examples=int(ctx.cfg.viz_examples),
            # No predictions_topk: seg records are sparse confusion rows, not top-k.
            # Each fan-out call opens its own cell keyed by `cond`.
            open_predictions=ctx.open_predictions,
        )
        for cond in opts["conditioning"]
    ]


_TASK_RUNNERS["seg_gtmask_retrieval"] = _run_seg_gtmask_retrieval
_TASK_RUNNERS["patchtext_seg"] = _run_patchtext_seg
_TASK_RUNNERS["ovseg_regions"] = _run_ovseg_regions


def _run_attribute_recognition(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """VG attribute grounding (evaluation/dense/visual_genome/)."""
    from evaluation.dense.visual_genome import task_attribute_recognition

    return [task_attribute_recognition(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        families=[str(f) for f in opts["families"]],
        template=str(opts["template"]),
        viz_examples=int(ctx.cfg.viz_examples),
    )]


def _run_region_caption(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """VG within-image region↔phrase retrieval (evaluation/dense/visual_genome/)."""
    from evaluation.dense.visual_genome import task_region_caption

    return [task_region_caption(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        viz_examples=int(ctx.cfg.viz_examples),
    )]


_TASK_RUNNERS["attribute_recognition"] = _run_attribute_recognition
_TASK_RUNNERS["region_caption"] = _run_region_caption


def _run_masked_classification(opts, ctx: _TaskCtx) -> list[TaskResult]:
    """ImageNet-S masked classification (evaluation/dense/imagenet_s/).

    Lazy import keeps the shared import block untouched. The opts unpacking +
    per-class-dump routing live in the subpackage's own adapter (it needs the
    919-wnid list and the report dir), so only this registration is shared.
    The task fans out to one result per conditioning/readout row (variant =
    method).
    """
    from evaluation.dense.imagenet_s import run_masked_classification

    return run_masked_classification(opts, ctx)


_TASK_RUNNERS["masked_classification"] = _run_masked_classification


def run_benchmarks(
    cfg, encoders: list, *, owlv2=None, localizers: Localizers | None = None,
    save_failures_dir: Path | None = None, detection_store=None, load=None, pixel_cache=None,
    predictions=None,
) -> list[TaskResult]:
    """Run every task of every benchmark entry; returns the flat result list.

    ``encoders`` are the built columns (base + finetuned + duck-typed extras);
    per task they are filtered by capability, and a requested task with no
    capable encoder raises (fail-fast — don't ship a report missing a promised
    column). ``owlv2`` is the off-the-shelf OWLv2 REFERENCE DETECTOR merged
    into the ``detection`` table (unchanged); ``localizers`` is the SAM3 /
    OWLv2-grounding handle bundle (:mod:`evaluation.dense.localizers`) that
    predicted ``region_source`` resolution and ``detector_recognition`` share —
    independent of ``owlv2`` (a different OWLv2 role; see that module's
    docstring). Both default to "not built" so a config that never asks for
    them never needs to have loaded anything.

    ``save_failures_dir``: forwarded verbatim to ``region_recognition``'s and
    ``detector_recognition``'s task runners (see ``scripts/eval/dense_bench.py``'s
    ``save_failures`` config knob and :mod:`evaluation.dense.failures`) — the
    directory each writes its per-instance JSONL sidecar(s) under. ``None``
    (the default) writes nothing, at zero extra cost.

    ``detection_store``: optional persistent, shareable
    :class:`localization.detection_store.DetectionStore` (see
    ``scripts/eval/dense_bench.py``'s ``use_prediction_store`` knob). Handed to
    the run-wide :class:`PredictedRegionCache` so the SAM3/OWLv2 sweeps behind
    ``detector_recognition`` and the predicted region sources are read from /
    written through to disk and survive across runs. ``None`` = RAM only.

    ``predictions``: optional run-wide
    :class:`~evaluation.dense.predictions_sink.DenseBenchPredictions` — the
    per-image record sink (``scripts/eval/dense_bench.py``'s ``save_predictions``
    knob). Reachable from a task runner as ``ctx.open_predictions(...)``; ``None``
    (the default) records nothing, at zero extra cost. Distinct from
    ``save_failures_dir``, which keeps only the *wrong* instances of two tasks;
    this keeps every scored unit of every task that opts in.

    ``load`` overrides the dataset loader (same signature as
    :func:`_load_benchmark`). The in-training dev validation
    (:mod:`finetune.dense_val`) passes a memoising one: it calls this at every
    eval, and re-parsing the annotation JSONs each time would dwarf the forwards.
    Offline runs leave it ``None`` and load once anyway.

    ``pixel_cache`` is a caller-owned dict for the transformed pixel tensors. The
    dev validation passes a persistent one so the JPEG decode + resize (invariant
    across evals) runs once per image for the whole run; only the ViT forward is
    recomputed. Offline runs leave it ``None`` → a fresh per-entry cache, keeping
    peak RAM at one dataset's pixels.
    """
    # Readout capability FIRST: before the first annotation JSON is parsed and
    # long before the first forward. `validate_eval_config` cannot do this (it
    # runs before any encoder exists — capability is a property of the built
    # column, see check_encoder_readout_support), so this is the earliest point
    # at which "column X cannot serve readout Y" is knowable. It used to be
    # discovered by crashing mid-run, one loaded model and thousands of scored
    # images in. It also returns the readouts each readout-axis task runs for
    # THIS run (after `readouts_filter` and `unsupported_readouts: skip`), and
    # the task runners below receive exactly that list, so a skipped readout is
    # neither computed nor reported.
    readout_plan = check_encoder_readout_support(cfg, encoders)
    localizers = localizers if localizers is not None else Localizers()
    data_root = Path(cfg.path.data)
    load = load or _load_benchmark
    results: list[TaskResult] = []
    # ONE PredictedRegionCache for the whole run — deliberately NOT per benchmark
    # entry (see PredictedRegionCache's docstring). The region-source ladder is
    # naturally written as one entry per (dataset, region_source), so a per-entry
    # cache would share nothing across the ladder and SAM3's text sweep — the
    # dominant cost, ~9.7 s/image at 1000-way on ReImageNet — would be paid once
    # for detector_recognition, again for sam3_vocab_box and a third time for
    # sam3_vocab_mask. Run-wide, it is paid ONCE. Safe because every key is complete
    # (image path + candidate set + thresholds), so no two entries can collide.
    predicted_cache = PredictedRegionCache(store=detection_store)
    for bench_idx, bench in enumerate(cfg.benchmarks):
        label, samples, vocab = load(
            bench, data_root, default_limit=int(cfg.limit), seed=int(cfg.seed),
        )
        dataset_key = str(bench["dataset"])
        # FeatureCache, by contrast, stays PER ENTRY (correctness comes from its
        # image_path keying, this is for memory): it holds decoded pixels and
        # encoder tokens, so peak RAM stays at one dataset's worth instead of the
        # whole matrix's. Hoisting it would blow up memory; hoisting the predicted
        # cache above only holds boxes/masks and buys back GPU-hours.
        # ``pixel_cache``, when the caller (the in-training dev validation)
        # supplies one, persists the (encoder, image) pixel tensors across
        # entries/evals; without it a fresh dict caps peak RAM at one dataset's.
        cache = FeatureCache(pixel_cache=pixel_cache)
        tasks = bench["tasks"]
        for name in TASKS:  # canonical execution/report order (registry order)
            if name not in tasks:
                continue
            capable = [e for e in encoders if TASK_CAPABILITY[name](e)]
            if not capable:
                raise RuntimeError(
                    f"benchmark {label}: task {name!r} requested but none of the "
                    f"loaded encoders supports it ({[e.name for e in encoders]})."
                )
            if len(capable) < len(encoders):
                logger.info("%s/%s: running on %d/%d capable encoders (%s)",
                            label, name, len(capable), len(encoders),
                            ", ".join(e.name for e in capable))
            ctx = _TaskCtx(encoders=capable, samples=samples, label=label,
                           vocab=vocab, cache=cache, cfg=cfg, owlv2=owlv2,
                           localizers=localizers, predicted_cache=predicted_cache,
                           save_failures_dir=save_failures_dir,
                           predictions=predictions)
            ctx.dataset_key = dataset_key
            t0 = time.perf_counter()
            opts = tasks[name]
            if (bench_idx, name) in readout_plan:
                opts = effective_task_options(name, opts, readout_plan[(bench_idx, name)])
            task_results = _TASK_RUNNERS[name](opts, ctx)
            elapsed = time.perf_counter() - t0
            for tr in task_results:  # stamp the task's wall-clock on each variant row
                tr.seconds = elapsed
                tr.dataset_key = dataset_key
            logger.info("%s/%s: %.1fs (%d result row%s)", label, name, elapsed,
                        len(task_results), "" if len(task_results) == 1 else "s")
            results += task_results
    return results


assert set(_TASK_RUNNERS) == set(TASKS), "runner/task registry drift"
