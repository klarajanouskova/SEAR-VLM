"""``detector_recognition``: an open-vocab detector used as a per-object
recognizer — NO SigLIP encoder involved at all.

For each GT instance, the detector is prompted with the image's own candidate
labels (``sample.candidate_labels(vocab)`` — the benchmark's vocabulary, never
a hardcoded class list). Its highest-scoring detection whose IoU against the
GT box clears ``match_iou`` (ties broken by higher IoU) becomes the
prediction; the detection's own predicted class is what gets scored, so this
is a genuine recognition test (a well-localized-but-wrong-class detection is
still wrong), not an oracle box-in/label-out probe. No matching detection ->
prediction ``None`` (wrong) but recorded as a "localization failure" — see
:mod:`evaluation.dense.detector_recognition.metrics`.

Two backends (:mod:`localization.sam3` / :mod:`localization.owlv2` — NOT
:mod:`evaluation.dense.detection.owlv2_ref`, the HF reference merged into the
``detection`` task's table):

- ``"sam3"``  — one vision-encoder pass (:func:`localization.sam3.encode_image`)
  + :func:`localization.sam3.run_sam3_text_batch` over the candidate labels,
  chunked (``sam_chunk_size``): SAM3's text tower is cheap per prompt, but
  feeding hundreds of candidates as one giant batch can blow up activation
  memory, so candidates are grouped into fixed-size chunks, each one model
  forward reusing the same cached vision embeddings.
- ``"owlv2"`` — :func:`localization.owlv2.run_owlv2_grounding`: ONE forward
  producing class-agnostic proposal boxes x the full query-score matrix; each
  proposal's "detection" is its own arg-max-scoring query (mirroring how
  :class:`evaluation.metrics.detection.OwlEvalAccumulator` turns OWLv2's
  box-x-query matrix into one detection per box for mAP).

Every detection from every candidate-label prompt is a candidate match for
EVERY GT instance of that image (not just the instance whose own label
happens to match) — a wrong-label-but-overlapping detection can still win the
match if it out-scores everything else, which is exactly the failure mode
this task is designed to expose.

:func:`sam3_candidate_detections` and :func:`match_gt_detection` are shared
with :mod:`evaluation.dense.region_source` — its ``sam3_vocab_box`` /
``sam3_vocab_mask`` region sources re-score SAM3's OWN text-prompted detections
(the same ones this task grades) with region pooling instead of trusting
SAM3's own predicted label. Factoring the "detect over every candidate label"
step and the "pick the matching detection" step into these two functions
(rather than letting each consumer re-implement them) guarantees the two can
never diverge in prompts, thresholds, or matching rule — the localized subset
``sam3_vocab_box``/``sam3_vocab_mask`` scores their ``region_top1_among_localized``
metric on is then IDENTICAL to the subset this task's ``acc_among_localized``
is computed on, which is the entire point of that comparison.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache
from evaluation.dense.detector_recognition.metrics import DetectorRecognitionMeter
from evaluation.dense.failures import slug, write_failure_jsonl
from evaluation.dense.localizers import Localizers
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample, GTInstance
from localization import boxes_iou

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class Detection:
    """One scored detector output.

    ``mask`` is the detector's OWN segmentation mask in the original image
    frame (bool ``(H, W)`` or ``None``) — populated for SAM3's text path
    (:func:`sam3_candidate_detections`; SAM3 always segments, never just boxes)
    and always ``None`` for OWLv2 grounding (:func:`_owlv2_detections`, boxes
    only). ``eq=False``: instances carry a numpy array, whose ``==`` is
    elementwise and not what a dataclass-generated ``__eq__`` should do with it.
    """

    box_xyxy: tuple[float, float, float, float]
    score: float
    label: str
    mask: np.ndarray | None = None


_DETECTOR_NAMES = ("sam3", "owlv2")


def _gt_box_xyxy_px(instance: GTInstance, width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = instance.box_xywh_norm
    return (x * width, y * height, (x + w) * width, (y + h) * height)


def sam3_candidate_detections(
    localizers: Localizers, image, candidates: list[str], *,
    sam_score_threshold: float, sam_mask_threshold: float, sam_chunk_size: int,
    context: str = "detector_recognition detector='sam3'",
) -> list[Detection]:
    """SAM3 text-prompted detection over EVERY candidate label, for one image.

    One vision-encoder pass (:func:`~localization.sam3.encode_image`) +
    chunked :func:`~localization.sam3.run_sam3_text_batch` calls — see the
    module docstring. Shared verbatim by :func:`task_detector_recognition`
    (the ``"sam3"`` detector column) and
    :mod:`evaluation.dense.region_source`'s ``sam3_vocab_box``/``sam3_vocab_mask``
    region sources, so both are guaranteed to run SAM3 with identical prompts,
    thresholds and chunking — they can never silently diverge. ``context``
    only changes the error message if SAM3 was not built.
    """
    localizers.require_sam3(context)
    from localization.sam3 import encode_image, run_sam3_text_batch

    vision_embeds, original_sizes = encode_image(
        localizers.sam3_processor, localizers.sam3_model, image, localizers.sam3_device,
    )
    detections: list[Detection] = []
    for i in range(0, len(candidates), sam_chunk_size):
        chunk = candidates[i:i + sam_chunk_size]
        per_prompt = run_sam3_text_batch(
            localizers.sam3_processor, localizers.sam3_model, vision_embeds, original_sizes,
            chunk, localizers.sam3_device, threshold=sam_score_threshold, mask_threshold=sam_mask_threshold,
        )
        for label, segments in zip(chunk, per_prompt):
            detections.extend(
                Detection(box_xyxy=seg["bbox"], score=float(seg["score"]), label=label, mask=seg["mask"])
                for seg in segments
            )
    return detections


def sam3_detect_config(
    localizers: Localizers, *, sam_score_threshold: float, sam_mask_threshold: float,
) -> dict:
    """The RESULT-AFFECTING SAM3 sweep knobs, as the persistent
    :class:`localization.detection_store.DetectionStore` validation dict.

    ``sam_chunk_size`` is deliberately absent: a pure batching detail that
    cannot change the detections (the store records it for information only).
    """
    return {
        "model_id": localizers.sam3_model_id,
        "sam_score_threshold": float(sam_score_threshold),
        "sam_mask_threshold": float(sam_mask_threshold),
    }


def owlv2_detect_config(localizers: Localizers) -> dict:
    """The RESULT-AFFECTING OWLv2 grounding knobs (store validation dict)."""
    return {
        "model_id": localizers.owlv2_model_id,
        "objectness_top_k": int(localizers.owlv2_objectness_top_k),
        "nms_iou": float(localizers.owlv2_nms_iou),
    }


def cached_sam3_detections(
    localizers: Localizers, image, uid: str, candidates: list[str], *,
    cache, sam_score_threshold: float, sam_mask_threshold: float, sam_chunk_size: int,
    context: str = "detector_recognition detector='sam3'",
) -> list[Detection]:
    """:func:`sam3_candidate_detections`, memoized in a
    :class:`~evaluation.dense.region_source.PredictedRegionCache`.

    THE entry point for the SAM3 sweep — used by this task's ``sam3`` column and by
    ``region_source``'s ``sam3_vocab_box``/``sam3_vocab_mask``. Both hit the same key
    ``(uid, candidates, thresholds)``, so the sweep runs ONCE per image no matter
    how many consumers want it, and they are provably grading the same detections.
    Without this the ladder config (one benchmark entry per region_source) would
    pay SAM3's ~9.7 s/image 1000-way sweep three times over on ReImageNet.

    When ``cache`` carries a persistent ``store``
    (:class:`localization.detection_store.DetectionStore`), that store is the
    layer BEHIND the RAM cache: RAM hit → return; else store hit (validated by
    candidate hash + thresholds) → populate RAM + return; else compute → RAM +
    write-through. The detector precompute and
    eval both funnel through here, so they can never diverge.

    ``cache=None`` simply means no memoization (every call recomputes).
    """
    if cache is None:
        return sam3_candidate_detections(
            localizers, image, candidates, sam_score_threshold=sam_score_threshold,
            sam_mask_threshold=sam_mask_threshold, sam_chunk_size=sam_chunk_size,
            context=context,
        )
    detect_key = (sam_score_threshold, sam_mask_threshold, sam_chunk_size)
    hit = cache.sam3_detections(uid, candidates, detect_key)
    if hit is not None:
        return hit
    store = cache.store
    detect_config = (sam3_detect_config(
        localizers, sam_score_threshold=sam_score_threshold,
        sam_mask_threshold=sam_mask_threshold,
    ) if store is not None else None)
    if store is not None:
        stored = store.lookup(uid, candidates, detector="sam3", detect_config=detect_config)
        if stored is not None:
            cache.set_sam3_detections(uid, candidates, detect_key, stored)
            return stored
    detections = sam3_candidate_detections(
        localizers, image, candidates, sam_score_threshold=sam_score_threshold,
        sam_mask_threshold=sam_mask_threshold, sam_chunk_size=sam_chunk_size,
        context=context,
    )
    cache.set_sam3_detections(uid, candidates, detect_key, detections)
    if store is not None:
        store.write(uid, tuple(image.size), candidates, detector="sam3",
                    detect_config=detect_config, detections=detections,
                    sam_chunk_size=sam_chunk_size)
    return detections


def _detections_from_grounding(
    boxes_xyxy, scores, candidates: list[str],
) -> list[Detection]:
    """One detection per proposal box: its own arg-max-scoring query.

    Mirrors how :class:`evaluation.metrics.detection.OwlEvalAccumulator` turns
    OWLv2's box x query score matrix into one detection per box for mAP.
    """
    detections: list[Detection] = []
    for box, row in zip(boxes_xyxy, scores):
        q = int(row.argmax())
        detections.append(Detection(box_xyxy=tuple(float(v) for v in box), score=float(row[q]), label=candidates[q]))
    return detections


def cached_owlv2_detections(
    localizers: Localizers, image, uid: str, candidates: list[str], *,
    cache, context: str = "detector_recognition detector='owlv2'",
) -> list[Detection]:
    """OWLv2 grounding as a list of :class:`Detection` (one per box, its arg-max
    query), memoized in a
    :class:`~evaluation.dense.region_source.PredictedRegionCache`.

    THE entry point for the OWLv2 forward — used by this task's ``owlv2`` column
    and by ``region_source``'s ``owlv2_*`` sources. Both hit the same key
    ``(uid, candidates)``, so the forward runs ONCE per image and they are
    provably matching the same detections. ``cache=None`` means recompute.

    When ``cache`` carries a persistent ``store``
    (:class:`localization.detection_store.DetectionStore`), a RAM miss consults
    it before computing and a computed forward is written through. The store
    holds the per-box argmax DETECTIONS only — the full box×query score matrix
    is deliberately not persisted — so a store hit populates the cache's
    ``owlv2_detections`` layer (not the grounding-matrix layer) and is returned
    as-is.
    """
    if cache is not None:
        hit = cache.owlv2_grounding(uid, candidates)
        if hit is not None:
            boxes_xyxy, scores, cands = hit
            return _detections_from_grounding(boxes_xyxy, scores, cands)
        stored_hit = cache.owlv2_detections(uid, candidates)
        if stored_hit is not None:
            return stored_hit
        if cache.store is not None:
            stored = cache.store.lookup(
                uid, candidates, detector="owlv2",
                detect_config=owlv2_detect_config(localizers),
            )
            if stored is not None:
                cache.set_owlv2_detections(uid, candidates, stored)
                return stored

    localizers.require_owlv2(context)
    from localization.owlv2 import run_owlv2_grounding

    boxes_xyxy, scores = run_owlv2_grounding(
        localizers.owlv2_processor, localizers.owlv2_model, image, candidates, localizers.owlv2_device,
        objectness_top_k=localizers.owlv2_objectness_top_k, nms_iou=localizers.owlv2_nms_iou,
    )
    detections = _detections_from_grounding(boxes_xyxy, scores, candidates)
    if cache is not None:
        cache.set_owlv2_grounding(uid, boxes_xyxy, scores, candidates)
        if cache.store is not None:
            cache.store.write(uid, tuple(image.size), candidates, detector="owlv2",
                              detect_config=owlv2_detect_config(localizers),
                              detections=detections)
    return detections


def _run_detector(
    det_name: str, localizers: Localizers, image, uid: str, candidates: list[str], *,
    cache, sam_score_threshold: float, sam_mask_threshold: float, sam_chunk_size: int,
) -> list[Detection]:
    # Both go through the shared cache, so this column and the *_vocab_* region
    # sources pay for the forward ONCE between them.
    if det_name == "sam3":
        return cached_sam3_detections(
            localizers, image, uid, candidates, cache=cache,
            sam_score_threshold=sam_score_threshold,
            sam_mask_threshold=sam_mask_threshold, sam_chunk_size=sam_chunk_size,
        )
    if det_name == "owlv2":
        return cached_owlv2_detections(localizers, image, uid, candidates, cache=cache)
    raise ValueError(f"detector_recognition: unknown detector {det_name!r}; choose one of {list(_DETECTOR_NAMES)}.")


def match_gt_detection(
    detections: list[Detection], gt_box_px: tuple[float, float, float, float], match_iou: float,
) -> tuple[Detection | None, bool]:
    """Highest-scoring detection clearing ``match_iou`` (ties -> higher IoU).

    Returns ``(detection, matched)``; ``(None, False)`` when nothing clears the
    bar (a "localization failure" — no detection overlapped the GT object well
    enough to even be considered, independent of its class). Shared by
    :func:`task_detector_recognition` (which scores the matched detection's
    ``label``) and ``region_source``'s ``sam3_vocab_box``/``sam3_vocab_mask``
    (which pool the matched detection's ``box_xyxy``/``mask``) — same matcher,
    same detections (see :func:`sam3_candidate_detections`), so the two are
    graded on an IDENTICAL localized subset.
    """
    best: Detection | None = None
    best_iou = 0.0
    for det in detections:
        iou = boxes_iou(det.box_xyxy, gt_box_px)
        if iou < match_iou:
            continue
        if best is None or (det.score, iou) > (best.score, best_iou):
            best, best_iou = det, iou
    if best is None:
        return None, False
    return best, True


def task_detector_recognition(
    samples: list[EvalSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    localizers: Localizers,
    # The run-wide PredictedRegionCache (evaluation.dense.region_source). Shared
    # with the *_vocab_* region sources so the detector forwards are paid
    # once between all consumers. None = no memoization.
    predicted_cache=None,
    detectors: list[str],
    match_iou: float,
    sam_score_threshold: float,
    sam_mask_threshold: float,
    sam_chunk_size: int,
    viz_examples: int = 4,
    save_failures_dir: Path | None = None,
) -> list[TaskResult]:
    """One :class:`~evaluation.dense.results.TaskResult` per requested detector
    (``variant=detector name``) — there is no encoder column here, so the
    metrics dict's one key is the detector's own name (see
    :mod:`evaluation.dense.detector_recognition` / the runner-registry doc for
    why this task needs no encoder at all).

    ``save_failures_dir``: when set, writes one JSONL per detector
    (``<save_failures_dir>/detector_recognition_<dataset>_<det_name>.jsonl``,
    see :mod:`evaluation.dense.failures``) with one record per scored GT
    instance — every instance, not just misses (the gallery script filters).
    Unlike ``region_recognition``, every detector column is emitted: there is
    no "GT source" analogue here to skip.
    """
    results: list[TaskResult] = []
    for det_name in detectors:
        meter = DetectorRecognitionMeter()
        viz_items: list[VizItem] = []
        failure_records: list[dict] | None = [] if save_failures_dir is not None else None
        for s in samples:
            cand = s.candidate_labels(global_vocab)  # raises if empty (fail-fast)
            image = cache.image(s)
            detections = _run_detector(
                det_name, localizers, image, s.uid, cand, cache=predicted_cache,
                sam_score_threshold=sam_score_threshold, sam_mask_threshold=sam_mask_threshold,
                sam_chunk_size=sam_chunk_size,
            )
            drawn = []
            for i, ins in enumerate(s.instances):
                # SAME admissible set + SAME skip rule as region_recognition:
                # every name that is correct for this box, restricted to the
                # candidate vocabulary; skip only when NONE survives. The
                # detector gets ReaL credit exactly like the encoder does.
                admissible = tuple(l for l in (ins.label, *ins.extra_labels) if l in cand)
                if not admissible:
                    continue
                gt_box_px = _gt_box_xyxy_px(ins, s.width, s.height)
                matched_det, matched = match_gt_detection(detections, gt_box_px, match_iou)
                pred_label = matched_det.label if matched_det is not None else None
                correct = meter.update(admissible, pred_label, matched=matched)
                drawn.append((ins.label, pred_label, correct, ins.box_xywh_norm))
                if failure_records is not None:
                    failure_records.append({
                        "uid": s.uid,
                        "instance_idx": i,
                        "image_path": s.image_path,
                        "dataset": dataset_label,
                        "gt_label": ins.label,
                        "admissible_labels": list(admissible),
                        "box_xywh_norm": list(ins.box_xywh_norm),
                        "candidates": list(cand),
                        "matched": matched,
                        "match_iou": boxes_iou(matched_det.box_xyxy, gt_box_px) if matched_det is not None else None,
                        "det_box_xyxy_px": list(matched_det.box_xyxy) if matched_det is not None else None,
                        "det_score": matched_det.score if matched_det is not None else None,
                        "detector_name": det_name,
                        "detector_pred_label": pred_label,
                        "detector_pred_correct": correct,
                    })
            if len(viz_items) < viz_examples and drawn:
                boxes_gt = [b for _, _, _, b in drawn]
                panel = viz.boxes_overlay(
                    image, [(boxes_gt, "#2ca02c", "GT")], title=f"{len(boxes_gt)} GT region(s)",
                )
                shown = ", ".join(
                    f"“{gt}”→“{pl}”{' ✓' if ok else ' ✗'}" for gt, pl, ok, _ in drawn[:3]
                )
                viz_items.append(VizItem(
                    title=f"image {s.image_id}", caption=f"<b>{det_name}</b>: {shown}",
                    panels=[(det_name, panel)],
                ))
        note = (
            f"Detector-as-recognizer: {det_name} prompted with the per-image candidate set "
            "(present + hard-negative phrases for SACo-Gold; dataset vocabulary for COCO), no "
            "SigLIP encoder involved. Each GT instance is matched to the highest-scoring detection "
            f"whose IoU against its box clears match_iou={match_iou} (ties -> higher IoU); its "
            "predicted class is the prediction. top1 = strict accuracy (no match counts as wrong). "
            "localized_rate = fraction of instances with any qualifying detection (independent of "
            "class). acc_among_localized isolates classification error from localization error. "
            "Scoring is ReaL-style against the instance's ADMISSIBLE names (its label + "
            "extra_labels — ReImageNet boxes can carry several true names), the identical credit "
            "region_recognition gives the encoder, so the two columns stay symmetric."
        )
        results.append(TaskResult(
            "detector_recognition", dataset_label, {det_name: meter.compute()}, note, viz_items,
            variant=det_name,
        ))
        if failure_records is not None:
            stem = f"detector_recognition_{slug(dataset_label)}_{det_name}"
            path = write_failure_jsonl(save_failures_dir, stem, failure_records)
            logger.info("detector_recognition: wrote %d failure record(s) to %s", len(failure_records), path)
    return results
