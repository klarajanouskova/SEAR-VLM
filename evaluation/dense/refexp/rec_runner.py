"""Protocol A — zero-shot referring expression comprehension (``refexp_rec``).

Per expression sentence: rank the image's candidate boxes by similarity between
the candidate's region embedding and the raw expression embedding (no prompt
template — expressions are full phrases; ``models/siglip2.py tokenize_text``
lowercases and pads to the trained ``max_length``); the argmax box is the
prediction. One TaskResult per candidate source:

- ``gt``      — all annotated GT object boxes of the image (pure region-text
  alignment, no detector noise). Extra strict metric ``acc_ann`` = selected
  candidate IS the gold annotation (identity, not just IoU overlap).
- ``mattnet`` — MAttNet detection proposals (the ReCLIP-lineage convention used
  by Alpha-CLIP / TextRegion); success = selected box IoU ≥ ``iou_thr`` vs GT.
  Images with no proposals fall back to a single full-image box (ReCLIP parity).

This is pure semantic retrieval with region embeddings — no spatial-relation
heuristics, no cropping/blurring tricks, no red circles. Metrics columns are ``<encoder> · <readout>`` — the readout axis
carries the internal baselines (see :mod:`evaluation.dense.refexp.readouts`).
"""

from __future__ import annotations

import logging

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.refexp.metrics import RecMeter, box_iou_xywh
from evaluation.dense.refexp.readouts import (
    candidate_embeddings,
    readout_embedders,
    resolve_columns,
    validate_readouts,
)
from evaluation.dense.refexp.samples_refexp import CandidateRegion, RefExpSample
from evaluation.dense.results import TaskResult, VizItem
from evaluation.predictions import topk_record

logger = logging.getLogger(__name__)

_FULL_IMAGE_BOX = (0.0, 0.0, 1.0, 1.0)


def _candidate_regions(
    sample: RefExpSample, source: str,
) -> list[CandidateRegion]:
    """The candidate pool of one image for the given source (fail-fast)."""
    if source == "gt":
        if not sample.gt_candidates:
            raise ValueError(f"image {sample.image_id!r}: no GT candidate boxes")
        return sample.gt_candidates
    if source == "mattnet":
        if sample.det_boxes_xywh_norm is None:
            raise FileNotFoundError(
                "refexp_rec: candidate source 'mattnet' requested but the ReCLIP "
                "detection file is not on disk for this dataset — download "
                "ReCLIP's proposal archive (reclip_data.tar.gz) and extract it so "
                "the <variant>_dets_dict.json files sit in "
                "<path.data>/RefCOCO/reclip_data/ "
                "(see docs/datasets.md for the download links)."
            )
        boxes = sample.det_boxes_xywh_norm or [_FULL_IMAGE_BOX]  # ReCLIP fallback
        return [
            CandidateRegion(region_id=f"det{i}", box_xywh_norm=b)
            for i, b in enumerate(boxes)
        ]
    raise ValueError(f"refexp_rec: unknown candidate source {source!r}; allowed: gt, mattnet")


def _best_iou(box, gold_boxes) -> float:
    """IoU of ``box`` against the best-matching gold box (the meter's criterion)."""
    return max(box_iou_xywh(box, g) for g in gold_boxes)


def _target_candidate(
    cand_boxes, cand_ids, gold_boxes, gt_region_ids, source: str,
) -> tuple[int, float]:
    """``(index, IoU)`` of the candidate the protocol treats as the correct one.

    With GT candidates the referent IS in the pool, so the target is its
    annotation (identity — the same notion ``acc_ann`` scores). Detection
    proposals have no identity, so the target is the highest-IoU proposal; its
    IoU is recorded too, because a pool whose best box misses ``iou_thr`` makes
    the trial unwinnable and that recall ceiling is invisible in the scores.
    """
    if source == "gt":
        idx = cand_ids.index(gt_region_ids[0])
    else:
        ious = [_best_iou(b, gold_boxes) for b in cand_boxes]
        idx = max(range(len(ious)), key=ious.__getitem__)
    return idx, _best_iou(cand_boxes[idx], gold_boxes)


def task_refexp_rec(
    encoders: list,
    samples: list[RefExpSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    candidate_source: str,
    readouts: list[str],
    iou_thr: float = 0.5,
    min_overlap: float = 0.0,
    viz_examples: int = 4,
    open_predictions=None,
    predictions_topk: int = 5,
    readout_options=None,
) -> TaskResult:
    """Score one candidate source → one ``TaskResult``.

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). One record per referring *sentence*
    (the unit the meter scores), in one store per ``(encoder, readout)`` cell, so
    a stored run can be re-scored per expression type or per candidate-set size
    without touching the GPU.
    """
    readouts = validate_readouts(readouts)
    # Capability-resolved (encoder, readout) pairs + the model-native embedders,
    # both built BEFORE any image is touched so a column/readout mismatch and a
    # missing MaskInversion hyperparameter fail fast rather than mid-eval.
    columns = resolve_columns(encoders, readouts)
    embedders = readout_embedders(columns, readout_options, cache)
    metrics: dict[str, dict[str, float]] = {}
    viz_preds: dict[str, dict] = {}
    # One record list per (encoder, readout) cell, keyed like `metrics` so a cell
    # and its table column are the same population. The readout sits in the cell
    # variant beside this result's candidate source (LVIS keys its cells the same
    # way): the readouts of one table score the identical sentences, so a shared
    # cell would hand several records the same "<image>#<sentence>" id.
    rec_lists: dict[str, list | None] = {}
    if open_predictions is not None:
        for enc, readout in columns:
            rec_lists[f"{enc.name} · {readout}"] = open_predictions(
                "refexp_rec", enc.name,
                variant=f"{candidate_source}_candidates_{readout}",
                # No dataset-global vocabulary: the score space is this
                # image's candidate boxes, carried per record in `candidates`.
                vocab=None,
            )

    # One text memo per ENCODER, shared by its readouts (the readouts score the
    # identical sentences — a per-column embedder would re-encode them).
    emb_of = {enc.name: text_embedder(enc) for enc in encoders}
    for enc, readout in columns:
        emb = emb_of[enc.name]
        column = f"{enc.name} · {readout}"
        meter = RecMeter(iou_thr=iou_thr)
        recs = rec_lists.get(column)  # hoisted: None (and free) when not recording
        viz_preds[column] = {}
        for s in samples:
            cands = _candidate_regions(s, candidate_source)
            cand_boxes = [c.box_xywh_norm for c in cands]
            cand_ids = [c.region_id for c in cands]
            cand_names = [str(c) for c in cand_ids] if recs is not None else None
            region_feats = candidate_embeddings(
                enc, cache, s, cands, readout,
                min_overlap=min_overlap, mask_threshold=0.25, use_masks=False,
                embedder=embedders.get((enc.name, readout)),
            )  # (R, D) — boxes only in Protocol A, masks never consulted
            sentences = [sent for e in s.expressions for sent in e.sentences]
            txt = emb(sentences)  # (S, D)
            logits = enc.score(region_feats, txt)  # (R, S)
            pred_rows = logits.argmax(dim=0).tolist()  # per sentence
            si = 0
            first = True
            for e in s.expressions:
                gold = [s.candidate_by_id(rid).box_xywh_norm for rid in e.gt_region_ids]
                if recs is not None:
                    target_idx, target_iou = _target_candidate(
                        cand_boxes, cand_ids, gold, e.gt_region_ids, candidate_source,
                    )
                for sent in e.sentences:
                    meter.note_candidates(len(cands))
                    row = pred_rows[si]
                    is_gold = (
                        cand_ids[row] in set(e.gt_region_ids)
                        if candidate_source == "gt" else None
                    )
                    ok = meter.update(
                        cand_boxes[row], gold, selected_is_gold_ann=is_gold,
                    )
                    if recs is not None:
                        extra = {
                            "sentence": sent,
                            "ref_id": str(e.ref_id),
                            "candidate_source": candidate_source,
                            "readout": readout,
                            # `hit` is the meter's verdict verbatim, so `acc`
                            # recomputes on any subset without re-deriving the
                            # geometry or the >= / > threshold convention;
                            # the IoUs are what a failure analysis needs
                            # (near-miss vs. wrong object vs. unwinnable pool).
                            "selected_iou": _best_iou(cand_boxes[row], gold),
                            "target_iou": target_iou,
                            "hit": bool(ok),
                        }
                        if is_gold is not None:  # GT candidates only (acc_ann)
                            extra["selected_is_gold_ann"] = bool(is_gold)
                        # id = "<image>#<sentence>", the repo-wide join key
                        # (see the LVIS / region_recognition records).
                        recs.append(topk_record(
                            f"{s.image_id}#{si}", logits[:, si], target_idx,
                            topk=predictions_topk, candidates=cand_names,
                            extra=extra,
                        ))
                    if first:  # keep one example sentence per image for viz
                        viz_preds[column][s.image_id] = (
                            sent, cand_boxes[row], gold[0], ok,
                        )
                        first = False
                    si += 1
        metrics[column] = meter.compute()

    viz_items: list[VizItem] = []
    for s in samples[:viz_examples]:
        lines, groups = [], []
        for ci, (column, preds) in enumerate(viz_preds.items()):
            rec = preds.get(s.image_id)
            if rec is None:
                continue
            sent, pred_box, gold_box, ok = rec
            if not groups:  # gold box drawn once
                groups.append(([gold_box], "#2ca02c", "GT"))
            colour = ["#d62728", "#1f77b4", "#9467bd", "#ff7f0e"][ci % 4]
            groups.append(([pred_box], colour, column))
            lines.append(f"<b>{column}</b>: “{sent}” {'✓' if ok else '✗'}")
        panel = viz.boxes_overlay(cache.image(s), groups,
                                  title=f"REC ({candidate_source} candidates)")
        viz_items.append(VizItem(title=f"image {s.image_id}",
                                 caption="<br>".join(lines), panels=[("prediction", panel)]))

    note = (
        f"Zero-shot REC with {candidate_source.upper()} candidate boxes: per expression "
        "sentence, candidates are embedded per readout (region_pool = MAP head over the "
        "box's patch bag; gap = mean text-comparable patch feature; crop = crop+resize "
        "through the global path; alpha = Alpha-CLIP's alpha channel; mask_inversion = "
        "MaskInversion's test-time optimised embedding), ranked by similarity to the "
        f"raw expression; acc = "
        f"selected box IoU ≥ {iou_thr} vs the gold box (ReCLIP-lineage criterion). "
        "Pure semantic retrieval — no spatial-relation heuristics. "
        + ("acc_ann = selected candidate is the gold annotation itself (identity, "
           "stricter than IoU)." if candidate_source == "gt" else
           "Images without proposals fall back to one full-image box (ReCLIP parity).")
    )
    return TaskResult(
        "refexp_rec", dataset_label, metrics, note, viz_items,
        variant=f"{candidate_source}_candidates",
    )


def run_refexp_rec_entry(opts, ctx) -> list[TaskResult]:
    """Registry adapter: one TaskResult per configured candidate source."""
    return [
        task_refexp_rec(
            ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
            candidate_source=str(source),
            readouts=list(opts["readouts"]),
            iou_thr=float(opts["iou_thr"]),
            min_overlap=float(opts["min_overlap"]),
            viz_examples=int(ctx.cfg.viz_examples),
            open_predictions=ctx.open_predictions,
            predictions_topk=ctx.predictions_topk,
            readout_options=opts.get("readout_options"),
        )
        for source in opts["candidate_sources"]
    ]
