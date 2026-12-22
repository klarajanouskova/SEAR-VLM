"""Protocol B — referring-expression classification over candidate masks
(``refexp_mask_cls``, the MaskInversion protocol).

Given the image and its candidate mask set (all annotated instance masks for
RefCOCO/RefCOCO+; the image's task regions for PhraseCut), embed each mask and
rank the candidates against each expression; report top-1/5/10 accuracy plus
mIoU and oIoU computed from the *selected* (top-1) candidate's mask vs the GT
mask. Metric definitions are vendored in
:mod:`evaluation.dense.refexp.metrics` (MaskInversion's official eval code is
not public — provenance documented there).

Columns are ``<encoder> · <readout>``; the mask conditions the region embedding
through the patch bag (``mask_threshold`` coverage rule), with the ``crop``
readout using the mask's bounding box (crop baselines cannot consume masks).
"""

from __future__ import annotations

import logging

import numpy as np

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.refexp.metrics import MaskClsMeter
from evaluation.dense.refexp.readouts import (
    candidate_embeddings,
    readout_embedders,
    resolve_columns,
    validate_readouts,
)
from evaluation.dense.refexp.samples_refexp import RefExpSample
from evaluation.dense.results import TaskResult, VizItem
from evaluation.predictions import topk_record

logger = logging.getLogger(__name__)


def _mask_overlap(selected: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    """``(intersection, union)`` pixel counts — the meter's own accumulands."""
    sel, gtm = selected.astype(bool), gt.astype(bool)
    return (int(np.logical_and(sel, gtm).sum()), int(np.logical_or(sel, gtm).sum()))


def task_refexp_mask_cls(
    encoders: list,
    samples: list[RefExpSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    readouts: list[str],
    mask_threshold: float = 0.25,
    viz_examples: int = 4,
    open_predictions=None,
    predictions_topk: int = 5,
    readout_options=None,
) -> TaskResult:
    """Rank every image's candidate masks against its expressions → one ``TaskResult``.

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). One record per scored expression, in
    one store per ``(encoder, readout)`` cell. ``top1`` and ``mIoU`` recompute from
    a store on any subset; ``top5`` / ``top10`` need ``predictions_topk >= 5 / 10``
    (a shorter top-k cannot witness a rank it never stored).
    """
    readouts = validate_readouts(readouts)
    # Capability-resolved (encoder, readout) pairs + the model-native embedders,
    # both built BEFORE any image is touched so a column/readout mismatch and a
    # missing MaskInversion hyperparameter fail fast rather than mid-eval.
    columns = resolve_columns(encoders, readouts)
    embedders = readout_embedders(columns, readout_options, cache)
    metrics: dict[str, dict[str, float]] = {}
    viz_preds: dict[str, dict] = {}
    # One record list per (encoder, readout) cell — keyed like `metrics`, and the
    # readout is the cell variant because this task emits a single unvariant
    # TaskResult whose columns are exactly the readouts.
    rec_lists: dict[str, list | None] = {}
    if open_predictions is not None:
        for enc, readout in columns:
            rec_lists[f"{enc.name} · {readout}"] = open_predictions(
                "refexp_mask_cls", enc.name, variant=readout,
                # No dataset-global vocabulary: the score space is this
                # image's candidate regions, per record in `candidates`.
                vocab=None,
            )

    # One text memo per ENCODER, shared by its readouts (the readouts score the
    # identical sentences — a per-column embedder would re-encode them).
    emb_of = {enc.name: text_embedder(enc) for enc in encoders}
    for enc, readout in columns:
        emb = emb_of[enc.name]
        column = f"{enc.name} · {readout}"
        meter = MaskClsMeter()
        recs = rec_lists.get(column)  # hoisted: None (and free) when not recording
        viz_preds[column] = {}
        for s in samples:
            cands = s.gt_candidates
            if not cands:
                raise ValueError(f"image {s.image_id!r}: no candidate regions")
            missing = [c.region_id for c in cands if c.mask is None]
            if missing:
                raise ValueError(
                    f"image {s.image_id!r}: candidate(s) {missing[:3]} have no mask — "
                    "refexp_mask_cls consumes masks (loader must run with load_masks=True)."
                )
            cand_ids = [c.region_id for c in cands]
            cand_names = [str(c) for c in cand_ids] if recs is not None else None
            mask_by_id = {c.region_id: c.mask for c in cands}
            region_feats = candidate_embeddings(
                enc, cache, s, cands, readout,
                min_overlap=0.0, mask_threshold=mask_threshold, use_masks=True,
                embedder=embedders.get((enc.name, readout)),
            )  # (R, D)
            sentences = [sent for e in s.expressions for sent in e.sentences]
            txt = emb(sentences)  # (S, D)
            logits = enc.score(region_feats, txt)  # (R, S)
            order = logits.argsort(dim=0, descending=True)  # (R, S)
            si = 0
            first = True
            for e in s.expressions:
                gt_mask = mask_by_id[e.gt_region_ids[0]]
                if recs is not None:
                    # Target = the gold region whose mask defines mIoU; the
                    # full gold id list rides in `extra` so a multi-gold
                    # reference (the meter counts a top-k hit on ANY of them)
                    # stays exactly recomputable from the store.
                    target_idx = cand_ids.index(e.gt_region_ids[0])
                    gold_names = [str(g) for g in e.gt_region_ids]
                for sent in e.sentences:
                    meter.note_candidates(len(cands))
                    ranked = [cand_ids[r] for r in order[:, si].tolist()]
                    meter.update(ranked, e.gt_region_ids, mask_by_id[ranked[0]], gt_mask)
                    if recs is not None:
                        inter, union = _mask_overlap(mask_by_id[ranked[0]], gt_mask)
                        # oIoU is Σinter / Σunion over expressions, NOT a mean
                        # of per-expression IoU, so the raw pixel counts have
                        # to be stored for a subset to reproduce it (mIoU only
                        # needs the ratio). Same argument as the sparse
                        # confusion rows in evaluation.dense.predictions_sink.
                        recs.append(topk_record(
                            f"{s.image_id}#{si}", logits[:, si], target_idx,
                            topk=predictions_topk, candidates=cand_names,
                            extra={
                                "sentence": sent,
                                "ref_id": str(e.ref_id),
                                "readout": readout,
                                "gold_region_ids": gold_names,
                                "inter": inter, "union": union,
                                "selected_iou": (inter / union) if union else 0.0,
                            },
                        ))
                    if first:
                        viz_preds[column][s.image_id] = (
                            sent,
                            mask_by_id[ranked[0]],
                            gt_mask,
                            ranked[0] in set(e.gt_region_ids),
                        )
                        first = False
                    si += 1
        metrics[column] = meter.compute()

    viz_items: list[VizItem] = []
    for s in samples[:viz_examples]:
        lines, panels = [], []
        for column, preds in viz_preds.items():
            rec = preds.get(s.image_id)
            if rec is None:
                continue
            sent, sel_mask, gt_mask, ok = rec
            if not panels:
                panels.append(("GT mask", viz.mask_overlay(cache.image(s), gt_mask, title=f"“{sent}”")))
            lines.append(f"<b>{column}</b>: {'✓' if ok else '✗'}")
        if panels:
            viz_items.append(VizItem(title=f"image {s.image_id}",
                                     caption="<br>".join(lines), panels=panels))

    note = (
        "Referring-expression classification over candidate masks (MaskInversion "
        "protocol): each candidate mask is embedded (mask→patch-bag coverage "
        f"threshold {mask_threshold}; the crop readout uses the mask's bounding box; "
        "the alpha / mask_inversion readouts consume the mask directly) and "
        "ranked against the raw expression. top-k = GT region in the top k candidates "
        "(counted over ALL expressions regardless of candidate-set size — MaskInversion "
        "convention; avg_candidates shows the set size). mIoU = mean IoU(selected mask, "
        "GT mask); oIoU = Σ intersections / Σ unions over all expressions."
    )
    return TaskResult("refexp_mask_cls", dataset_label, metrics, note, viz_items)


def run_refexp_mask_cls_entry(opts, ctx) -> list[TaskResult]:
    """Registry adapter (single flavour — options are the readout/mask knobs)."""
    return [task_refexp_mask_cls(
        ctx.encoders, ctx.samples, ctx.label, cache=ctx.cache,
        readouts=list(opts["readouts"]),
        mask_threshold=float(opts["mask_threshold"]),
        viz_examples=int(ctx.cfg.viz_examples),
        open_predictions=ctx.open_predictions,
        predictions_topk=ctx.predictions_topk,
        readout_options=opts.get("readout_options"),
    )]
