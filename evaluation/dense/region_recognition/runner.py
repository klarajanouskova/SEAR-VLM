"""Region recognition on GT masks/boxes (per-image candidate set, FP-aware).

Pool each GT region through the attention-pooling head and rank its label
against the per-image candidate set (present + hard negatives for SACo-Gold;
the dataset vocabulary for COCO). ``neg_outrank_rate`` = fraction of regions
where a hard negative outscores the true label.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.failures import slug, write_failure_jsonl
from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    mask_to_patch_indices_safe,
    xywh_norm_to_cxcywh,
)
from evaluation.dense.region_embedders import (
    TEXTREGION_VARIANTS,
    RegionEmbedOptions,
    build_region_embedder,
)
from evaluation.dense.region_recognition.metrics import RegionRecognitionMeter
from evaluation.predictions import topk_record
from evaluation.dense.region_source import (
    FAILURE_ELIGIBLE_REGION_SOURCES,
    VOCAB_REGION_SOURCES,
    RegionSourceOptions,
    resolve_region,
)
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample
from localization import boxes_iou

logger = logging.getLogger(__name__)

#: Readouts served by the per-image TextRegion engine (see
#: :mod:`evaluation.dense.region_embedders` / :mod:`textregion.engine`) rather
#: than by patch-bag pooling (``pool``) or the crop forward (``crop``).
#: TextRegion assembles ONE (possibly tiled) feature grid per image and reads
#: every region out of it, so — like ``crop`` — it consumes no cached patch
#: tokens.
_TEXTREGION_READOUTS: frozenset[str] = frozenset(TEXTREGION_VARIANTS)


class _GeomRegion:
    """Minimal ``(box_xywh_norm, mask)`` region the TextRegion embedder consumes.

    The model-native embedders are driven by region GEOMETRY (see
    :func:`evaluation.dense.region_embedders._geometry`, which reads
    ``box_xywh_norm`` + ``mask``), never a patch-index bag — one lightweight
    holder per resolved GT / predicted region, so the per-image engine can read
    every region out of the single assembled feature grid.
    """

    __slots__ = ("box_xywh_norm", "mask")

    def __init__(self, box_xywh_norm, mask):
        self.box_xywh_norm = box_xywh_norm
        self.mask = mask

# The region sources with a genuine detector-vs-encoder story (a real localizer
# stood in for the GT box AND could miss) — the only ones `save_failures_dir`
# sidecars are written for. Derived in region_source: everything except "gt" (no
# localizer) and the gtbox sources (SAM3 given the EXACT GT box — never a miss).
# VOCAB_REGION_SOURCES: those graded on detector_recognition's exact subset.
_FAILURE_ELIGIBLE_REGION_SOURCES = FAILURE_ELIGIBLE_REGION_SOURCES
_VOCAB_REGION_SOURCES = VOCAB_REGION_SOURCES


def geometry_patch_indices(
    encoder,
    box_xywh_norm: tuple[float, float, float, float],
    mask,
    *,
    use_mask: bool,
    mask_threshold: float,
) -> list[int]:
    """Patch bag for ONE already-resolved region — pure geometry, no region_source.

    The single place a (box, mask) pair becomes a patch-index bag: mask-derived
    when ``use_mask`` and a mask exists (falling back to the box's patches when
    the mask covers no patch), else box-derived. Callers that pool a geometry
    they already hold, with no ``EvalSample``/instance index to resolve, use
    this; callers that want the pluggable
    :mod:`~evaluation.dense.region_source` ladder go through
    :func:`region_patch_indices`, which resolves the source and then delegates
    here.
    """
    cxcywh = xywh_norm_to_cxcywh(box_xywh_norm)
    if use_mask and mask is not None:
        return mask_to_patch_indices_safe(
            mask, image_size=encoder.image_size, patch_size=encoder.patch_size,
            grid_size=encoder.grid_size, threshold=mask_threshold, fallback_box_cxcywh=cxcywh,
        )
    return box_cxcywh_to_patch_indices(
        cxcywh, image_size=encoder.image_size, patch_size=encoder.patch_size,
        grid_size=encoder.grid_size, min_overlap=0.0,
    )


def region_patch_indices(
    encoder,
    sample: EvalSample,
    instance_idx: int,
    instance,
    *,
    source: str,
    mask_threshold: float,
    region_opts: RegionSourceOptions | None = None,
) -> tuple[list[int], bool]:
    """Patch bag for one GT instance, resolved through ``region_opts.region_source``.

    ``region_opts=None`` (or the default ``RegionSourceOptions()``, i.e.
    ``region_source="gt"``) is byte-for-byte the original behaviour: mask-
    derived when ``source == "mask"`` and the instance has one, else box. The
    other ``region_source`` values (see :mod:`evaluation.dense.region_source`)
    resolve a predicted box/mask instead — ``source``/``mask_threshold`` still
    govern the box<->mask choice / patch-coverage threshold once that
    predicted region is in hand.

    Returns ``(patch_indices, localization_miss)`` — the miss flag is only
    ever ``True`` for a predicted ``region_source`` that found no detection
    clearing ``match_iou`` (callers that don't track it may discard it).
    Imported by :mod:`evaluation.dense.multilabel.region_runner` too — one
    edit serves both region-pooled tasks.
    """
    opts = region_opts or RegionSourceOptions()
    box_xywh, mask, miss = resolve_region(sample, instance_idx, instance, opts)
    # For "gt" the mask is used only when the task asked for it (`source`); for
    # a predicted region_source there is no such choice to honour — the
    # resolved mask (or lack of one) already reflects what that source found.
    use_mask = opts.region_source != "gt" or source == "mask"
    idx = geometry_patch_indices(
        encoder, box_xywh, mask, use_mask=use_mask, mask_threshold=mask_threshold,
    )
    return idx, miss


def _region_failure_records(
    s: EvalSample,
    dataset_label: str,
    cand: list[str],
    encoder_name: str,
    labels: list[str],
    gt_idx: list[list[int]],
    inst_indices: list[int],
    logits,
    pred_top1: list[int],
    neg_cols: list[int],
    region_opts: RegionSourceOptions,
) -> list[dict]:
    """One ``save_failures_dir`` sidecar record per resolved GT instance of
    one image, for one encoder (see :func:`task_region_recognition`).

    ``det_box_xyxy_px``/``match_iou``/``matched`` describe the resolved
    PREDICTED region — re-fetched via :func:`~evaluation.dense.region_source.
    resolve_region`, which is a cache hit here (``region_patch_indices``
    already resolved this exact ``(sample uid, instance_idx, region_source)``
    once; :class:`~evaluation.dense.region_source.PredictedRegionCache`
    memoizes it), never GT geometry — this helper is only called when
    ``region_opts.region_source`` is a predicted source (see
    ``_FAILURE_ELIGIBLE_REGION_SOURCES``). ``det_score`` is always ``None``:
    the region-source resolvers don't currently surface the underlying
    detection's own score (unlike ``detector_recognition``'s sidecar, which
    has direct access to the ``Detection``).
    """
    n_cand = int(logits.shape[-1])
    top3 = logits.topk(min(3, n_cand), dim=-1).indices  # (R, k)
    records: list[dict] = []
    for r, ins_idx in enumerate(inst_indices):
        instance = s.instances[ins_idx]
        box_xywh, _mask, miss = resolve_region(s, ins_idx, instance, region_opts)
        det_box_px = None
        match_iou_val = None
        if not miss:
            x, y, w, h = box_xywh
            det_box_px = [x * s.width, y * s.height, (x + w) * s.width, (y + h) * s.height]
            gx, gy, gw, gh = instance.box_xywh_norm
            gt_box_px = (gx * s.width, gy * s.height, (gx + gw) * s.width, (gy + gh) * s.height)
            match_iou_val = boxes_iou(tuple(det_box_px), gt_box_px)
        neg_outrank = None
        if neg_cols:
            # Best of the region's correct names, matching the meter.
            true_score = logits[r, gt_idx[r]].max()
            neg_outrank = bool((logits[r, neg_cols] > true_score).any().item())
        records.append({
            "uid": s.uid,
            "instance_idx": ins_idx,
            "image_path": s.image_path,
            "dataset": dataset_label,
            "gt_label": labels[r],
            "box_xywh_norm": list(instance.box_xywh_norm),
            "candidates": list(cand),
            "matched": not miss,
            "match_iou": match_iou_val,
            "det_box_xyxy_px": det_box_px,
            "det_score": None,
            "encoder_name": encoder_name,
            "encoder_pred_label": cand[pred_top1[r]],
            "encoder_pred_correct": pred_top1[r] in gt_idx[r],
            "admissible_labels": [cand[c] for c in gt_idx[r]],
            "encoder_top3_labels": [cand[c] for c in top3[r].tolist()],
            "encoder_pred_negative_outrank": neg_outrank,
        })
    return records


def _crop_region_features(enc, cache, sample, boxes, crop_batch_size: int):
    """CROP readout: encode each region's own crop through the vanilla GLOBAL path.

    The input-side baseline for region pooling — instead of pooling a region's patch
    bag out of one full-image forward, cut the region's box out of the pixels,
    resize it to the backbone's input, and run the ordinary global encode. This is
    what "just crop it" means for an untuned backbone, and it needs NO region-aware
    readout at all, which is why it is the honest reference for a pooling finetune.

    COST NOTE: pooling pays ONE ViT forward per image and serves every region from
    it; cropping pays one forward per REGION (SACo `crowded` averages ~62 regions an
    image). So the crops are batched here — ``crop_batch_size`` at a time — and the
    full-image forward is skipped entirely by the caller, since no patch tokens are
    needed.
    """
    from PIL import Image as PILImage

    tf = cache.transform(enc)
    img = cache.image(sample)
    W, H = sample.width, sample.height
    tiles = []
    for (x, y, w, h) in boxes:
        # Degenerate//out-of-frame boxes would make PIL return an empty crop; clamp
        # to at least one pixel inside the frame.
        x0, y0 = int(round(x * W)), int(round(y * H))
        x1, y1 = int(round((x + w) * W)), int(round((y + h) * H))
        x0, y0 = max(0, min(x0, W - 1)), max(0, min(y0, H - 1))
        x1, y1 = max(x0 + 1, min(x1, W)), max(y0 + 1, min(y1, H))
        tiles.append(tf(PILImage.fromarray(np.asarray(img)[y0:y1, x0:x1])))
    feats = []
    for i in range(0, len(tiles), max(1, int(crop_batch_size))):
        batch = torch.stack(tiles[i:i + int(crop_batch_size)]).to(enc.device)
        feats.append(enc.global_image_features(batch))
    return torch.cat(feats, dim=0)                      # (R, D)


def _token_warmed(cache, enc, samples, token_batch_size: int, readout: str):
    """Yield ``samples``, keeping their patch tokens warm and BOUNDED as we go.

    Two jobs, both about the fp32 token cache rather than the scoring itself:

    1. ``readout="crop"`` reads no patch tokens at all (see the ``tokens = None``
       branch below), so it must not warm any. Warming a whole split it never
       touches cost 40.8 GiB on ObjectNet and is what OOM-killed the crop sweep
       at --mem=56G — a full batched ViT pass whose entire output was discarded.
       The TextRegion readouts share this property: their engine re-encodes the
       image itself (tiled, for the faithful row), so the cached trunk tokens are
       never touched and must not be warmed either.
    2. Otherwise defer to :meth:`FeatureCache.token_blocks`, which warms the
       split in one piece when it fits the byte budget (the unchanged path, and
       the one that keeps WiSE-FT cross-alpha token sharing) and blocks it when
       it does not.

    Flattening the blocks back into a per-sample stream keeps the scoring loop
    exactly as it was: the meter accumulates across blocks either way, so the
    metrics are bit-exact.
    """
    if readout == "crop" or readout in _TEXTREGION_READOUTS:
        yield from samples
        return
    for block in cache.token_blocks(enc, samples, token_batch_size):
        yield from block


def task_region_recognition(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    source: str = "mask",
    mask_threshold: float = 0.25,
    readout: str = "pool",
    readout_options=None,
    crop_batch_size: int = 64,
    viz_examples: int = 4,
    region_opts: RegionSourceOptions | None = None,
    save_failures_dir: Path | None = None,
    predictions: list | None = None,
    predictions_topk: int = 5,
    image_keyer=None,
    token_batch_size: int = 32,
) -> TaskResult:
    """``readout``: how the region is read out — ``pool`` (MAP head over the
    region's patch bag, the default), ``crop`` (cut the box out and run the
    global encode) or a TextRegion variant (``textregion`` / ``textregion_plain``,
    :mod:`textregion.engine`). The TextRegion readouts are PER-IMAGE and
    model-native: one (possibly tiled) forward assembles a feature grid and every
    region is read out of it, so they consume no cached patch tokens.

    ``readout_options``: the optional ``readout_options`` config block, parsed
    fail-fast by :meth:`evaluation.dense.region_embedders.RegionEmbedOptions.
    from_config`. Consulted only for a TextRegion readout — the faithful
    ``textregion`` row requires ``readout_options.textregion.{scale,
    global_patch_threshold}`` (the tricks' hyperparameters; the runner refuses to
    invent them), ``textregion_plain`` needs none.

    ``token_batch_size``: batch size for the ViT forward that fills the token
    cache (:meth:`FeatureCache.warm_tokens`). The scoring loop below reads tokens
    one image at a time, which on its own drives the ViT at batch 1 and leaves the
    GPU ~0-30% utilised; pre-warming in batches is numerically identical and
    collapses the kernel launches. ``<= 1`` keeps the old lazy per-image path.

    ``save_failures_dir``: when set AND ``region_opts.region_source`` is one
    of :data:`_FAILURE_ELIGIBLE_REGION_SOURCES`, writes one JSONL per encoder
    (``<save_failures_dir>/region_recognition_<dataset>_<region_source>_<encoder>.jsonl``,
    see :mod:`evaluation.dense.failures`) with one record per resolved GT
    instance — every instance, not just misses (a downstream gallery script
    does the filtering). Silently skipped (no file, no extra work) for
    ``region_source="gt"`` / a ``*_gtbox_*`` source — see that constant —
    or when ``save_failures_dir`` is ``None``.
    """
    metrics: dict[str, dict[str, float]] = {}
    preds: dict[str, dict] = {}
    region_opts = region_opts or RegionSourceOptions()
    allowed_readouts = {"pool", "crop", "value_pool"} | _TEXTREGION_READOUTS
    if readout not in allowed_readouts:
        raise ValueError(
            f"region_recognition readout {readout!r} is not one of {sorted(allowed_readouts)}"
        )
    use_region_masks = region_opts.region_source != "gt" or source == "mask"
    emit_failures = (
        save_failures_dir is not None
        and region_opts.region_source in _FAILURE_ELIGIBLE_REGION_SOURCES
    )

    for enc in encoders:
        emb = text_embedder(enc)
        meter = RegionRecognitionMeter()
        preds[enc.name] = {}
        n_miss = n_predicted = 0
        failure_records: list[dict] | None = [] if emit_failures else None
        # TextRegion is per-IMAGE and model-native: build the engine ONCE per
        # encoder (the faithful row needs the scale / global-patch-threshold
        # hyperparameters, parsed fail-fast from readout_options), then read each
        # image's regions out of its single assembled feature grid — mirroring the
        # dense readout-axis dispatch (evaluation/dense/refexp/readouts.py). The
        # transform is unused by the TextRegion engine (it owns its own
        # preprocessing) but is passed for interface symmetry with the other
        # region embedders.
        tr_embedder = None
        if readout in _TEXTREGION_READOUTS:
            tr_embedder = build_region_embedder(
                enc, readout,
                options=RegionEmbedOptions.from_config(readout_options, [readout]),
                transform=cache.transform(enc),
            )
        for s in _token_warmed(cache, enc, samples, token_batch_size, readout):
            # Deduplicated by candidate_labels() — ImageNet has ids that share a
            # name (missile 657/744, sunglasses 836/837), and a {name: col} dict
            # would keep only the last, scoring those classes wrong every time.
            cand = s.candidate_labels(global_vocab)  # raises if empty (fail-fast)
            cidx = {c: i for i, c in enumerate(cand)}
            txt = emb(cand)  # (C, D)
            meter.note_candidates(len(cand))
            # CROP and TextRegion need no cached patch tokens at all — CROP
            # encodes each region's own crop; TextRegion re-encodes the image
            # itself (tiled, for the faithful row) — so skip the token read.
            tokens = (None if (readout == "crop" or tr_embedder is not None)
                      else cache.tokens(enc, s))
            crop_boxes: list = []
            tr_regions: list = []
            per_idx, gt_idx, labels, excluded, localized, inst_indices = [], [], [], [], [], []
            for i, ins in enumerate(s.instances):
                # ADMISSIBLE columns for this box: its own label + extra_labels
                # (co-occurring / equivalent names — GTInstance.extra_labels).
                # candidate_labels() dedups names, so each maps to exactly one
                # column and this is the complete correct set. Empty -> the box's
                # label(s) aren't in the candidate vocab, skip it.
                admissible = [cidx[l] for l in (ins.label, *ins.extra_labels) if l in cidx]
                if not admissible:
                    continue
                if readout == "crop":
                    # Geometry only: the resolved region's BOX is what we cut out.
                    # (A gt/mask region resolves to its annotation box; a predicted
                    # source to the detector's box — so crop and pool see the SAME
                    # region, differing only in how it is read out.)
                    box, _m, miss = resolve_region(s, i, ins, region_opts)
                    crop_boxes.append(box)
                elif tr_embedder is not None:
                    # TextRegion consumes the resolved region's GEOMETRY (box +
                    # mask), read out of the per-image feature grid below — the
                    # SAME resolved region as pool/crop, differing only in readout.
                    box, mask, miss = resolve_region(s, i, ins, region_opts)
                    tr_regions.append(_GeomRegion(box, mask))
                else:
                    idx, miss = region_patch_indices(
                        enc, s, i, ins, source=source, mask_threshold=mask_threshold,
                        region_opts=region_opts,
                    )
                    per_idx.append(idx)
                gt_idx.append(admissible)          # list-of-lists: ReaL "any counts"
                labels.append(ins.label)
                # Candidates that are not fair distractors for THIS region (never the
                # GT column). The instance owns the rule: a no-op on datasets with
                # mutually-exclusive candidates, VG's co-present WordNet relatives on
                # a VGInstance (see GTInstance.masked_candidate_cols).
                excluded.append(ins.masked_candidate_cols(cidx))
                localized.append(not miss)
                inst_indices.append(i)
                n_predicted += 1
                n_miss += int(miss)
            collected = (
                crop_boxes if readout == "crop"
                else tr_regions if tr_embedder is not None else per_idx
            )
            if not collected:
                continue
            if readout == "crop":
                sem = _crop_region_features(enc, cache, s, crop_boxes, crop_batch_size)
            elif tr_embedder is not None:
                sem = tr_embedder(cache.image(s), tr_regions, use_masks=use_region_masks)
            else:
                pad, mask, img_idx = indices_to_bags(per_idx, [0] * len(per_idx), enc.device)
                pool = enc.value_region_pool if readout == "value_pool" else enc.region_pool
                sem = pool(tokens, pad, mask, img_idx)  # (R, D)
            logits = enc.score(sem, txt)  # (R, C)
            for row, cols in enumerate(excluded):
                if cols:
                    logits[row, cols] = float("-inf")
            neg_cols = [cidx[nl] for nl in s.negative_labels if nl in cidx]
            pred_top1 = meter.update(
                logits, gt_idx, neg_cols=neg_cols,
                localized=localized if region_opts.region_source != "gt" else None,
                labels=labels,
            )
            # "correct" agrees with the meter: ANY admissible column, not just the
            # primary — otherwise the viz calls a right answer wrong. The trailing
            # instance index ties each record back to `s.instances` (regions whose
            # label is outside the candidate vocab are skipped, so positions alone
            # cannot) — the mask-painting viz below needs it.
            preds[enc.name][s.uid] = [
                (labels[i], cand[pred_top1[i]], pred_top1[i] in gt_idx[i], inst_indices[i])
                for i in range(len(gt_idx))
            ]
            if predictions is not None:
                # Per-image prediction store (evaluation/predictions.py): one
                # record per region — top-k over this image's candidate set,
                # target = the admissible column list. ``image_keyer`` (rel-to-
                # data-root, from the caller) joins these with the detector store;
                # ``#<inst_idx>`` disambiguates regions of the same image.
                key = image_keyer(s.image_path) if image_keyer is not None else s.uid
                for r in range(len(gt_idx)):
                    predictions.append(topk_record(
                        f"{key}#{inst_indices[r]}", logits[r], gt_idx[r],
                        topk=predictions_topk, candidates=cand,
                        extra={"region_source": region_opts.region_source},
                    ))
            if failure_records is not None:
                failure_records.extend(_region_failure_records(
                    s, dataset_label, cand, enc.name, labels, gt_idx, inst_indices,
                    logits, pred_top1, neg_cols, region_opts,
                ))
        metrics[enc.name] = meter.compute()
        if region_opts.region_source != "gt":
            # Only meaningful for a predicted region_source; identical across
            # every encoder column (it depends on the GT/detector geometry, not
            # the encoder) — same convention as e.g. `avg_candidates` above.
            metrics[enc.name]["region_localization_miss_rate"] = n_miss / max(1, n_predicted)
        if failure_records is not None:
            stem = f"region_recognition_{slug(dataset_label)}_{region_opts.region_source}_{enc.name}"
            path = write_failure_jsonl(save_failures_dir, stem, failure_records)
            logger.info("region_recognition: wrote %d failure record(s) to %s", len(failure_records), path)

    viz_items: list[VizItem] = []
    for s in samples[:viz_examples]:
        lines = []
        for enc in encoders:
            rec = preds.get(enc.name, {}).get(s.uid, [])
            shown = ", ".join(f"“{gt}”→“{pred}”{' ✓' if ok else ' ✗'}"
                              for gt, pred, ok, _i in rec[:3])
            lines.append(f"<b>{enc.name}</b>: {shown}")
        # Masked GT gets the ovseg_regions-style panel row (image · GT segments
        # coloured by class · one predicted-colour panel per encoder, shared
        # palette). Box-only datasets keep the original boxes panel.
        masked = [(i, ins, ins.mask) for i, ins in enumerate(s.instances)]
        masked = [(i, ins, m) for i, ins, m in masked if m is not None]
        if masked:
            img = cache.image(s)
            names: list[str] = []      # one list per image → consistent colours
            cols: dict[str, int] = {}

            def _col(name: str) -> int:
                if name not in cols:
                    cols[name] = len(names)
                    names.append(name)
                return cols[name]

            # Paint large→small so small segments stay visible (the panoptic
            # PNG convention; also what ovseg's stuff-then-things recipe does).
            order = sorted(masked, key=lambda t: -int(t[2].sum()))
            gt_map = np.full((s.height, s.width), -1, dtype=np.int32)
            for _i, ins, m in order:
                gt_map[m] = _col(ins.label)
            panels = [("image", viz.plain(img, title=f"image {s.image_id}")),
                      ("GT", viz.argmax_seg_overlay(img, gt_map, names, title="GT"))]
            for enc in encoders:
                rec = preds.get(enc.name, {}).get(s.uid, [])
                by_idx = {idx: pred for _gt, pred, _ok, idx in rec}
                pred_map = np.full((s.height, s.width), -1, dtype=np.int32)
                for i, _ins, m in order:
                    if i in by_idx:
                        pred_map[m] = _col(by_idx[i])
                panels.append((enc.name, viz.argmax_seg_overlay(
                    img, pred_map, names, title=enc.name)))
        else:
            boxes = [ins.box_xywh_norm for ins in s.instances]
            panels = [("GT regions", viz.boxes_overlay(
                cache.image(s), [(boxes, "#2ca02c", "GT")],
                title=f"{len(boxes)} GT region(s)"))]
        viz_items.append(VizItem(title=f"image {s.image_id}", caption="<br>".join(lines),
                                 panels=panels))

    region_desc = (
        f"GT {'masks' if source == 'mask' else 'boxes'}" if region_opts.region_source == "gt"
        else f"a predicted region (region_source={region_opts.region_source!r}, match_iou="
             f"{region_opts.match_iou}, falling back to the GT box on a localization miss)"
    )
    note = (
        f"Region features pooled from {region_desc} through the "
        "attention-pooling head, ranked against the per-image candidate set "
        "(present + hard-negative phrases for SACo-Gold; dataset vocabulary for COCO). "
        "region_top5 counts only regions with >5 candidates (n_top5_regions) — small candidate "
        "sets would trivially inflate it. neg_outrank_rate = fraction of GT regions where a "
        "hard-negative phrase outscored the true label (false-positive confusion; lower = better)."
        + (" region_localization_miss_rate = fraction of instances where the predicted detector "
           "found no box clearing match_iou against the GT box (fell back to GT geometry). "
           "There are THREE top-1 numbers here and they answer different questions. "
           "region_top1 (over ALL instances) is GT-fallback CONTAMINATED: on a localization miss "
           "the encoder is handed the oracle GT box for free, so it can still score a hit on "
           "exactly the instances the detector failed — it is therefore an optimistic upper bound "
           "and is NOT comparable to detector_recognition's top1. "
           "region_top1_strict keeps the same denominator (ALL instances) but counts a "
           "localization miss as WRONG, regardless of what the fallback-pooled GT region happened "
           "to predict — this is the end-to-end detect→pool→classify number, and the ONLY one "
           "directly comparable to detector_recognition's top1 (which is strict in exactly this "
           "way). region_top1_among_localized (n_localized_regions) instead restricts top-1 to the "
           "instances that actually matched a detection, isolating the classification error from "
           "the localization error — that is the counterpart of detector_recognition's "
           "acc_among_localized. So: read region_top1_strict against a detector's top1 and "
           "region_top1_among_localized against its acc_among_localized; never region_top1 against "
           "either."
           if region_opts.region_source != "gt" else "")
        + (" Because a *_vocab_* source runs the exact per-image detection sweep and matcher "
           "detector_recognition uses (cached_{sam3,owlv2}_detections / match_gt_detection), this "
           "localized subset is IDENTICAL to the one that detector's acc_among_localized is "
           "computed on, and both tasks then score the same instances against the same GT — so the "
           "two PAIRS are directly comparable: region_top1_strict vs that detector's top1 (end to "
           "end) and region_top1_among_localized vs its acc_among_localized (classification only). "
           "Does re-scoring the detector's own detections with region pooling beat its own label?"
           if region_opts.region_source in _VOCAB_REGION_SOURCES else "")
    )
    # The variant is what keeps region sources APART in the report: results are
    # grouped by (task, variant), so scoring one dataset under several sources
    # (the whole point of this config) would otherwise collapse into one row.
    # gt -> the GT geometry actually used ("box"/"mask"); otherwise the source.
    variant = source if region_opts.region_source == "gt" else region_opts.region_source
    # A non-default readout is a DIFFERENT computation on the same region, so it
    # must not share a metric key with pooling (crop/region_top1 vs mask/...).
    if readout != "pool":
        variant = f"{variant}_{readout}"
    return TaskResult("region_recognition", dataset_label, metrics, note, viz_items,
                      variant=variant)
