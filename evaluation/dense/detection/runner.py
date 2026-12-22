"""OWL localization (per-image query bank incl. hard negatives).

The detection metric is :class:`evaluation.metrics.detection.OwlEvalAccumulator`
— grounding recall@k plus COCO mAP computed by torchmetrics
``MeanAveragePrecision`` with the pinned ``pycocotools`` backend (i.e. the
official COCOeval accumulation). Candidates matched to absent (hard-negative)
phrases become mAP false positives. The AP is the official metric; it is not
leaderboard-comparable because the *detection producer* is a frozen-VLM/OWL-head
readout (no NMS, argmax class per box), not because of the metric — see the
accumulator's module docstring.
"""

from __future__ import annotations

import torch

from evaluation.metrics.detection import OwlEvalAccumulator

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, global_candidate_bank
from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    xywh_norm_to_cxcywh,
)
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample


def _owl_candidates(encoder, tokens, qemb, top_k):
    """Per-image (boxes, class logits vs query bank, objectness) for one encoder."""
    out = encoder.detect(tokens)
    pred_boxes = out["pred_boxes"][0]   # (P, 4) cxcywh [0,1]
    objectness = out["objectness"][0]   # (P,)
    token_embed = out["token_embed"]
    if encoder.semantic_variant == "per_token" and token_embed is not None:
        return pred_boxes, encoder.score(token_embed[0], qemb), objectness
    p = objectness.shape[0]
    k = min(top_k, p)
    top = objectness.topk(k).indices
    cand_boxes = pred_boxes[top]
    per_idx = [
        box_cxcywh_to_patch_indices(
            tuple(b.tolist()), image_size=encoder.image_size,
            patch_size=encoder.patch_size, grid_size=encoder.grid_size, min_overlap=0.0,
        )
        for b in cand_boxes
    ]
    pad, mask, img_idx = indices_to_bags(per_idx, [0] * k, encoder.device)
    sem = encoder.region_pool(tokens, pad, mask, img_idx)
    return cand_boxes, encoder.score(sem, qemb), objectness[top]


def task_owl_localization(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    top_k: int = 100,
    iou_thr: float = 0.5,
    detection_score: str = "class_x_objectness",
    viz_examples: int = 4,
    viz_top_n: int = 12,
) -> TaskResult:
    """OWL localization for every detection-capable encoder (one column each).

    ``detection_score`` selects how a candidate is ranked for mAP:
    ``"class_x_objectness"`` (the score the heads are trained against) or
    ``"class"`` alone — the OWLv2 paper trains the objectness head jointly but
    drops it at inference, so ``"class"`` is the paper-faithful ablation.
    Grounding recall ranks by class similarity either way.

    Viz shows all OWL models side by side per image: the top-``viz_top_n``
    predictions ranked by that same detection score, each box coloured by
    objectness and labelled with its predicted class + prob.
    """
    metrics: dict[str, dict[str, float]] = {}
    viz_uids = [s.uid for s in samples[:viz_examples]]
    # viz_draw[sample.uid][enc.name] = (drawn_boxes, gt_xywh, n_neg, n_cand)
    viz_draw: dict = {uid: {} for uid in viz_uids}

    for enc in encoders:
        emb = cache.text_embedder(enc)
        emb.warm([c for s in samples for c in s.candidate_labels(global_vocab)])
        global_cand = global_candidate_bank(global_vocab, emb)
        meter = OwlEvalAccumulator(
            iou_thr=iou_thr, recall_ks=(1, 5, 10),
            detection_score=detection_score, compute_map=True,
        )
        for s in samples:
            if s.negative_labels or global_cand is None:
                cand = s.candidate_labels(global_vocab)
                cidx = {c: i for i, c in enumerate(cand)}
                qemb = emb(cand)  # (Q, D)
            else:
                cand, cidx, qemb = global_cand
            tokens = cache.tokens(enc, s)
            cand_boxes, cand_logits, cand_obj = _owl_candidates(enc, tokens, qemb, top_k)

            gt_boxes, gt_qidx = [], []
            for ins in s.instances:
                if ins.label not in cidx:
                    continue
                gt_boxes.append(xywh_norm_to_cxcywh(ins.box_xywh_norm))
                gt_qidx.append(cidx[ins.label])
            if not gt_boxes:
                continue
            meter.update(
                cand_boxes=cand_boxes,
                cand_class_logits=cand_logits,
                cand_objectness=cand_obj,
                gt_boxes=torch.tensor(gt_boxes, dtype=torch.float32, device=enc.device),
                gt_query_idx=torch.tensor(gt_qidx, dtype=torch.long, device=enc.device),
                query_strings=list(cand),
                image_size=(s.width, s.height),
            )

            if s.uid in viz_draw:
                det = cand_logits.sigmoid()
                if detection_score == "class_x_objectness":
                    det = det * cand_obj.sigmoid().unsqueeze(1)
                best_score, best_q = det.max(dim=1)
                order = torch.argsort(best_score, descending=True)[:viz_top_n]
                drawn = []
                for j in order.tolist():
                    cx, cy, w, h = cand_boxes[j].tolist()
                    drawn.append({
                        "box": (cx - 0.5 * w, cy - 0.5 * h, w, h),
                        "objectness": float(cand_obj[j].sigmoid()),
                        "label": cand[int(best_q[j])],
                        "classprob": float(cand_logits[j, best_q[j]].sigmoid()),
                    })
                gt_xywh = [ins.box_xywh_norm for ins in s.instances if ins.label in cidx]
                viz_draw[s.uid][enc.name] = (drawn, gt_xywh, len(s.negative_labels), len(cand))

        metrics[enc.name] = {k: float(v) for k, v in meter.compute().items()}

    # Side-by-side: one VizItem per image, one panel per OWL model.
    viz_items: list[VizItem] = []
    uid2sample = {s.uid: s for s in samples}
    for uid in viz_uids:
        per_enc = viz_draw.get(uid, {})
        if not per_enc:
            continue
        s = uid2sample[uid]
        panels = [
            (enc.name, viz.pred_overlay(cache.image(s), gt_xywh, drawn, title=enc.name))
            for enc in encoders
            if (d := per_enc.get(enc.name)) is not None
            for drawn, gt_xywh, _, _ in [d]
        ]
        n_neg = next((v[2] for v in per_enc.values()), 0)
        n_cand = next((v[3] for v in per_enc.values()), 0)
        viz_items.append(VizItem(
            title=f"image {s.image_id}",
            caption=f"Top-{viz_top_n} predictions per model: box edge = objectness (colourbar), "
            f"label = predicted class + calibrated prob; GT dashed green. Query bank = {n_cand} "
            f"phrases incl. {n_neg} hard negative(s).",
            panels=panels,
        ))

    score_desc = (
        "sigmoid(class)·sigmoid(objectness)" if detection_score == "class_x_objectness"
        else "sigmoid(class) alone"
    )
    note = (
        "OWL detection head; candidates scored vs the per-image query bank (present + hard "
        "negatives). Grounding recall ranks predictions by class similarity (IoU≥0.5 hit); mAP is "
        "COCO-style — predictions matched to absent (hard-negative) phrases are false positives "
        "that depress it. per_token vs region_pool candidate generation auto-detected per encoder. "
        f"Detection score = {score_desc} (detection_score={detection_score!r})."
    )
    return TaskResult("detection", dataset_label, metrics, note, viz_items)
