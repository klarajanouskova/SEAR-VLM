"""Validation / benchmark metrics for OWL-style open-vocabulary detection.

Shared by finetune-side validation and the dense benchmark (imported via
:mod:`evaluation.metrics`). Two complementary metrics, accumulated over a pass
by :class:`OwlEvalAccumulator`:

- **Grounding recall@k** (the robust, early-signal metric): for each GT box,
  rank the candidate predictions by their similarity to that box's GT label
  query and check whether any of the top-k predictions overlaps the GT box at
  ``IoU >= iou_thr``. Reported as ``recall@1`` / ``recall@5`` plus the mean
  IoU of the single highest-scoring prediction (``top1_iou``). Variant- and
  localisation-quality-agnostic, so it gives a usable number even before boxes
  are good.

- **Detection mAP** (COCO-style): the faithful detection metric, computed by
  ``torchmetrics`` ``MeanAveragePrecision`` with ``backend="pycocotools"`` — i.e.
  the OFFICIAL ``pycocotools`` ``COCOeval`` accumulation (AP over IoU
  0.50:0.05:0.95, AP@50/75, 101-point recall interpolation, the top-100
  detections cap, AR@1/10/100, and small/medium/large area buckets). The backend
  is pinned so the numbers are guaranteed identical to ``COCOeval`` regardless of
  the torchmetrics default.

  The candidate **vocabulary** is the per-image query bank (the in-image +
  in-batch/hard-negative labels the collator/eval built); a running
  ``label -> class-id`` map keyed on the query STRING keeps class ids stable
  across images so ``torchmetrics`` aggregates per-category over the whole pass.
  Each candidate box contributes ONE detection at its top-scoring class.

  Why the numbers are NOT leaderboard-comparable (and why a hand-built
  ``COCOeval`` results-json pipeline would report the very same figure): the
  metric is official, but the DETECTION PRODUCER is a frozen-VLM + OWL-head
  readout, not a converged detector. OWL is a DETR-style set predictor whose
  bipartite matching is *supposed* to suppress duplicates so no NMS is needed —
  but in these checkpoints objectness is an under-trained plateau with
  near-duplicate top boxes, and no NMS fallback is applied, so duplicates land as
  false positives. Add (b) objectness-top-k / per-token proposals and (c) one
  argmax class per box (not OWLv2's per-query multi-detection), and the absolute
  AP sits below a trained detector's. The remedy is a better-trained objectness
  head, not a different metric — so we keep the official pycocotools AP as-is.

The accumulator is fed per image with already-scored candidates (boxes,
class logits over the query bank, objectness) — the caller produces those
(it owns the backbone + the per-variant semantic path); everything here is pure
tensor / torchmetrics bookkeeping.
"""
from __future__ import annotations

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from util.boxes import box_cxcywh_to_xyxy, box_iou_cxcywh


class OwlEvalAccumulator:
    """Accumulate grounding-recall and detection-mAP over a validation pass.

    Args:
        iou_thr: IoU threshold for a grounding-recall hit (default 0.5).
        recall_ks: the ``k`` values to report recall at (default (1, 5)).
        detection_score: which score ranks a candidate for mAP —
            ``"class_x_objectness"`` (default) uses
            ``sigmoid(class) * sigmoid(objectness)``, the score the OWL heads are
            trained against; ``"class"`` uses ``sigmoid(class)`` alone, which is
            the OWLv2 *paper's* inference protocol (the objectness head is trained
            jointly but dropped at test time). Grounding recall ignores this and
            always ranks by class similarity — it measures text-localisation.
        compute_map: when False, skip the (relatively expensive) torchmetrics
            mAP and report only grounding recall.
    """

    #: The scores a candidate can be ranked by (see ``detection_score``).
    DETECTION_SCORES = ("class_x_objectness", "class")

    def __init__(
        self,
        *,
        iou_thr: float = 0.5,
        recall_ks: tuple[int, ...] = (1, 5),
        detection_score: str = "class_x_objectness",
        compute_map: bool = True,
    ):
        self.iou_thr = float(iou_thr)
        self.recall_ks = tuple(int(k) for k in recall_ks)
        self.detection_score = str(detection_score)
        if self.detection_score not in self.DETECTION_SCORES:
            raise ValueError(
                f"detection_score={detection_score!r} invalid; "
                f"choose one of {list(self.DETECTION_SCORES)}."
            )
        self.compute_map = bool(compute_map)

        self._n_gt = 0
        self._hits = {k: 0 for k in self.recall_ks}
        self._top1_iou_sum = 0.0
        self._label2id: dict[str, int] = {}
        # True once any update fed pixel-scaled boxes (image_size given) — only
        # then are the COCO small/medium/large area buckets meaningful, so the
        # per-size keys are emitted just for those (pixel) runs.
        self._pixel_scaled = False
        # cpu metric: detections/targets are small per image; keeping it on CPU
        # avoids GPU-memory growth across a long val set and is plenty fast.
        # warn_on_many_detections off: the per_token variant scores every patch
        # token as a candidate (>100/image); torchmetrics keeps the top-100 (the
        # standard COCO cap), which is the intended behaviour here, not an error.
        # backend="pycocotools": use the official COCOeval accumulation (pinned so
        # the number can't silently drift with the torchmetrics default backend).
        # sync_on_compute=False: OWL validation is replicated across ranks
        # (the task sets replicated_val_loader_under_ddp, so every rank evaluates
        # the FULL val set), so each rank already has complete mAP state. The
        # default cross-rank sync at .compute() would (a) be wrong — it would
        # combine N identical copies — and (b) crash under DDP, because the
        # metric state lives on CPU (we feed .cpu() boxes) while the process
        # group is NCCL ("No backend type associated with device type cpu").
        self._map = (
            MeanAveragePrecision(
                box_format="xyxy", backend="pycocotools", sync_on_compute=False,
            )
            if compute_map else None
        )
        if self._map is not None:
            # Attribute (not a constructor kwarg in torchmetrics): silence the
            # >100-detections warning — the top-100 cap is intended COCO behaviour.
            self._map.warn_on_many_detections = False

    def _class_id(self, label: str) -> int:
        cid = self._label2id.get(label)
        if cid is None:
            cid = len(self._label2id)
            self._label2id[label] = cid
        return cid

    @torch.no_grad()
    def update(
        self,
        *,
        cand_boxes: torch.Tensor,        # (C, 4) cxcywh in [0, 1]
        cand_class_logits: torch.Tensor,  # (C, Q) similarity logits vs query bank
        cand_objectness: torch.Tensor,   # (C,) objectness logits
        gt_boxes: torch.Tensor,          # (G, 4) cxcywh in [0, 1]
        gt_query_idx: torch.Tensor,      # (G,) column into the query bank
        query_strings: list[str],        # length Q
        image_size: tuple[int, int] | None = None,  # (W, H) px; enables per-size AP/AR
    ) -> None:
        """Accumulate one image's contribution. No-op when it has no GT.

        When ``image_size`` is given, the boxes fed to the mAP metric are scaled
        to pixels so torchmetrics' COCO small/medium/large area buckets are
        meaningful (the overall map/mar are scale-invariant, unchanged). When it
        is ``None`` (e.g. in-training val) boxes stay normalised and only the
        size-agnostic metrics are reported.
        """
        g = gt_boxes.shape[0]
        if g == 0:
            return
        cand_boxes = cand_boxes.float()
        gt_boxes = gt_boxes.float()
        class_prob = cand_class_logits.float().sigmoid()      # (C, Q)

        # --- grounding recall: rank candidates by the GT label's column ---
        ious = box_iou_cxcywh(cand_boxes, gt_boxes)            # (C, G)
        for j in range(g):
            col = int(gt_query_idx[j].item())
            scores_j = class_prob[:, col]                     # (C,)
            order = torch.argsort(scores_j, descending=True)
            iou_ordered = ious[order, j]
            self._n_gt += 1
            self._top1_iou_sum += float(iou_ordered[0].item())
            for k in self.recall_ks:
                if bool((iou_ordered[:k] >= self.iou_thr).any().item()):
                    self._hits[k] += 1

        # --- detection mAP: one detection per candidate at its top class ---
        if self._map is not None:
            if self.detection_score == "class_x_objectness":
                det_prob = class_prob * cand_objectness.float().sigmoid().unsqueeze(1)
            else:
                det_prob = class_prob
            top_score, top_q = det_prob.max(dim=1)            # (C,), (C,)
            det_labels = torch.tensor(
                [self._class_id(query_strings[int(q.item())]) for q in top_q],
                dtype=torch.long,
            )
            gt_labels = torch.tensor(
                [self._class_id(query_strings[int(gt_query_idx[j].item())]) for j in range(g)],
                dtype=torch.long,
            )
            if image_size is not None:
                w, h = float(image_size[0]), float(image_size[1])
                scale = torch.tensor([w, h, w, h], device=cand_boxes.device)
                pred_xyxy = box_cxcywh_to_xyxy(cand_boxes * scale).cpu()
                gt_xyxy = box_cxcywh_to_xyxy(gt_boxes * scale).cpu()
                self._pixel_scaled = True
            else:
                pred_xyxy = box_cxcywh_to_xyxy(cand_boxes).cpu()
                gt_xyxy = box_cxcywh_to_xyxy(gt_boxes).cpu()
            self._map.update(
                preds=[{"boxes": pred_xyxy, "scores": top_score.cpu(), "labels": det_labels}],
                target=[{"boxes": gt_xyxy, "labels": gt_labels}],
            )

    def compute(self) -> dict[str, float]:
        """Return the accumulated metrics as a flat ``{name: value}`` dict."""
        n = max(1, self._n_gt)
        metrics: dict[str, float] = {
            "grounding_recall@1": self._hits.get(1, 0) / n,
            "grounding_top1_iou": self._top1_iou_sum / n,
            "n_gt": float(self._n_gt),
        }
        for k in self.recall_ks:
            metrics[f"grounding_recall@{k}"] = self._hits[k] / n
        if self._map is not None and self._n_gt > 0:
            m = self._map.compute()
            # Size-agnostic AP + COCO Average Recall (AR) at 1/10/100 max-dets.
            # AR is largely duplicate-robust, so the map↔mar gap exposes the
            # precision cost of duplicate boxes.
            for key in ("map", "map_50", "map_75", "mar_1", "mar_10", "mar_100"):
                if key in m:
                    metrics[key] = float(m[key].item())
            # Per-object-size AP/AR (COCO small/medium/large) — only meaningful
            # when boxes were pixel-scaled; torchmetrics returns -1 for an empty
            # size bucket, which we drop.
            if self._pixel_scaled:
                for key in ("map_small", "map_medium", "map_large",
                            "mar_small", "mar_medium", "mar_large"):
                    v = float(m[key].item()) if key in m else -1.0
                    if v >= 0:
                        metrics[key] = v
        return metrics
