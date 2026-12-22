"""OWL-style open-vocabulary detection / grounding task over SigLIP2.

Stacks small, fully-trained dense heads (box regression, objectness, and — for
the per-token variant — a per-token class projection; see
:mod:`finetune.heads.owl_head`) on top of a LoRA'd SigLIP2 vision tower and
trains them OWL/DETR-style on the SAM-refined VG + DataComp boxes.

Two orthogonal axes, both selectable from config (``cfg.owl``):

``mode``
    * ``detection`` (default) — the model localises: per-token box + objectness
      predictions are Hungarian-matched to the GT boxes, with focal
      classification + L1 + GIoU + objectness losses.
    * ``grounding`` — boxes are GIVEN (the SAM-refined GT); only the semantic
      matching between region features and the text queries is trained (no box
      regression / matching). The lightweight "region grounding" baseline.

``semantic_variant``
    * ``per_token`` — the original OWL formulation: each patch token is
      projected to a semantic vector; the class logit is its similarity to the
      query embedding.
    * ``region_pool`` — instead of a per-token vector, the semantic feature is
      obtained by **pooling the patch tokens inside the box region** (the
      backbone's attention-pooling head). ``cfg.owl.pool_box_source`` chooses
      whether the pooled region is the matched **GT** box (``gt``,
      teacher-forced — start here) or the **predicted** box (``predicted``,
      inference-consistent — switch on once boxes become meaningful). At
      inference there are no GT boxes, so eval always pools predicted boxes.

Negatives follow the in-image + in-batch scheme: the collator builds a batch
query bank (the union of labels in the batch); a label present in one image is
a negative query for every other image.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from finetune.adapters import apply_strategy
from finetune.dist_utils import reduce_num_boxes
from finetune.heads.contrastive_scaler import ContrastiveScaler
from finetune.heads.owl_head import OwlDetectionHead
from finetune.losses.in_batch_siglip import InBatchSigLIPLoss
from finetune.losses.tips_local_global import parse_tips_config, tips_loss_for_batch
from finetune.losses.owl_detection import (
    HungarianMatcher,
    classification_loss_matched,
    classification_loss_per_token,
    geometry_losses,
)
from finetune.owl_eval import OwlEvalAccumulator
from finetune.tasks.base import TrainingTask
from finetune.tasks.common import (
    apply_monitor_override,
    build_train_val_sets,
    resolve_global_loss_weight,
)
from regions.patch_mapping import bbox_to_patch_indices_fractional

if TYPE_CHECKING:
    from models.finetune_adapter import FinetuneAdapter

logger = logging.getLogger(__name__)


class OwlDetectionTask(TrainingTask):
    """OWL-style detection / grounding training (see module docstring)."""

    # Validation iterates the full (unsharded) val set on every rank and
    # accumulates metrics collective-free (torchmetrics per rank → identical
    # numbers), so checkpoint decisions stay in sync without cross-rank gathers.
    replicated_val_loader_under_ddp = True

    monitor = "val/grounding_recall@1"
    monitor_mode = "max"

    def __init__(
        self,
        adapter: "FinetuneAdapter",
        head: OwlDetectionHead,
        scaler: ContrastiveScaler,
        matcher: HungarianMatcher,
        cfg: DictConfig,
    ):
        super().__init__()
        self.adapter = adapter
        self.head = head
        self.scaler = scaler
        self.matcher = matcher
        self._cfg = cfg
        owl = cfg.owl
        self.mode = str(owl.get("mode", "detection"))
        if self.mode not in ("detection", "grounding"):
            raise ValueError(f"owl.mode={self.mode!r} invalid; choose detection|grounding.")
        self.semantic_variant = str(owl.semantic_variant)
        self.pool_box_source = str(owl.get("pool_box_source", "gt"))
        if self.pool_box_source not in ("gt", "predicted"):
            raise ValueError(
                f"owl.pool_box_source={self.pool_box_source!r} invalid; choose gt|predicted."
            )
        self.min_overlap = float(owl.get("min_overlap", 0.25))
        self.focal_alpha = float(owl.get("focal_alpha", 0.25))
        self.focal_gamma = float(owl.get("focal_gamma", 2.0))
        # Objectness target. "binary" (default): 1 for matched tokens, 0 else.
        # "class_score" (OWL-style): matched tokens regress to their predicted
        # GT-class score (stop-grad), background to 0 — so objectness tracks the
        # semantic confidence. Only meaningful for per_token (region_pool has no
        # per-token class score before pooling → falls back to binary).
        self._obj_target_mode = str(owl.get("objectness_target", "binary"))
        if self._obj_target_mode not in ("binary", "class_score"):
            raise ValueError(
                f"owl.objectness_target={self._obj_target_mode!r} invalid; "
                "choose 'binary' or 'class_score'."
            )
        # Loss weights.
        lw = owl.get("loss_weights", {}) or {}
        self.w_obj = float(lw.get("objectness", 1.0))
        self.w_l1 = float(lw.get("bbox", 5.0))
        self.w_giou = float(lw.get("giou", 2.0))
        self.w_cls = float(lw.get("classification", 1.0))
        # Eval knobs.
        ev = owl.get("eval", {}) or {}
        self._eval_iou_thr = float(ev.get("iou_thr", 0.5))
        self._eval_top_k = int(ev.get("top_k", 100))
        self._eval_compute_map = bool(ev.get("compute_map", True))
        self._eval_detection_score = str(ev.get("detection_score", "class_x_objectness"))
        # Sigmoid-threshold multilabel classification over GT regions (val/mlc_*).
        # Scored from the region features already pooled during the val pass — no
        # extra ViT forward. See finetune.val_metrics.multilabel_classification.
        vm = ev.get("val_metrics", {}) or {}
        self._mlc_enabled = bool(vm.get("enabled", False))
        self._mlc_thresholds = [float(t) for t in (vm.get("thresholds") or [0.5])]
        # Oracle region classification: given the GT boxes, pool each region and
        # check whether its true label out-ranks the batch's other labels
        # (val/oracle_region_top{1,5}). This is the localisation-free upper bound
        # on the semantic head — it isolates "can the region be named?" from "can
        # the box be found?". Reuses the regions pooled for the multilabel metric,
        # so it adds only a small matmul. On by default (cheap, purely additive).
        orc = ev.get("oracle_region", {}) or {}
        self._oracle_enabled = bool(orc.get("enabled", True))
        # ImageNet-train zero-shot top-1/5 (val/in1k_*) — the standard backbone
        # health check used across the repo. Config lives at the top-level
        # cfg.eval.in1k (not owl.eval); the loader+prompt classifier are built
        # once and reused via this cache. See finetune.in1k_zeroshot.
        self._in1k_cache: dict = {}
        self._last_diag: dict = {}

        # Optional global whole-image ↔ caption alignment term, blended as
        # ``w*global + (1-w)*detection`` (mirrors RegionContrastiveTask). Anchors
        # the global image representation while the dense heads learn regions.
        # Fail-fast weight parsing shared with the other tasks.
        data = cfg.get("data", {}) or {}
        self._include_global = bool(data.get("include_global", False))
        self._global_weight = resolve_global_loss_weight(cfg) if self._include_global else 0.0
        self._global_loss_fn: InBatchSigLIPLoss | None = (
            InBatchSigLIPLoss(soft_match=False) if self._include_global else None
        )

        # Optional TIPS local→global term: aligns each patch's MAP-head readout to
        # the image's global embedding (in-batch contrastive), added as
        # ``loss + w_tips * tips``. Keeps per-patch dense features in the global's
        # text-aligned space — counters the dense-seg collapse region-pool
        # finetuning induces. Shared fail-fast parsing + chunked application.
        (self._include_tips, self._tips_weight,
         self._tips_loss_fn, self._tips_chunk) = parse_tips_config(cfg)

        if self.mode == "grounding":
            # Boxes are given: the box + objectness heads are never trained, so
            # freeze them — leaving them trainable would (a) waste params and
            # (b) trip DDP's find_unused_parameters=False on the missing grads.
            for p in self.head.box_head.parameters():
                p.requires_grad = False
            for p in self.head.objectness_head.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter: "FinetuneAdapter") -> "OwlDetectionTask":
        owl = cfg.get("owl")
        if owl is None:
            raise ValueError("owl_detection task requires an `owl` config block.")
        init_scale, init_bias = adapter.vlm.logit_calibration()
        scaler = ContrastiveScaler(init_scale, init_bias)
        head = OwlDetectionHead(
            embed_dim=adapter.embed_dim,
            grid_size=adapter.grid_size,
            semantic_variant=str(owl.semantic_variant),
        )
        m = owl.get("matcher", {}) or {}
        matcher = HungarianMatcher(
            w_class=float(m.get("class", 1.0)),
            w_bbox=float(m.get("bbox", 5.0)),
            w_giou=float(m.get("giou", 2.0)),
        )
        # Apply the adapter strategy (LoRA on the vision tower) AFTER reading the
        # calibration so the live logit_scale/bias are still available.
        apply_strategy(adapter, cfg.adapter.name, **cfg.adapter.get("kwargs", {}))
        task = cls(adapter=adapter, head=head, scaler=scaler, matcher=matcher, cfg=cfg)
        apply_monitor_override(task, cfg)
        return task

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _encode_queries(self, query_strings: list[str]) -> torch.Tensor | None:
        """Encode the batch query bank → ``(Q, D)`` (or ``None`` when empty)."""
        if not query_strings:
            return None
        if self.adapter.text_tower_trainable:
            return self.adapter.text_features(query_strings)
        return self.adapter.frozen_text_features(query_strings)

    def _boxes_to_patch_bags(self, boxes_cxcywh: torch.Tensor, image_slots: torch.Tensor):
        """Map normalised cxcywh boxes → padded patch-index bags for pooling.

        Returns ``(indices_pad (M,K_max), mask (M,K_max), image_idx (M,))`` on
        the task device. A box that covers no patch at the ``min_overlap``
        threshold falls back to the single patch containing its centre, so every
        region always has ≥1 patch (an empty bag would make the attention pool
        NaN).
        """
        device = self._device()
        g = self.adapter.grid_size
        img_size = self.adapter.image_size
        patch = self.adapter.patch_size
        boxes = boxes_cxcywh.detach().float().cpu()
        per_box_idx: list[list[int]] = []
        for cx, cy, w, h in boxes.tolist():
            x0 = (cx - 0.5 * w) * img_size
            y0 = (cy - 0.5 * h) * img_size
            x1 = (cx + 0.5 * w) * img_size
            y1 = (cy + 0.5 * h) * img_size
            idx, _ = bbox_to_patch_indices_fractional(
                (x0, y0, x1, y1), image_size=img_size, patch_size=patch,
                min_overlap=self.min_overlap,
            )
            if not idx:
                col = min(max(int(cx * g), 0), g - 1)
                row = min(max(int(cy * g), 0), g - 1)
                idx = [row * g + col]
            per_box_idx.append(idx)

        k_max = max(len(i) for i in per_box_idx)
        m = len(per_box_idx)
        pad = torch.full((m, k_max), -1, dtype=torch.long)
        mask = torch.zeros(m, k_max, dtype=torch.bool)
        for i, idx in enumerate(per_box_idx):
            pad[i, : len(idx)] = torch.tensor(idx, dtype=torch.long)
            mask[i, : len(idx)] = True
        return pad.to(device), mask.to(device), image_slots.to(device)

    def _masked_mean_tokens(self, token_embed, pad, mask, image_idx):
        """Masked mean of per-token embeds over each region's patch bag → ``(M, D)``."""
        per = token_embed[image_idx]                      # (M, P, D)
        safe = pad.clamp(min=0)
        gather_idx = safe.unsqueeze(-1).expand(-1, -1, per.shape[-1])
        gathered = torch.gather(per, 1, gather_idx)       # (M, K_max, D)
        mf = mask.unsqueeze(-1).to(gathered.dtype)
        summed = (gathered * mf).sum(dim=1)
        cnt = mask.sum(dim=1, keepdim=True).clamp(min=1).to(gathered.dtype)
        return summed / cnt

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def forward(self, batch: dict) -> torch.Tensor:
        # The mode forwards also hand back their ViT tokens so the TIPS term can
        # reuse them — both encode the same ``batch["pixel_values"]``, so a
        # second dense forward would only recompute identical tokens.
        base, tokens = (
            self._grounding_forward(batch) if self.mode == "grounding"
            else self._detection_forward(batch)
        )
        if self._include_global:
            global_loss = self._global_loss(batch)
            if global_loss is not None:
                # Detached GPU scalar; ``step_logs`` .item()s it on the trainer's
                # log cadence only, so the hot path never blocks on a D2H sync.
                self._last_diag["loss_global"] = global_loss.detach()
                # w*global + (1-w)*detection (mirrors crop/region combine_losses).
                base = self._global_weight * global_loss + (1.0 - self._global_weight) * base
        if self._include_tips:
            tips_loss = self._tips_loss(batch, tokens=tokens)
            if tips_loss is not None:
                self._last_diag["loss_tips"] = tips_loss.detach()
                base = base + self._tips_weight * tips_loss
        return base

    def _tips_loss(
        self, batch: dict, tokens: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """TIPS local→global alignment over the (augmented) detection image.

        Shared chunked + gradient-checkpointed implementation
        (:func:`finetune.losses.tips_local_global.tips_loss_for_batch`) — the
        unchunked variant pooled all ``B*P`` single-token bags in one call and
        OOM'd at large batch. ``tokens`` is the detection/grounding forward's
        grad-carrying ViT output for the SAME ``batch["pixel_values"]`` (the
        global term's ``global_pixel_values`` are different, un-augmented pixels
        and cannot be shared); reusing it saves the second dense forward without
        changing what TIPS trains. Opt-in (off by default).
        """
        # Reuse path: with grad-carrying tokens from the detection forward, TIPS
        # never touches pixels — don't move the batch to device just to pass it.
        pixel_values = (
            None if tokens is not None
            else batch["pixel_values"].to(self._device(), non_blocking=True)
        )
        return tips_loss_for_batch(
            self.adapter, self.scaler, self._tips_loss_fn, pixel_values,
            chunk_size=self._tips_chunk, tokens=tokens,
        )

    def _global_loss(self, batch: dict) -> torch.Tensor | None:
        """Whole-image ↔ caption in-batch SigLIP term (the global anchor).

        Uses the UN-augmented full image the collator stashes in
        ``global_pixel_values`` (detection crop/mosaic aug would break the caption
        match), encoded through the trained MAP head via ``adapter.image_features``.
        Text goes through the task's own query path (frozen, or text-LoRA when
        enabled). Returns ``None`` when the batch carries fewer than two captioned
        images (in-batch contrastive needs ≥2 for negatives); the step then uses the
        detection loss alone.

        DDP-correct: runs inside ``forward`` and touches only parameters the
        detection path already uses every step (vision LoRA + MAP pool head +
        scaler [+ text LoRA]), so no rank ever sees an unused parameter even when
        the term is skipped on some ranks but not others.
        """
        gpv = batch.get("global_pixel_values")
        texts = batch.get("global_texts") or []
        if gpv is None or gpv.shape[0] < 2 or len(texts) < 2:
            return None
        device = self._device()
        gimg = self.adapter.image_features(gpv.to(device, non_blocking=True))
        gtxt = self._encode_queries(list(texts))
        if gtxt is None:
            return None
        return self._global_loss_fn(self.scaler(gimg, gtxt))

    def _detection_forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Detection loss over one batch; returns ``(loss, patch_tokens)`` so
        ``forward`` can share the ViT output with the TIPS term."""
        device = self._device()
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        gt_boxes = [b.to(device) for b in batch["gt_boxes"]]
        gt_qidx = [q.to(device) for q in batch["gt_query_idx"]]
        query_strings = batch["query_strings"]
        b, _, _, _ = pixel_values.shape

        tokens = self.adapter.patch_tokens(pixel_values)     # (B, P, D)
        out = self.head(tokens)
        pred_boxes = out["pred_boxes"]                       # (B, P, 4)
        objectness = out["objectness"]                       # (B, P)
        token_embed = out["token_embed"]                     # (B, P, D) | None

        query_embed = self._encode_queries(query_strings)    # (Q, D) | None
        # World-mean, not local: under DDP a per-rank divisor would let a rank's
        # own box count set how hard its boxes push (see reduce_num_boxes).
        num_boxes = reduce_num_boxes(sum(int(g.shape[0]) for g in gt_boxes), device)

        # One tensor each — chained `a = b = zeros()` would alias them, which is
        # safe only while every update below rebinds (`x = x + ...`), and would
        # corrupt all four silently if anyone switched to `+=`.
        sum_obj = torch.zeros((), device=device)
        sum_l1 = torch.zeros((), device=device)
        sum_giou = torch.zeros((), device=device)
        sum_cls = torch.zeros((), device=device)
        pooled_slots, pooled_boxes, pooled_qidx = [], [], []
        n_matched = 0
        cls_ran = False

        for i in range(b):
            gb, qi = gt_boxes[i], gt_qidx[i]
            g = int(gb.shape[0])
            # Matching cost: per-token class prob (per_token) or objectness (region_pool).
            if self.semantic_variant == "per_token" and query_embed is not None and g > 0:
                class_logits_i = self.scaler(token_embed[i], query_embed)   # (P, Q)
                class_cost = -class_logits_i.sigmoid()[:, qi]               # (P, G)
            else:
                class_logits_i = None
                p = objectness.shape[1]
                class_cost = (-objectness[i].sigmoid()).unsqueeze(1).expand(p, max(g, 0))
            pred_idx, gt_idx = self.matcher.match_one(pred_boxes[i], gb, class_cost)
            n_matched += int(gt_idx.numel())

            # OWL-style objectness: matched tokens regress to their predicted
            # GT-class score (stop-grad), background stays 0. Needs per-token
            # class logits (per_token only); region_pool falls back to binary.
            obj_target = None
            if (
                self._obj_target_mode == "class_score"
                and class_logits_i is not None
                and gt_idx.numel() > 0
            ):
                obj_target = torch.zeros(
                    objectness.shape[1], device=objectness.device, dtype=objectness.dtype
                )
                matched_cls = (
                    class_logits_i[pred_idx, qi[gt_idx]].sigmoid().detach().to(obj_target.dtype)
                )
                obj_target[pred_idx] = matched_cls
            l_obj, l_l1, l_giou = geometry_losses(
                pred_boxes[i], objectness[i], gb, pred_idx, gt_idx,
                focal_alpha=self.focal_alpha, focal_gamma=self.focal_gamma,
                obj_target=obj_target,
            )
            sum_obj = sum_obj + l_obj
            sum_l1 = sum_l1 + l_l1
            sum_giou = sum_giou + l_giou

            if query_embed is None or g == 0:
                continue
            if self.semantic_variant == "per_token":
                sum_cls = sum_cls + classification_loss_per_token(
                    class_logits_i, pred_idx, qi[gt_idx],
                    focal_alpha=self.focal_alpha, focal_gamma=self.focal_gamma,
                )
                cls_ran = True
            else:  # region_pool — collect matched boxes to pool in one shot
                if self.pool_box_source == "gt":
                    boxes_to_pool = gb[gt_idx]
                else:  # predicted box (index build is non-diff anyway)
                    boxes_to_pool = pred_boxes[i][pred_idx].detach()
                pooled_boxes.append(boxes_to_pool)
                pooled_slots.append(torch.full((gt_idx.numel(),), i, dtype=torch.long))
                pooled_qidx.append(qi[gt_idx])

        if self.semantic_variant == "region_pool" and query_embed is not None and pooled_boxes:
            boxes_all = torch.cat(pooled_boxes, dim=0)
            slots_all = torch.cat(pooled_slots, dim=0)
            qidx_all = torch.cat(pooled_qidx, dim=0)
            pad, mask, img_idx = self._boxes_to_patch_bags(boxes_all, slots_all)
            sem = self.adapter.pool_regions_from_tokens(tokens, pad, mask, img_idx)
            matched_logits = self.scaler(sem, query_embed)      # (M, Q)
            sum_cls = sum_cls + classification_loss_matched(
                matched_logits, qidx_all,
                focal_alpha=self.focal_alpha, focal_gamma=self.focal_gamma,
            )
            cls_ran = True

        loss = (
            self.w_obj * sum_obj
            + self.w_l1 * sum_l1
            + self.w_giou * sum_giou
            + self.w_cls * sum_cls
        ) / num_boxes
        if not cls_ran:
            # No classification this step (no GT / empty query bank): keep the
            # class projection / scaler / pool head connected for DDP.
            loss = self.connect_all_trainable(loss)
        # Loss diagnostics stay as detached GPU scalars — ``float()`` here would
        # force a device sync EVERY step, but the trainer only reads
        # ``step_logs`` every ``log_every`` steps (which .item()s them there).
        self._last_diag = {
            "matched": float(n_matched),
            "num_boxes": float(num_boxes),
            "queries": float(len(query_strings)),
            "loss_obj": (sum_obj / num_boxes).detach(),
            "loss_bbox": (sum_l1 / num_boxes).detach(),
            "loss_giou": (sum_giou / num_boxes).detach(),
            "loss_cls": (sum_cls / num_boxes).detach(),
        }
        return loss, tokens

    def _grounding_forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Boxes given; train only the semantic matching (no box/objectness).

        Returns ``(loss, patch_tokens)`` — see ``_detection_forward``."""
        device = self._device()
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        gt_boxes = [b.to(device) for b in batch["gt_boxes"]]
        gt_qidx = [q.to(device) for q in batch["gt_query_idx"]]
        query_strings = batch["query_strings"]
        query_embed = self._encode_queries(query_strings)
        tokens = self.adapter.patch_tokens(pixel_values)
        token_embed = self.head(tokens)["token_embed"] if self.semantic_variant == "per_token" else None

        boxes, slots, qidx = [], [], []
        for i, (gb, qi) in enumerate(zip(gt_boxes, gt_qidx)):
            if gb.shape[0] == 0:
                continue
            boxes.append(gb)
            slots.append(torch.full((gb.shape[0],), i, dtype=torch.long))
            qidx.append(qi)
        # Collective — must run on every rank before the early return below.
        num_boxes = reduce_num_boxes(sum(int(q.numel()) for q in qidx), device)
        if query_embed is None or not boxes:
            # Keep the loss connected to trainable params so DDP all-reduce fires
            # (shared connector; matches the classification path at _detection_forward).
            return self.connect_all_trainable(), tokens

        boxes_all = torch.cat(boxes, dim=0)
        slots_all = torch.cat(slots, dim=0)
        qidx_all = torch.cat(qidx, dim=0)
        pad, mask, img_idx = self._boxes_to_patch_bags(boxes_all, slots_all)
        if self.semantic_variant == "per_token":
            sem = self._masked_mean_tokens(token_embed, pad, mask, img_idx)
        else:
            sem = self.adapter.pool_regions_from_tokens(tokens, pad, mask, img_idx)
        logits = self.scaler(sem, query_embed)
        loss = classification_loss_matched(
            logits, qidx_all, focal_alpha=self.focal_alpha, focal_gamma=self.focal_gamma,
        ) / num_boxes
        self._last_diag = {"num_boxes": float(num_boxes), "queries": float(len(query_strings))}
        return loss, tokens

    def step_logs(self) -> dict[str, float]:
        # ``_last_diag`` holds detached GPU scalars for the loss terms (see
        # ``_detection_forward`` / ``forward``); the D2H sync happens here, on
        # the trainer's log cadence, not on every training step.
        return {
            f"train/{k}": (v.item() if isinstance(v, torch.Tensor) else float(v))
            for k, v in (self._last_diag or {}).items()
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
        """Validation entry point: mode-specific region/detection metrics, the
        shared ImageNet-train zero-shot backbone check (val/in1k_*), and the
        downstream dev benchmark (val/dev/*).

        The in-store metrics above (grounding recall, oracle region top-1) are
        computed on held-out images of the *same annotation store* the model trains
        on, so they measure fit to the annotator. The val/dev/* keys are the
        downstream benchmark itself — select on those (see finetune/dense_val.py).
        """
        if self.mode == "grounding":
            metrics = self._grounding_evaluate(loader, accelerator)
        else:
            metrics = self._detection_evaluate(loader, accelerator)
        metrics.update(self.in1k_metrics(accelerator))
        metrics.update(self.dense_val_metrics(accelerator))
        return metrics

    @torch.no_grad()
    def _detection_evaluate(self, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
        meter = OwlEvalAccumulator(
            iou_thr=self._eval_iou_thr,
            recall_ks=(1, 5),
            detection_score=self._eval_detection_score,
            compute_map=self._eval_compute_map,
        )
        device = self._device()
        # GT-region features + labels for the multilabel metric, pooled from the
        # same tokens the detection eval already computes (no extra ViT pass).
        mlc_feats: list[torch.Tensor] = []
        mlc_labels: list[str] = []
        # Oracle region classification (GT boxes given) — accumulated per batch
        # since the query bank is per-batch (top-k must rank within the batch's
        # own label vocabulary, exactly like grounding eval).
        oracle_top1 = oracle_top5 = oracle_n = 0
        want_regions = self._mlc_enabled or self._oracle_enabled
        with accelerator.autocast():
            for batch in loader:
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                query_strings = batch["query_strings"]
                query_embed = self._encode_queries(query_strings)
                if query_embed is None:
                    continue
                tokens = self.adapter.patch_tokens(pixel_values)
                out = self.head(tokens)
                pred_boxes = out["pred_boxes"]       # (B, P, 4)
                objectness = out["objectness"]       # (B, P)
                token_embed = out["token_embed"]     # (B, P, D) | None
                if want_regions:
                    sem, labs, qidx = self._pool_gt_regions(batch, tokens, token_embed)
                    if sem is not None:
                        if self._mlc_enabled:
                            mlc_feats.append(sem.detach())
                            mlc_labels.extend(labs)
                        if self._oracle_enabled:
                            logits = self.scaler(sem, query_embed)   # (M, Q)
                            k = min(5, query_embed.shape[0])
                            topk = logits.topk(k, dim=-1).indices     # (M, k)
                            gt = qidx.unsqueeze(-1)
                            oracle_top1 += int((topk[:, :1] == gt).any(dim=-1).sum().item())
                            oracle_top5 += int((topk == gt).any(dim=-1).sum().item())
                            oracle_n += int(qidx.numel())
                b = pixel_values.shape[0]
                for i in range(b):
                    gb = batch["gt_boxes"][i].to(device)
                    if gb.shape[0] == 0:
                        continue
                    qi = batch["gt_query_idx"][i].to(device)
                    cand_boxes, cand_logits, cand_obj = self._eval_candidates(
                        i, pred_boxes, objectness, token_embed, tokens, query_embed
                    )
                    meter.update(
                        cand_boxes=cand_boxes,
                        cand_class_logits=cand_logits,
                        cand_objectness=cand_obj,
                        gt_boxes=gb,
                        gt_query_idx=qi,
                        query_strings=query_strings,
                    )
        metrics = {f"val/{k}": float(v) for k, v in meter.compute().items()}
        if self._oracle_enabled and oracle_n > 0:
            metrics["val/oracle_region_top1"] = oracle_top1 / oracle_n
            metrics["val/oracle_region_top5"] = oracle_top5 / oracle_n
            metrics["val/oracle_region_n"] = float(oracle_n)
        metrics.update(self._multilabel_scalars(mlc_feats, mlc_labels))
        return metrics

    @torch.no_grad()
    def _grounding_evaluate(self, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
        """Given-boxes region classification: top-1/top-5 over the query bank.

        Grounding does not train the box head, so detection metrics are
        meaningless. Instead, pool each GT box's region feature and check whether
        its true label outranks the batch's other labels (the in-batch
        negatives) — the natural metric for "boxes given, learn the semantics".
        """
        device = self._device()
        n = top1 = top5 = 0
        mlc_feats: list[torch.Tensor] = []
        mlc_labels: list[str] = []
        with accelerator.autocast():
            for batch in loader:
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                query_strings = batch["query_strings"]
                query_embed = self._encode_queries(query_strings)
                if query_embed is None:
                    continue
                q = query_embed.shape[0]
                tokens = self.adapter.patch_tokens(pixel_values)
                token_embed = (
                    self.head(tokens)["token_embed"]
                    if self.semantic_variant == "per_token" else None
                )
                boxes, slots, qidx, labels = [], [], [], []
                for i, gb in enumerate(batch["gt_boxes"]):
                    if gb.shape[0] == 0:
                        continue
                    boxes.append(gb.to(device))
                    slots.append(torch.full((gb.shape[0],), i, dtype=torch.long))
                    qidx.append(batch["gt_query_idx"][i].to(device))
                    labels.extend(batch["gt_labels"][i])
                if not boxes:
                    continue
                boxes_all = torch.cat(boxes, dim=0)
                slots_all = torch.cat(slots, dim=0)
                qidx_all = torch.cat(qidx, dim=0)
                pad, mask, img_idx = self._boxes_to_patch_bags(boxes_all, slots_all)
                if self.semantic_variant == "per_token":
                    sem = self._masked_mean_tokens(token_embed, pad, mask, img_idx)
                else:
                    sem = self.adapter.pool_regions_from_tokens(tokens, pad, mask, img_idx)
                if self._mlc_enabled:
                    mlc_feats.append(sem.detach())
                    mlc_labels.extend(labels)
                logits = self.scaler(sem, query_embed)         # (M, Q)
                k = min(5, q)
                topk = logits.topk(k, dim=-1).indices          # (M, k)
                gt = qidx_all.unsqueeze(-1)
                top1 += int((topk[:, :1] == gt).any(dim=-1).sum().item())
                top5 += int((topk == gt).any(dim=-1).sum().item())
                n += int(qidx_all.numel())
        denom = max(1, n)
        metrics = {
            "val/region_top1": top1 / denom,
            "val/region_top5": top5 / denom,
            "val/n": float(n),
        }
        metrics.update(self._multilabel_scalars(mlc_feats, mlc_labels))
        return metrics

    def _eval_candidates(self, i, pred_boxes, objectness, token_embed, tokens, query_embed):
        """Per-image candidate (boxes, class logits vs query bank, objectness).

        per_token: every token is a candidate (cheap matmul). region_pool: the
        top-``eval_top_k`` tokens by objectness, whose PREDICTED boxes are pooled
        for the semantic feature (inference has no GT boxes)."""
        if self.semantic_variant == "per_token":
            cand_boxes = pred_boxes[i]                          # (P, 4)
            cand_logits = self.scaler(token_embed[i], query_embed)  # (P, Q)
            cand_obj = objectness[i]
            return cand_boxes, cand_logits, cand_obj
        # region_pool: pool predicted boxes of the top-K objectness tokens.
        p = objectness.shape[1]
        k = min(self._eval_top_k, p)
        top = objectness[i].topk(k).indices                    # (K,)
        cand_boxes = pred_boxes[i][top]                        # (K, 4)
        slots = torch.full((k,), i, dtype=torch.long)
        pad, mask, img_idx = self._boxes_to_patch_bags(cand_boxes, slots)
        sem = self.adapter.pool_regions_from_tokens(tokens, pad, mask, img_idx)
        cand_logits = self.scaler(sem, query_embed)            # (K, Q)
        return cand_boxes, cand_logits, objectness[i][top]

    def _pool_gt_regions(self, batch, tokens, token_embed):
        """Pool every GT box's semantic region feature from precomputed tokens.

        Reuses the per-variant semantic path the task is trained on — the
        masked mean of the class-projected per-token embeddings (``per_token``)
        or the attention-pooled box region (``region_pool``) — so the multilabel
        and oracle metrics score the same region representation the loss
        optimises. Returns ``(feats (M, D), labels list[str], query_idx (M,))``
        over all GT boxes in the batch (``query_idx`` indexes the batch query
        bank, aligned row-for-row with ``feats``), or ``(None, [], None)`` when
        the batch has no GT box.
        """
        device = self._device()
        boxes, slots, labels, qidx = [], [], [], []
        for i, gb in enumerate(batch["gt_boxes"]):
            if gb.shape[0] == 0:
                continue
            boxes.append(gb.to(device))
            slots.append(torch.full((gb.shape[0],), i, dtype=torch.long))
            labels.extend(batch["gt_labels"][i])
            qidx.append(batch["gt_query_idx"][i].to(device))
        if not boxes:
            return None, [], None
        boxes_all = torch.cat(boxes, dim=0)
        slots_all = torch.cat(slots, dim=0)
        qidx_all = torch.cat(qidx, dim=0)
        pad, mask, img_idx = self._boxes_to_patch_bags(boxes_all, slots_all)
        if self.semantic_variant == "per_token":
            sem = self._masked_mean_tokens(token_embed, pad, mask, img_idx)
        else:
            sem = self.adapter.pool_regions_from_tokens(tokens, pad, mask, img_idx)
        return sem, labels, qidx_all

    def _multilabel_scalars(self, feats_chunks, labels) -> dict[str, float]:
        """Sigmoid-threshold multilabel classification over the pooled GT regions.

        ``feats_chunks`` is the per-batch list of pooled region features and
        ``labels`` the matching per-region label strings, accumulated across the
        val pass. Text is encoded through the task's own query path so it honours
        a frozen vs. text-LoRA tower. No-op (``{}``) when disabled or empty.
        """
        if not self._mlc_enabled or not feats_chunks:
            return {}
        from finetune.val_metrics import multilabel_classification

        feats = torch.cat(feats_chunks, dim=0)
        return multilabel_classification(
            feats,
            labels,
            self.scaler,
            lambda texts: self._encode_queries(list(texts)),
            thresholds=self._mlc_thresholds,
        )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    @classmethod
    def build_dataloaders(
        cls,
        cfg: DictConfig,
        adapter: "FinetuneAdapter",
        *,
        worker_init_fn=None,
        generator=None,
    ) -> tuple[DataLoader, DataLoader]:
        """Train + val detection loaders over the refined VG + DataComp union.

        One base dataset per ``cfg.train_datasets`` node (refinement + API
        annotations attached by the factory), concatenated for training; the
        val set is a seeded image-level carve from ``cfg.data.val.source`` (held
        out of training). The OWL detection collator turns each image's
        annotation + refinement into a GT box set + a per-batch query bank. The
        transform is a deterministic square resize (no crop), so normalised GT
        boxes map straight into the model frame.
        """
        from omegaconf import OmegaConf

        from datasets.collate_owl_detection import OwlDetectionCollator
        from datasets.crop_aug import CropAugment
        from datasets.factory import get_dataset
        from datasets.transforms import build_region_transform
        from datasets.utils import make_dataloader
        from finetune.tasks.crop_contrastive import _SkipBadImages

        # Aspect-preserving (letterbox) resize + the (possibly overridden) input
        # resolution flow into the transform so train/val match the backbone.
        letterbox = bool(cfg.owl.get("letterbox", False))
        tf = build_region_transform(
            adapter.vlm.processor, image_size=adapter.image_size, letterbox=letterbox,
        )

        def dataset_of(node):
            sub = OmegaConf.create({"data": node, "path": cfg.path})
            return _SkipBadImages(
                get_dataset(sub, split=node.get("split"), transform=tf)
            )

        train_set, val_set = build_train_val_sets(cfg, dataset_of)

        owl = cfg.owl
        collator_kwargs = dict(
            box_source=str(owl.get("box_source", "refined")),
            label_source=str(owl.get("label_source", "basic_label")),
            min_salience=float(owl.get("min_salience", 0.0)),
            min_bbox_norm_area=float(owl.get("min_bbox_norm_area", 0.005)),
            drop_fully_occluded=bool(owl.get("drop_fully_occluded", True)),
            include_parts=bool(owl.get("include_parts", True)),
            max_boxes_per_image=int(owl.get("max_boxes_per_image", 50)),
            letterbox=letterbox,
        )
        # Augmentation applies to TRAINING only; validation always sees the
        # deterministic whole-image resize so val/* metrics stay comparable.
        crop_aug = CropAugment.from_config(owl.get("crop_aug"))
        mos = owl.get("mosaic") or {}
        cp = owl.get("copy_paste") or {}
        mosaic_prob = float(mos.get("prob", 0.0)) if bool(mos.get("enabled", False)) else 0.0
        copy_paste_prob = float(cp.get("prob", 0.0)) if bool(cp.get("enabled", False)) else 0.0
        # Global-caption term is train-only (it is a training loss; eval computes
        # detection/grounding metrics, not the loss), so only the train collator
        # emits the whole-image↔caption pairs.
        include_global = bool((cfg.get("data", {}) or {}).get("include_global", False))
        train_collator = OwlDetectionCollator(
            crop_aug=crop_aug,
            mosaic_prob=mosaic_prob,
            mosaic_center_jitter=float(mos.get("center_jitter", 0.0)),
            copy_paste_prob=copy_paste_prob,
            copy_paste_max=int(cp.get("max_paste", 3)),
            include_global=include_global,
            **collator_kwargs,
        )
        eval_collator = OwlDetectionCollator(crop_aug=None, **collator_kwargs)
        train_loader = make_dataloader(
            train_set,
            batch_size=int(cfg.data.batch_size),
            shuffle=True,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=True,
            collate_fn=train_collator,
            worker_init_fn=worker_init_fn,
            generator=generator,
        )
        val_loader = make_dataloader(
            val_set,
            batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
            shuffle=False,
            num_workers=int(cfg.data.get("num_workers", 4)),
            drop_last=True,
            collate_fn=eval_collator,
            worker_init_fn=worker_init_fn,
        )
        return train_loader, val_loader
