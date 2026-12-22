"""Region-aware in-batch contrastive task.

For every annotated object in a DataComp image, the model produces a
**region embedding** by pooling the ViT patch tokens whose area is at
least ``region.min_overlap`` inside the object's bbox, through SigLIP2's
attention-pooling head. Region embeddings are aligned against the
rendered object descriptions with an in-batch SigLIP sigmoid BCE loss.

DDP correctness:
  ``adapter.region_features(...)`` used to be called directly from the
  training-loop body, bypassing DDP's ``forward`` hook so gradient sync
  silently didn't fire. Here, ``region_features`` is called inside
  ``TrainingTask.forward`` — the DDP entry point — so calling
  ``task(batch)`` from the trainer routes through DDP correctly.

Empty-batch handling (avoids a collective desync from an empty-batch
``continue``):
  If the region collator filters every region out of a batch (rare but
  possible on noisy data), the training step returns a synthetic
  ``0 * sum(trainable_params)`` loss so DDP's all-reduce still fires
  on every rank. Eval requires that no batch be all-empty (assert).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset

from finetune.adapters import apply_strategy
from finetune.evaluator import inbatch_retrieval
from finetune.heads.contrastive_scaler import ContrastiveScaler
from finetune.losses import build_loss
from finetune.losses.tips_local_global import (
    TipsLocalGlobalLoss,
    parse_tips_config,
    tips_loss_for_batch,
)
from finetune.tasks.base import TrainingTask
from finetune.tasks.common import (
    SkipBadSamples,
    apply_monitor_override,
    holdout_indices,
    resolve_global_loss_weight,
    resolve_split_seed,
)

if TYPE_CHECKING:
    from models.finetune_adapter import FinetuneAdapter

logger = logging.getLogger(__name__)


class RegionContrastiveTask(TrainingTask):
    """Region-level image-region ↔ text contrastive training.

    Submodules registered as children: ``adapter`` (frozen backbone with
    trainable pool head) and ``scaler`` (learnable logit_scale/bias). The
    loss is also registered.
    """

    # Class-level fallback only. ``from_config`` overrides both from ``cfg.monitor``
    # / ``cfg.monitor_mode`` — they used to be hardcoded here and the config keys
    # were silently ignored, so a run that *said* it selected on region retrieval
    # actually selected on val/loss.
    #
    # val/loss is a poor default and is kept only for back-compat with configs that
    # set no monitor: it is in-batch contrastive with diagonal-only positives over a
    # label distribution full of duplicates ("a photo of person" many times per
    # batch), so correct predictions count as errors; it is batch-size dependent, so
    # it is not comparable across configs; and it tracks fit to the annotation store,
    # which *inverts* against downstream performance past the peak. Point ``monitor``
    # at a ``val/dev/*`` key (see finetune/dense_val.py) instead.
    monitor = "val/loss"
    monitor_mode = "min"
    # Forward has branches that legitimately leave trainable params without
    # gradients on some steps (global-only mode skips the region path; the
    # global term skips on <2 captioned images; empty region batches), so DDP
    # needs find_unused_parameters — the other tasks keep it off.
    needs_find_unused_parameters = True
    # Region retrieval validation gathers variable-shape (regions-per-batch)
    # feature tensors, so under DDP it must run *replicated*: every rank iterates
    # the full, unsharded val set and skips all cross-rank collectives (see
    # ``evaluate``). This flag tells the trainer to keep the val loader out of
    # ``accelerator.prepare`` (device-placement only) so multi-GPU works.
    replicated_val_loader_under_ddp = True

    def __init__(
        self,
        adapter: "FinetuneAdapter",
        scaler: ContrastiveScaler,
        loss_fn: nn.Module,
    ):
        super().__init__()
        self.adapter = adapter
        self.scaler = scaler
        self.loss_fn = loss_fn
        # Optional global-caption auxiliary term (whole image ↔ its caption),
        # blended as ``w*global + (1-w)*region``. Configured in from_config.
        self._include_global = False
        self._global_weight = 0.0
        # Optional TIPS local→global term (each patch ↔ its image's global
        # embedding), added as ``loss + w_tips*tips``. Configured in from_config.
        self._include_tips = False
        self._tips_weight = 0.0
        self._tips_loss_fn: TipsLocalGlobalLoss | None = None
        self._tips_chunk = 8192   # per-patch bags pooled per checkpointed chunk
        # Optional ImageNet-train zero-shot backbone health check (val/in1k_*) over
        # the GLOBAL head, carried over from the OWL recipe (configured in
        # from_config; default off so the single-head region recipes are
        # unaffected). Region quality itself is covered by the in-batch retrieval
        # metrics (val/loss, val/i2t_top1, val/t2i_top1) over the region head.
        self._cfg: DictConfig | None = None
        self._in1k_cache: dict = {}
        # When True, detach the encoder in the region path so the region loss
        # updates only the region pool head; the encoder is then shaped solely by
        # the global-caption term (see ``region.detach_encoder_grad``).
        self._detach_region_encoder = False
        # When True, train/validate ONLY the global image↔caption term (the region
        # path is skipped entirely). Configured in from_config.
        self._global_only = False

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    def _check_hard_neg_soft_match(cfg: DictConfig) -> None:
        """Fail-fast on the one text-negatives combination this task cannot serve.

        Region hard negatives make the region contrastive matrix rectangular
        ``(R, R+H)``, but ``soft_match`` builds a square ``keys⊗keys`` target and
        ``forward`` threads ``region_text_keys`` into the loss unconditionally — so
        the two collide at the first step. They are mutually exclusive in this
        implementation; reject the combination at config time (before the adapter is
        even built) rather than crashing mid-run. The global hard-negative term is
        unaffected: its loss is called without ``text_keys``, so ``soft_match`` there
        just falls back to the diagonal target.
        """
        region_cfg = cfg.get("region", {}) or {}
        loss_kwargs = (cfg.get("loss", {}) or {}).get("kwargs", {}) or {}
        if bool(region_cfg.get("hard_negatives", False)) and bool(
            loss_kwargs.get("soft_match", False)
        ):
            raise ValueError(
                "region.hard_negatives=true is incompatible with "
                "loss.kwargs.soft_match=true: hard negatives make the region logits "
                "rectangular (R, R+H) while soft_match requires a square keys⊗keys "
                "target. Disable one of them."
            )

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter: "FinetuneAdapter") -> "RegionContrastiveTask":
        cls._check_hard_neg_soft_match(cfg)
        init_scale, init_bias = adapter.vlm.logit_calibration()
        if cfg.loss.name.lower() in ("in_batch_siglip", "in_batch_sigmoid") and init_bias is None:
            raise ValueError(
                f"loss.name={cfg.loss.name!r} requires a backbone with a learned "
                f"logit_bias (SigLIP/SigLIP2); {type(adapter.vlm).__name__}."
                "logit_calibration() returned bias=None. Use loss.name=in_batch_infonce "
                "for backbones with no bias (CLIP, DINOv3.txt)."
            )
        scaler = ContrastiveScaler(init_scale, init_bias)
        # ``cfg.loss.kwargs`` is the single source of truth for loss
        # configuration (including ``soft_match``). ``forward`` always
        # threads ``text_keys`` into the loss; the loss itself decides
        # whether to use them based on its own ``soft_match`` flag.
        loss_fn = build_loss(cfg.loss.name, **cfg.loss.get("kwargs", {}))
        apply_strategy(adapter, cfg.adapter.name, **cfg.adapter.get("kwargs", {}))
        task = cls(adapter=adapter, scaler=scaler, loss_fn=loss_fn)
        # Optional global-caption term. Fail-fast weight parsing shared with
        # the other tasks (it materially changes the objective).
        data = cfg.get("data", {}) or {}
        task._include_global = bool(data.get("include_global", False))
        if task._include_global:
            task._global_weight = resolve_global_loss_weight(cfg)
        # Optional TIPS local→global term — shared fail-fast parsing.
        (task._include_tips, task._tips_weight,
         task._tips_loss_fn, tips_chunk) = parse_tips_config(cfg)
        if task._include_tips:
            task._tips_chunk = tips_chunk
        # Optional ImageNet-train zero-shot backbone health check (default off).
        # Stored cfg lets ``evaluate`` lazily build the in1k loader/classifier
        # (it reads cfg.eval.in1k, cfg.path).
        task._cfg = cfg
        # Optional encoder stop-gradient on the region path (region loss tunes
        # only the region head; encoder is shaped solely by the global term).
        region_cfg = cfg.get("region", {}) or {}
        task._detach_region_encoder = bool(region_cfg.get("detach_encoder_grad", False))
        # Global-only mode: train (and validate) ONLY the whole-image↔caption term;
        # the region path (region_features ViT pooling) is skipped entirely. Pairs
        # with data.global_caption_source=dominant_object + global hard negatives.
        task._global_only = bool(data.get("global_only", False))
        if task._global_only and not task._include_global:
            raise ValueError(
                "data.global_only=true requires data.include_global=true (the global "
                "term is the only objective)."
            )
        # Honour cfg.monitor / cfg.monitor_mode. This task used to ignore them, so
        # every region run silently selected on val/loss no matter what its config
        # said — point the monitor at a val/dev/* key to select on downstream.
        apply_monitor_override(task, cfg)
        return task

    # ------------------------------------------------------------------
    # Train / eval entry points
    # ------------------------------------------------------------------

    def forward(self, batch: dict) -> torch.Tensor:
        # Empty-batch guard: when the region collator filters everything
        # out, return a synthetic loss connected to every trainable
        # parameter so DDP's backward all-reduce still fires on this rank
        # (otherwise the run hangs at the next collective).
        if self._is_empty(batch):
            return self.connect_all_trainable()

        if self._global_only:
            # Skip the region path entirely — only the whole-image↔caption term.
            # No shared tokens here: with no region pooling to feed, encoding
            # just the captioned subset (``_global_loss``'s tokens=None path) is
            # at most the one ViT forward this mode always ran.
            global_loss = self._global_loss(batch)
            if global_loss is None:
                return self.connect_all_trainable()
            return global_loss

        # ONE ViT forward feeds all three terms — the collator guarantees the
        # global rows are a subset of ``pixel_values`` (``global_image_idx``),
        # so re-encoding them (and a third TIPS forward) would only recompute
        # identical tokens. Computed WITH grad even in detach mode: only the
        # region branch detaches (see ``_encode_image_regions``); the global and
        # TIPS terms keep shaping the encoder, exactly as when each ran its own
        # grad-carrying forward.
        pixel_values = batch["pixel_values"].to(self._device(), non_blocking=True)
        tokens = self.adapter.patch_tokens(pixel_values)
        img_features = self._encode_image_regions(batch, tokens=tokens)
        txt_features = self._encode_text(batch)
        logits = self.scaler(img_features, txt_features)
        # ``InBatchSigLIPLoss`` ignores ``text_keys`` when ``soft_match=False``,
        # so passing them unconditionally is safe and removes the need for the
        # task to track a separate soft_match flag (single source of truth).
        region_loss = self.loss_fn(logits, text_keys=batch.get("region_text_keys"))
        if self._include_global:
            global_loss = self._global_loss(batch, tokens=tokens)
            if global_loss is not None:
                # w*global + (1-w)*region (mirrors crop_contrastive.combine_losses).
                region_loss = (
                    self._global_weight * global_loss
                    + (1.0 - self._global_weight) * region_loss
                )
        if self._include_tips:
            tips_loss = self._tips_loss(batch, tokens=tokens)
            if tips_loss is not None:
                region_loss = region_loss + self._tips_weight * tips_loss
        return region_loss

    def _tips_loss(
        self, batch: dict, tokens: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """TIPS local→global alignment over the batch images.

        Pools every patch through the MAP head (per-patch dense readout) and the
        whole grid through the same head (global embedding), then pulls each patch
        toward its own image's global and away from the others' (in-batch). Uses
        only params the region path already trains (the pool head + scaler), so it
        is DDP-safe. Returns ``None`` for a single-image batch (no negatives).

        ``tokens`` is the region path's grad-carrying ViT output for
        ``batch["pixel_values"]`` — TIPS is a loss that trains the encoder, so it
        must NOT receive the detached tokens of the detach-mode region branch
        (``forward`` passes the pre-detach tensor).

        Shared chunked + gradient-checkpointed implementation
        (:func:`finetune.losses.tips_local_global.tips_loss_for_batch`) — peak
        activation is bounded by ``tips_chunk_size``, not ``B*P``, so TIPS runs
        at the full batch.
        """
        # Reuse path: with grad-carrying tokens from the region forward, TIPS
        # never touches pixels — don't move the batch to device just to pass it.
        pixel_values = (
            None if tokens is not None
            else batch["pixel_values"].to(self._device(), non_blocking=True)
        )
        return tips_loss_for_batch(
            self.adapter, self.scaler, self._tips_loss_fn, pixel_values,
            chunk_size=self._tips_chunk, tokens=tokens,
        )

    def _global_loss(
        self, batch: dict, tokens: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Whole-image ↔ caption in-batch SigLIP loss for the global term.

        The collator emits ``global_image_idx`` — the ``pixel_values`` rows that
        carry a caption — instead of duplicated pixels. With ``tokens`` (the
        region path's ViT output, grad-carrying even in detach mode: the global
        term is precisely what shapes the encoder there), the global embedding is
        pooled from them via ``global_features_from_tokens``, which matches
        ``image_features`` — so the step needs no second vision forward. Without
        ``tokens`` (global-only mode), only the captioned subset is encoded.

        Returns ``None`` when the batch carries fewer than two captioned images
        (in-batch contrastive needs ≥2 for negatives); the step then uses the
        region loss alone. DDP-correct because it runs inside ``forward``.
        """
        idx = batch.get("global_image_idx")
        texts = batch.get("global_texts") or []
        if idx is None or idx.numel() < 2 or len(texts) < 2:
            return None
        if tokens is not None:
            gimg = self.adapter.global_features_from_tokens(
                tokens[idx.to(tokens.device)]
            )
        else:
            pv = batch["pixel_values"]
            gpv = pv[idx.to(pv.device)]
            gimg = self.adapter.image_features(
                gpv.to(self._device(), non_blocking=True)
            )
        # Append global hard negatives (dominant-object brief swapped to each
        # confusable class) as extra negative-only columns: (B, B+H).
        hard = batch.get("global_hard_negative_texts") or []
        gtxt = self._text_features(list(texts) + list(hard))
        return self.loss_fn(self.scaler(gimg, gtxt))

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        if self._global_only:
            return self._evaluate_global(loader, accelerator)
        # Eval relies on every batch having at least one region. Empty
        # batches at eval would force per-rank padding; we side-step that
        # by asserting and pointing the user at the collator's filter
        # knobs. Training-side empty batches are tolerated (synthetic
        # loss; see ``forward``).
        # Region retrieval gathers per-batch feature tensors whose first dim
        # (regions per batch) varies across ranks, so cross-rank NCCL all-gathers
        # would hang/corrupt. Under DDP we run in *replicated* mode instead: every
        # rank iterates the FULL (unsharded) val set — the trainer keeps the loader
        # out of prepare() via ``replicated_val_loader_under_ddp`` — and
        # ``inbatch_retrieval(replicated=True)`` skips every collective, so each
        # rank computes the identical metric set. ImageNet zero-shot (below) keeps
        # its own sharded loader + gather, which is DDP-correct independently.
        replicated = accelerator.num_processes > 1

        def encode_image(batch):
            self._assert_non_empty_for_eval(batch)
            return self._encode_image_regions(batch)

        def encode_text(batch):
            return self._encode_text(batch)

        with accelerator.autocast():
            metrics = inbatch_retrieval(
                encode_image=encode_image,
                encode_text=encode_text,
                scaler=self.scaler,
                loss_fn=self.loss_fn,
                dataloader=loader,
                accelerator=accelerator,
                replicated=replicated,
            )

        # Backbone health: ImageNet-train zero-shot top-1/5 via the GLOBAL head
        # (region head untouched). Manages its own autocast; built once and cached
        # across epochs via ``self._in1k_cache``.
        metrics.update(self.in1k_metrics(accelerator))
        # Dev validation on the DOWNSTREAM benchmark (val/dev/*). The in-batch
        # retrieval above is fit-to-the-annotator and inverts against downstream
        # past the peak (see finetune/dense_val.py) — these are the keys a run
        # should actually select on.
        metrics.update(self.dense_val_metrics(accelerator))
        return metrics

    @torch.no_grad()
    def _evaluate_global(self, loader: DataLoader, accelerator: Accelerator) -> dict[str, float]:
        """Global-only validation: whole-image↔caption retrieval (no hard negs in
        val) + the ImageNet zero-shot health check. Mirrors the region eval's
        replicated-DDP handling."""
        replicated = accelerator.num_processes > 1
        device = self._device()

        def encode_image(batch):
            pv = batch.get("pixel_values")
            idx = batch.get("global_image_idx")
            if pv is None or idx is None or idx.numel() == 0:
                raise RuntimeError(
                    "global_only eval received a batch with no global pairs; "
                    "ensure data.include_global=true and the val collator emits globals."
                )
            gpv = pv[idx.to(pv.device)]
            return self.adapter.image_features(gpv.to(device, non_blocking=True))

        def encode_text(batch):
            return self._text_features(list(batch.get("global_texts") or []))

        with accelerator.autocast():
            metrics = inbatch_retrieval(
                encode_image=encode_image,
                encode_text=encode_text,
                scaler=self.scaler,
                loss_fn=self.loss_fn,
                dataloader=loader,
                accelerator=accelerator,
                replicated=replicated,
            )
        metrics.update(self.in1k_metrics(accelerator))
        return metrics

    def step_logs(self) -> dict[str, float]:
        """Emit the last region-batch diagnostics if the trainer cached them."""
        diag = getattr(self, "_last_diag", None)
        if not diag:
            return {}
        return {
            "data/regions_per_batch": float(diag.get("regions_per_batch", 0)),
            "data/regions_dropped_no_patches": float(diag.get("regions_dropped_no_patches", 0)),
            "data/regions_dropped_filter": float(diag.get("regions_dropped_filter", 0)),
            "data/avg_patches_per_region": float(diag.get("avg_patches_per_region", 0)),
        }

    def on_save(self, ckpt_subdir, accelerator) -> None:
        """Write the global ``pool_head.pt`` plus a ``region_pool_head.pt`` sidecar.

        ``super().on_save`` persists the backbone's own pooling head (the global
        image-embedding head) to ``pool_head.pt``. The dual-pool-head recipe also
        carries a separate region head on the adapter; dump it alongside so the
        two specialised heads are both recoverable for downstream tools. (The full
        task — both heads — already round-trips through ``model.safetensors``; this
        sidecar is the convenience path consumers of ``pool_head.pt`` expect.)
        Single-head region runs (``adapter.region_head is None``) skip it.
        """
        super().on_save(ckpt_subdir, accelerator)
        adapter = accelerator.unwrap_model(self.adapter)
        region_head = getattr(adapter, "region_head", None)
        if region_head is None:
            return None
        from finetune.adapters import merged_plain_state_dict

        torch.save(
            merged_plain_state_dict(region_head), str(ckpt_subdir / "region_pool_head.pt")
        )
        return None

    # ------------------------------------------------------------------
    # Forward subroutines
    # ------------------------------------------------------------------

    def _encode_image_regions(
        self, batch: dict, tokens: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Region-pool path — DDP-correct because it's called inside ``forward``.

        ``tokens`` is the precomputed ``patch_tokens(batch["pixel_values"])``
        when the caller (``forward``) shares one ViT pass across the
        region/global/TIPS terms; ``None`` (the eval path, which has no other
        terms) runs the vision forward here.
        """
        device = self._device()
        region_indices_pad = batch["region_indices_pad"].to(device, non_blocking=True)
        region_mask = batch["region_mask"].to(device, non_blocking=True)
        region_image_idx = batch["region_image_idx"].to(device, non_blocking=True)
        # Cache diagnostics for step_logs.
        diag = batch.get("diag", {}) or {}
        self._last_diag = {
            "regions_per_batch": float(region_indices_pad.shape[0]),
            "regions_dropped_no_patches": float(diag.get("regions_dropped_no_patches", 0)),
            "regions_dropped_filter": float(diag.get("regions_dropped_filter", 0)),
            "avg_patches_per_region": float(diag.get("avg_patches_per_region", 0)),
        }
        if tokens is None:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            tokens = self.adapter.patch_tokens(pixel_values)
        if self._detach_region_encoder:
            # Stop-gradient on the encoder for the region path: the region loss
            # then updates only the region pool head (its input is detached), so
            # the encoder (LoRA) is shaped *solely* by the global-caption term.
            # The encoder forward still runs (we need the features) but no grad
            # flows back into it from the region loss. Detaching HERE (not in
            # ``forward``) keeps the shared tokens grad-carrying for the global
            # and TIPS terms.
            tokens = tokens.detach()
        return self.adapter.pool_regions_from_tokens(
            tokens, region_indices_pad, region_mask, region_image_idx,
        )

    def _encode_text(self, batch: dict) -> torch.Tensor:
        # Region positives (R) followed by any hard-negative distractor texts (H),
        # so the contrastive matrix is (R, R+H): the H extra columns are negatives
        # for every region (the loss puts positives only on the R diagonal). Val
        # batches carry no hard negatives, so retrieval there stays (R, R).
        texts = list(batch["region_texts"])
        hard = batch.get("hard_negative_texts") or []
        if hard:
            texts = texts + list(hard)
        return self._text_features(texts)

    def _text_features(self, texts) -> torch.Tensor:
        """Encode caption strings, picking the grad-enabled text path when the
        text tower is trainable (``dual_pool_head_text_lora``) and the frozen
        path otherwise. Mirrors ``InBatchContrastiveTask`` / ``OwlDetectionTask``
        so text-tower LoRA actually receives gradients here."""
        if self.adapter.text_tower_trainable:
            return self.adapter.text_features(list(texts))
        return self.adapter.frozen_text_features(list(texts))

    # ------------------------------------------------------------------
    # Empty-batch helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_empty(batch: dict) -> bool:
        pv = batch.get("pixel_values")
        idx = batch.get("region_indices_pad")
        return pv is None or idx is None or idx.numel() == 0

    def _assert_non_empty_for_eval(self, batch: dict) -> None:
        if self._is_empty(batch):
            raise RuntimeError(
                "RegionContrastiveTask.evaluate received an empty region batch. "
                "Loosen RegionCollator filters (min_overlap, min_salience, ...) "
                "or use a pre-filtered val split so every batch yields ≥1 region. "
                "Empty eval batches under DDP would otherwise require dynamic-shape "
                "gather, which is intentionally out of scope here."
            )

    def _device(self) -> torch.device:
        return next(self.parameters()).device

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
        """Train + val loaders for the region recipe.

        Uses :class:`~datasets.collate_region.RegionCollator` to turn each
        sample's per-object annotations into a region-level batch. Train
        and val may share the index file (deterministic random-permutation
        hold-out) or use separate index files via
        ``cfg.val.index_path``.
        """
        from datasets.collate_region import RegionCollator
        from datasets.factory import get_dataset
        from datasets.transforms import (
            build_region_transform_stats,
            build_transform,
            vlm_norm_stats,
        )
        from datasets.utils import make_dataloader

        # The single source of truth for the input frame: honours
        # ``models.input_resolution``. Both the transforms (below) and the
        # collator's bbox→patch mapping derive from this same value. Leaving the
        # transform at the backbone's native size while the collator mapped boxes
        # onto a different grid would misalign every region (and blow up on shape
        # at the ViT).
        image_size = adapter.image_size
        # Stats, not the processor object: DINOv3.txt has no HF processor.
        mean, std = vlm_norm_stats(adapter.vlm)
        if bool(cfg.get("augment", False)):
            # Train augmentation breaks bbox↔patch alignment unless val
            # uses a separate (deterministic) transform.
            if not cfg.val.get("index_path"):
                raise ValueError(
                    "augment=true requires val.index_path to be set so the val set "
                    "uses a deterministic (non-augmented) transform."
                )
            processor = getattr(adapter.vlm, "processor", None)
            if processor is None:
                raise ValueError(
                    f"augment=true needs an HF image processor, and "
                    f"{type(adapter.vlm).__name__} has none. Use augment=false "
                    "(the region recipes' default)."
                )
            train_tf = build_transform(processor, train=True)
        else:
            train_tf = build_region_transform_stats(image_size, mean, std)
        eval_tf = build_region_transform_stats(image_size, mean, std)

        # Multi-node training (``cfg.train_datasets``): several annotation stores
        # concatenated into one training set — e.g. the qwen CC3M store plus the
        # qwen Visual Genome store. Routed through the SAME
        # ``common.build_train_val_sets`` the OWL task uses, so the parts/val_base/
        # split semantics cannot drift between the two tasks. When
        # ``train_datasets`` is absent the single-node path below is unchanged.
        if cfg.get("train_datasets"):
            from omegaconf import OmegaConf

            from finetune.tasks.common import build_train_val_sets

            def dataset_of(node):
                sub = OmegaConf.create({"data": node, "path": cfg.path})
                return _SkipBadAnnotation(
                    get_dataset(sub, split=node.get("split"), transform=train_tf)
                )

            train_set, val_set = build_train_val_sets(cfg, dataset_of)
            return cls._region_loaders(
                cfg, adapter, train_set, val_set,
                worker_init_fn=worker_init_fn, generator=generator,
            )

        # Build the raw train dataset via the factory. The grounded-stream
        # detection below must run on the RAW object BEFORE wrapping: the
        # _SkipBadAnnotation wrapper is a map-style Dataset, so an isinstance
        # check on the wrapped object is always False and would drop grounded
        # training into the map-style Subset/base[idx] path (which crashes on an
        # IterableDataset that has no __getitem__).
        train_raw = get_dataset(cfg, transform=train_tf)

        # Streaming grounded-caption regions (CC3M caption-grounding store):
        # no random access, so val is the dataset's own tar-level holdout
        # (data.role/val_shards) instead of index files / permutation splits.
        from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset
        if isinstance(train_raw, CC3MGroundedWebDataset):
            from omegaconf import OmegaConf

            from datasets.collate_region import GroundedRegionCollator
            if bool(cfg.get("augment", False)):
                raise ValueError(
                    "augment=true is not supported for streaming grounded regions "
                    "(augmentation breaks bbox<->patch alignment)."
                )
            val_cfg = OmegaConf.merge(cfg, {"data": {"role": "val"}})
            val_stream = get_dataset(val_cfg, transform=eval_tf)
            collator = GroundedRegionCollator(
                image_size=adapter.image_size,
                patch_size=adapter.patch_size,
                min_overlap=float(cfg.region.min_overlap),
                text_max_chars=int(cfg.text.max_chars),
            )
            train_loader = make_dataloader(
                train_raw,
                batch_size=int(cfg.data.batch_size),
                shuffle=False,                    # IterableDataset owns shuffling
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                # persistent workers would never observe set_epoch() bumps
                persistent_workers=False,
                collate_fn=collator,
                worker_init_fn=worker_init_fn,
                generator=generator,
            )
            val_loader = make_dataloader(
                val_stream,
                batch_size=int(cfg.data.get("eval_batch_size", cfg.data.batch_size)),
                shuffle=False,
                num_workers=int(cfg.data.get("num_workers", 4)),
                drop_last=True,
                persistent_workers=False,
                collate_fn=collator,
                worker_init_fn=worker_init_fn,
            )
            return train_loader, val_loader

        # Map-style path: wrap to skip corrupt-annotation samples.
        train_full = _SkipBadAnnotation(train_raw)

        # Val: either separate index_path → separate factory call;
        # otherwise random-permutation hold-out from train_full. The two
        # are mutually exclusive — surface that explicitly so a stale
        # ``val.fraction`` in the config can't silently get ignored.
        val_index_path = cfg.val.get("index_path") if "val" in cfg else None
        val_fraction_set = (
            "val" in cfg
            and cfg.val.get("fraction") is not None
            and float(cfg.val.get("fraction", 0.0)) > 0.0
        )
        if val_index_path:
            if val_fraction_set:
                raise ValueError(
                    "val.index_path and val.fraction are mutually exclusive. "
                    "Set val.fraction=0 (or remove it) when using val.index_path."
                )
            from omegaconf import OmegaConf
            val_cfg = OmegaConf.merge(cfg, {"data": {"index_path": val_index_path}})
            val_set = _SkipBadAnnotation(get_dataset(val_cfg, transform=eval_tf))
            train_set = train_full
        else:
            if not val_fraction_set:
                raise ValueError(
                    "val.fraction must be > 0 for region finetuning. "
                    "Set val.fraction to a positive value or provide val.index_path."
                )
            # Shared holdout split (NumPy RNG, val = permutation head) — this
            # replaced the task's own torch-randperm split on 2026-07-03, so
            # region val carves from runs before that date come from a
            # different permutation and their val/* are not comparable.
            #
            # Seed defaults to the run seed but can be pinned via val.split_seed
            # (resolve_split_seed) so a seed-only sweep holds the train/val
            # partition FIXED while init/shuffle vary — see docs.
            val_idx, train_idx = holdout_indices(
                len(train_full),
                fraction=float(cfg.val.fraction),
                seed=resolve_split_seed(cfg),
            )
            train_set = Subset(train_full, train_idx)
            val_set = Subset(train_full, val_idx)

        return cls._region_loaders(
            cfg, adapter, train_set, val_set,
            worker_init_fn=worker_init_fn, generator=generator,
        )

    @classmethod
    def _region_loaders(
        cls, cfg, adapter, train_set, val_set, *, worker_init_fn=None, generator=None,
    ):
        """Collators + dataloaders for an already-built (train, val) pair.

        Shared by the single-node and the ``train_datasets`` (multi-node) paths, so
        the collator knobs and the val-determinism rule below cannot diverge between
        them.
        """
        # These were local imports in build_dataloaders; both call sites of this
        # method are inside the class, so re-import here (a method does not inherit
        # the caller's local names). Missing them raises NameError.
        from datasets.collate_region import RegionCollator
        from datasets.utils import make_dataloader

        image_size = adapter.image_size
        patch_size = adapter.patch_size
        include_global = bool((cfg.get("data", {}) or {}).get("include_global", False))
        text_source = str(cfg.text.get("source", "template"))
        # Hard negatives (confusable_with distractor columns) are a TRAIN-only
        # augmentation; val keeps the clean (R, R) retrieval matrix.
        hard_negatives = bool(cfg.region.get("hard_negatives", False))
        max_hard = int(cfg.region.get("max_hard_negatives_per_region", 8))
        data_cfg = cfg.get("data", {}) or {}
        global_caption_source = str(data_cfg.get("global_caption_source", "image_summary"))
        global_hard_negatives = bool(data_cfg.get("global_hard_negatives", False))
        # Region selection: "salience" (top-K, deterministic) or "random" (uniform
        # subset — a train augmentation so the low-salience objects contribute too).
        region_selection = str(cfg.region.get("selection", "salience"))

        def _collator(source: str, hard: bool, ghard: bool, selection: str) -> RegionCollator:
            return RegionCollator(
                image_size=image_size,
                patch_size=patch_size,
                min_overlap=float(cfg.region.min_overlap),
                min_salience=float(cfg.region.min_salience),
                min_bbox_norm_area=float(cfg.region.min_bbox_norm_area),
                drop_fully_occluded=bool(cfg.region.drop_fully_occluded),
                max_regions_per_image=int(cfg.region.max_regions_per_image),
                include_parts=bool(cfg.region.include_parts),
                text_template=str(cfg.text.template),
                text_fallback=str(cfg.text.fallback),
                text_max_chars=int(cfg.text.max_chars),
                text_source=source,
                region_selection=selection,
                hard_negatives=hard,
                max_hard_negatives_per_region=max_hard,
                global_caption_source=global_caption_source,
                global_hard_negatives=ghard,
                include_global=include_global,
            )

        train_collator = _collator(
            text_source, hard_negatives, global_hard_negatives, region_selection,
        )
        # Pin DETERMINISTIC augmentation for val so the in-store monitor metric is
        # stable. Every stochastic caption source falls back to its fixed form
        # (this map), and the region selection falls back too ("random" ->
        # "salience", below). "template"/"finest"/"brief"/"basic_bounding"/
        # "brief_bounding"/"brief_finest" and "salience" are already
        # deterministic. Val never adds hard negatives, so it can reuse the
        # train collator only when NO augmentation knob diverges.
        #   "sample_levels" -> "template": drop the granularity draw, keep the
        #     basic-label register.
        #   "mix"           -> "template": drop the register draw itself.
        #   "random_form"   -> "brief": drop the per-pipeline register draw;
        #     "brief" (unlike "template") needs no obj.noun_phrase is None
        #     branching to pick a val-stable form.
        _VAL_SOURCE_DOWNGRADE = {
            "sample_levels": "template",
            "mix": "template",
            "random_form": "brief",
        }
        val_source = _VAL_SOURCE_DOWNGRADE.get(text_source, text_source)
        val_selection = "salience"    # never random at val
        reuse_train = (
            val_source == text_source
            and val_selection == region_selection
            and not hard_negatives
            and not global_hard_negatives
        )
        val_collator = (
            train_collator if reuse_train
            else _collator(val_source, False, False, val_selection)
        )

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
            collate_fn=val_collator,
            worker_init_fn=worker_init_fn,
        )
        return train_loader, val_loader


def _SkipBadAnnotation(base) -> SkipBadSamples:  # noqa: N802 — historic name
    """Wrap a region dataset so a corrupt/missing API annotation skips the sample
    instead of crashing a DataLoader worker.

    Some DataComp annotation JSONs are malformed (e.g. a bare string instead of a
    dict), which makes ``_attach_api_annotation`` raise. A skipped sample returns
    empty meta, and the :class:`~datasets.collate_region.RegionCollator` drops any
    sample whose meta has no ``ImageAnnotation``.
    """
    return SkipBadSamples(
        base, exceptions=(ValueError, KeyError, FileNotFoundError, OSError),
        sentinel=lambda: (None, 0, {}), log_label="region dataset",
    )
