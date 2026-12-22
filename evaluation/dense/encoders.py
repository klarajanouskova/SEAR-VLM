"""Model backends for the dense benchmark: base SigLIP2 vs a finetuned task.

Both are wrapped in a uniform :class:`Encoder` so the per-task eval loops never
branch on which model they hold. The two differ only in how they are built:

- ``base``      — vanilla SigLIP2 backbone + its native attention-pool head; no
  checkpoint, no LoRA. The scaler is seeded from the backbone's own
  ``logit_scale`` / ``logit_bias`` so similarity scores stay calibrated.
- ``finetuned`` — the SAME backbone with the trained LoRA deltas, the trained
  pool head, and the OWL detection heads loaded from a checkpoint. Rebuilt with
  the exact training config (via Hydra ``compose``) so the on-disk state-dict
  maps cleanly, then restored with ``accelerator.load_state``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from finetune.build import (
    build_task_from_recipe,
    compose_recipe,
    load_checkpoint_weights,
    require_full_checkpoint,
)
from finetune.heads.contrastive_scaler import ContrastiveScaler
from models import load_model
from models.finetune_adapter import build_finetune_adapter

logger = logging.getLogger(__name__)


@runtime_checkable
class DenseEncoder(Protocol):
    """The inference surface the dense-benchmark tasks consume — the canonical
    contract an eval encoder must provide.

    :class:`Encoder` (below) implements all of it; a NEW backbone joins the
    benchmark by exposing this surface. The per-task capability predicates in
    :mod:`evaluation.dense.config` probe *individual* members, so a partial
    encoder (e.g. the duck-typed OWLv2 seg column) may implement only the subset
    its task needs and still run — it simply won't be a full ``DenseEncoder``
    instance. Which member backs which task:

    - ``region_pool``               → ``region_recognition``, ``region_multilabel``
      (the readout-axis tasks — refexp / LVIS / FG-OVD — gate on
      :func:`evaluation.dense.region_embedders.serves_any_region_readout`
      instead, which also admits a column whose region path is model-native
      rather than patch-bag: Alpha-CLIP's alpha channel)
    - ``dense_patch_features``      → ``zeroshot_segmentation``
    - ``global_image_features``     → ``multilabel`` (image-level; the task
      runner pools cached tokens via ``global_from_tokens``, its pooling half)
    - ``has_detection`` + ``detect`` → ``detection``

    ``score`` / ``text_features`` / the geometry properties are the common core
    every task uses. This is a structural (``runtime_checkable``) Protocol:
    ``isinstance(enc, DenseEncoder)`` checks member presence, not signatures.
    """

    name: str
    device: torch.device
    has_detection: bool

    #: Identity of the frozen trunk that produced ``patch_tokens`` — the key
    #: ``FeatureCache`` memoizes tokens/pixels under. Defaults to ``name``; only
    #: :func:`evaluation.dense.trunk_sharing.assign_trunk_keys` ever changes it.
    #: Optional in practice: the duck-typed columns omit it and
    #: :func:`evaluation.dense.trunk_sharing.trunk_key` falls back to ``name``.
    trunk_key: str

    @property
    def image_size(self) -> int: ...
    @property
    def patch_size(self) -> int: ...
    @property
    def grid_size(self) -> int: ...

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor: ...
    def region_pool(self, patch_tokens, pad, mask, image_idx) -> torch.Tensor: ...
    def dense_patch_features(self, patch_tokens: torch.Tensor) -> torch.Tensor: ...
    def windowed_dense_features(self, patch_tokens: torch.Tensor, window_size: int) -> torch.Tensor: ...
    def global_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor: ...
    def global_from_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor: ...
    def text_features(self, texts: list[str]) -> torch.Tensor: ...
    def score(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor: ...
    def detect(self, patch_tokens: torch.Tensor) -> dict: ...


@dataclass
class Encoder:
    """A uniform inference surface over base or finetuned SigLIP2."""

    name: str                       # human label for the report
    vlm: object                     # SigLIP2 backbone
    adapter: object                 # SigLIP2FinetuneAdapter
    scaler: ContrastiveScaler       # calibrated logit_scale / logit_bias
    device: torch.device
    head: object | None = None      # OwlDetectionHead (finetuned) or None
    semantic_variant: str | None = None  # "region_pool" | "per_token" | None
    has_detection: bool = False     # whether OWL localisation is available
    autocast_dtype: torch.dtype | None = None  # bf16 under eval mixed-precision

    # -- trunk identity (token/pixel cache key) --------------------------
    # Deliberately UNANNOTATED, so @dataclass leaves it a plain class attribute
    # rather than turning it into a constructor field: every existing
    # Encoder(...) call site stays untouched and the default is exactly
    # `self.name`, i.e. today's per-column caching.
    _trunk_key = None

    @property
    def trunk_key(self) -> str:
        """Key identifying the frozen trunk that produced :meth:`patch_tokens`.

        ``FeatureCache`` memoizes tokens (and the pixels/transform feeding them)
        under this instead of :attr:`name`, so two columns whose trunks are
        provably bit-identical — e.g. off-the-shelf SigLIP2 and a
        pooling-head-only finetune of it — run ONE ViT forward per image and hold
        ONE copy of the tokens. Defaults to :attr:`name`, so behaviour is
        unchanged until :func:`evaluation.dense.trunk_sharing.assign_trunk_keys`
        assigns a shared key after :func:`~evaluation.dense.trunk_sharing.trunk_mismatch`
        proves the two trunks equal.
        """
        return self._trunk_key or self.name

    @trunk_key.setter
    def trunk_key(self, value: str) -> None:
        self._trunk_key = str(value)

    # -- static geometry -------------------------------------------------
    @property
    def image_size(self) -> int:
        return self.adapter.image_size

    @property
    def patch_size(self) -> int:
        return self.adapter.patch_size

    @property
    def grid_size(self) -> int:
        return self.adapter.grid_size

    @property
    def embed_dim(self) -> int:
        return self.adapter.embed_dim

    @property
    def dense_pool_head(self):
        """The pooling head to use for *region/dense* readouts (``None`` = global).

        For a dual-pool-head finetune the adapter carries a dedicated region head
        (trained on region pooling); the windowed and per-patch dense readouts
        below pool through it so they reflect the region specialisation rather
        than the global image-embedding head. Every other encoder (base, single-
        head region_pool, per_token, crop) has no ``region_head`` → ``None`` →
        the global head, i.e. unchanged behaviour.
        """
        return getattr(self.adapter, "region_head", None)

    def patch_only(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Drop the sequence prefix, leaving ``(..., N_patches, D)``.

        Region bag indices are 0-based over the **patch grid**, but
        ``adapter.patch_tokens`` returns the encoder's whole sequence — which on
        a CLS-pooled backbone is ``[CLS, patch_0, …]`` (DINOv3 adds registers).
        The pooling readouts never notice: ``region_pool`` / ``value_region_pool``
        hand the full sequence to the adapter, which splits the prefix off
        itself. A readout that projects the tokens and then indexes the RESULT
        with bag indices has no such protection — it silently reads
        ``patch_{i-1}`` for every ``i`` and can never reach the last patch. This
        is that guard; call it before any such direct indexing.

        A **no-op on SigLIP2** (``num_prefix_tokens == 0``, every position is a
        patch), which is what makes it safe to add under already-published
        SigLIP2 numbers — they cannot move.
        """
        prefix = self.adapter.num_prefix_tokens
        return patch_tokens[..., prefix:, :] if prefix else patch_tokens

    # -- forward helpers (all no-grad) -----------------------------------
    def _autocast(self):
        """Autocast matching the eval model's mixed precision.

        The bridged :class:`EvalModel` may hold **bf16** weights and expects its
        forwards to run under autocast (see ``EvalModel.encode_images``). The
        dense caches feed **fp32** pixels/tokens, so every model forward here
        must autocast — otherwise SigLIP's patch-embed Conv2d sees fp32 inputs
        against bf16 weights and raises. Every forward casts its result back to
        fp32 at the boundary (mirroring ``encode_images(...).float()``), so the
        scaler, metrics and numpy downstream stay fp32 exactly as the fp32
        (``autocast_dtype=None``, base-encoder) path. Disabled → identity.
        """
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_dtype is not None,
        )

    @torch.no_grad()
    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Dense patch tokens ``(B, P, D)`` (hidden-dim space)."""
        with self._autocast():
            return self.adapter.patch_tokens(pixel_values).float()

    @torch.no_grad()
    def region_pool(
        self,
        patch_tokens: torch.Tensor,
        pad: torch.Tensor,
        mask: torch.Tensor,
        image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Attention-pool patch tokens over per-region bags → ``(R, D)``."""
        with self._autocast():
            return self.adapter.pool_regions_from_tokens(patch_tokens, pad, mask, image_idx).float()

    def value_region_pool(
        self,
        patch_tokens: torch.Tensor,
        pad: torch.Tensor,
        mask: torch.Tensor,
        image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """CLIPSelf-style value readout over per-region bags → ``(R, D)``.

        Per-token value-pathway features (attention mixing discarded), unit-
        normalised, mean-pooled over the bag — the readout CLIPSelf / SFF-CLIP
        report as "Boxes"/"Masks" on COCO-panoptic. Same bag contract as
        :meth:`region_pool`; the adapter raises for backbones without a value
        projection (see ``models.finetune_adapter``).
        """
        with self._autocast():
            return self.adapter.value_pool_regions_from_tokens(
                patch_tokens, pad, mask, image_idx
            ).float()

    @torch.no_grad()
    def per_patch_text_features(self, patch_tokens_2d: torch.Tensor) -> torch.Tensor:
        """Per-patch text-comparable embeddings ``(P, D)`` via the pool-head hack.

        Projects each patch token through the attention head's value / output
        projections (the same transform the pool head applies). This is a
        *fallback* dense path for models without a trained per-token head — it
        reuses a head trained for *global* pooling, so it is only an approximation
        of dense semantics. For the finetuned encoders these projections carry the
        trained pool-head weights.
        """
        with self._autocast():
            return self.vlm.project_patch_tokens(patch_tokens_2d, head=self.dense_pool_head).float()

    @torch.no_grad()
    def dense_patch_features(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Best available per-patch text-comparable features ``(P, D)``.

        Prefers a **trained per-token class projection** when the model has one
        (OWL ``per_token``: ``token_embed = class_proj(tokens)`` — a head built
        explicitly for per-patch text alignment). Falls back to the pool-head
        projection hack (:meth:`per_patch_text_features`) for models that lack a
        dense head (base SigLIP, region_pool, crop). This is what makes the
        segmentation comparison fair: each model is read out through its *own*
        best dense path, not forced through the global-pool hack.

        Args:
            patch_tokens: ``(1, P, D)`` dense tokens for one image.
        """
        if self.head is not None:
            with self._autocast():
                out = self.head(patch_tokens)
            token_embed = out.get("token_embed")
            if token_embed is not None:
                return token_embed[0].float()  # (P, D) trained per-token; normalised downstream
        return self.per_patch_text_features(patch_tokens[0])

    @torch.no_grad()
    def windowed_dense_features(self, patch_tokens: torch.Tensor, window_size: int) -> torch.Tensor:
        """Dense features by applying the MAP head over each ``k×k`` patch window.

        Slides a ``window_size × window_size`` window over the patch grid (stride 1,
        edge-replicated) and pools each window through the attention head — the
        repo's :func:`dense.sliding_window.extract_attn_window_features`. This is
        the operation region_pool was *trained* for (pool a region through the
        head), so it gives it meaningful dense semantics that single-patch
        projection cannot. Returns ``(g, g, D)`` text-comparable features.
        """
        from dense.sliding_window import extract_attn_window_features

        g = self.grid_size
        feat_map = patch_tokens[0].reshape(g, g, -1)
        with self._autocast():
            return extract_attn_window_features(
                self.vlm, feat_map, window_size=window_size, stride=1, head=self.dense_pool_head
            ).float()

    @torch.no_grad()
    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Global image embedding ``(B, D)`` (attention-pooled, not normalised)."""
        with self._autocast():
            return self.adapter.image_features(pixel_values).float()

    @torch.no_grad()
    def global_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Resolution-safe global image embedding ``(B, D)``.

        Pools ALL patch tokens through the attention head (no key mask) — the
        same head that produces the global embedding, but driven by
        :meth:`patch_tokens` so it interpolates position embeddings at hires
        (SigLIP2's ``get_image_features`` does not, and would error at a
        non-native resolution). For the finetuned encoders this uses their trained
        pool head, consistent with how each model forms its global embedding.

        **Backbones with no gradable attention pooler** (CLIP, DINOv3.txt) take
        their own global path instead: for a CLS-token model the global embedding
        IS the CLS token, and there is no head to pool through. That path is
        resolution-safe on its own terms — ``CLIPFinetuneAdapter.image_features``
        threads ``interpolate_pos_encoding`` — so nothing is given up by taking
        it. Without this branch every CLIP call landed in
        ``pool_with_attention_head_grad``'s ``NotImplementedError``, which is what
        killed the CLIP crop baseline.
        """
        if not self.vlm.has_attention_pool_head():
            return self.image_features(pixel_values)
        tokens = self.patch_tokens(pixel_values)  # (B, P, D), interpolation-aware (autocast+fp32)
        return self.global_from_tokens(tokens)

    @torch.no_grad()
    def global_from_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Global image embedding ``(B, D)`` from precomputed patch tokens.

        The pooling half of :meth:`global_image_features` — callers holding
        cached tokens (``FeatureCache.tokens``) skip the redundant ViT forward.
        No key mask = all patches, through the (trained) attention pool head.
        """
        with self._autocast():
            return self.vlm.pool_with_attention_head_grad(patch_tokens).float()

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        """Encode label strings with the frozen text tower → ``(N, D)`` raw.

        ``frozen_text_features`` is the finetune-time API (it exists so a task can
        pick the frozen path over the grad-enabled one). An eval-only adapter need
        not carry it — ``AlphaCLIPFinetuneAdapter`` implements the abstract
        ``encode_class_prompts`` instead, which is the SAME frozen text tower run
        in chunks (compare ``CLIPFinetuneAdapter``'s two methods). Falling back to
        it is what lets an Alpha-CLIP column encode a vocabulary at all; every
        adapter that has ``frozen_text_features`` is untouched.
        """
        encode = getattr(self.adapter, "frozen_text_features", None)
        if encode is None:
            encode = self.adapter.encode_class_prompts
        with self._autocast():
            return encode(list(texts)).float()

    @torch.no_grad()
    def score(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        """Calibrated ``logit_scale * cos + logit_bias`` logits ``(N, M)``."""
        return self.scaler(img, txt)

    @torch.no_grad()
    def detect(self, patch_tokens: torch.Tensor) -> dict:
        """Run the OWL heads → ``{pred_boxes, objectness, token_embed}``."""
        if self.head is None:
            raise RuntimeError(f"Encoder {self.name!r} has no detection head.")
        with self._autocast():
            out = self.head(patch_tokens)
        return {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}


class _EncoderImageTextScorer:
    """Adapt an :class:`Encoder` to the minimal ``BaseVLM``-like surface the
    image-level multilabel runner needs: ``encode_image(PIL) -> (D,)``,
    ``encode_text(str) -> (D,)`` and ``logit_calibration() -> (scale, bias)``.

    The global image embedding is produced by the encoder's **trained** pool head
    (resolution-safe :meth:`Encoder.global_image_features`), and the calibration is
    the run's **trained** :class:`ContrastiveScaler`, so the above-threshold
    metrics measure the checkpoint's real firing point rather than the base
    backbone's.
    """

    def __init__(self, encoder: Encoder):
        from datasets.transforms import build_region_transform_for_vlm

        self._enc = encoder
        self._tf = build_region_transform_for_vlm(
            encoder.vlm, image_size=encoder.image_size, letterbox=False
        )

    @torch.no_grad()
    def encode_image(self, image):
        pix = self._tf(image).unsqueeze(0).to(self._enc.device)
        return self._enc.global_image_features(pix)[0]  # (D,)

    @torch.no_grad()
    def encode_text(self, text: str):
        return self._enc.text_features([text])[0]  # (D,)

    def logit_calibration(self):
        sc = self._enc.scaler
        bias = None if sc.logit_bias is None else float(sc.logit_bias.detach())
        return float(sc.logit_scale.detach()), bias


def as_image_text_scorer(encoder: Encoder) -> _EncoderImageTextScorer:
    """Wrap ``encoder`` for :func:`evaluation.dense.multilabel.evaluate_dataset`."""
    return _EncoderImageTextScorer(encoder)


def encoder_from_eval_model(model) -> Encoder:
    """Wrap an :class:`evaluation.model_loading.EvalModel` as an :class:`Encoder`.

    The bridge that lets the dense tasks run under the task-based eval runner
    (one model per run): everything an :class:`Encoder` column needs already
    exists on the loaded ``EvalModel`` — the ``FinetuneAdapter``, the trained
    scaler (checkpoint kind) or the backbone calibration (backbone kind), and
    the OWL head when the rebuilt training task carries one. Pure wrapping;
    no weights are loaded here.
    """
    task = getattr(model, "_task", None)
    if task is not None and getattr(task, "scaler", None) is not None:
        scaler = task.scaler
    else:
        scale, bias = model.calibration
        scaler = ContrastiveScaler(scale, bias).to(model.device)
    scaler.eval()
    head = getattr(task, "head", None)
    has_detection = head is not None and hasattr(head, "box_head")
    return Encoder(
        name=model.label,
        vlm=model.adapter.vlm,
        adapter=model.adapter,
        scaler=scaler,
        device=model.device,
        head=head if has_detection else None,
        semantic_variant=getattr(task, "semantic_variant", None),
        has_detection=has_detection,
        autocast_dtype=model.autocast_dtype,  # bf16 forwards match EvalModel.encode_images
    )


def build_base_encoder(cfg: DictConfig, device: torch.device, *, backbone: str, label: str) -> Encoder:
    """Vanilla SigLIP2 at ``backbone`` (no checkpoint, no LoRA)."""
    vlm = load_model(backbone, cfg=cfg)
    adapter = build_finetune_adapter(vlm).to(device).eval()
    scale, bias = vlm.logit_calibration()
    scaler = ContrastiveScaler(scale, bias).to(device).eval()
    return Encoder(
        name=label,
        vlm=vlm,
        adapter=adapter,
        scaler=scaler,
        device=device,
        has_detection=False,
    )


def load_finetune_cfg(
    conf_dir: Path,
    config_name: str,
    path_cfg,
    *,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Compose the training config of a finetuned run (for task reconstruction).

    Uses a fresh Hydra context so the OWL config's ``defaults`` (data nodes, etc.)
    resolve exactly as at train time. The outer ``@hydra.main`` config is already
    materialised, so clearing the global Hydra here is safe.
    """
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(conf_dir)):
        ft_cfg = compose_recipe(config_name, path_cfg=path_cfg, overrides=overrides or [])
    OmegaConf.set_struct(ft_cfg, False)
    return ft_cfg


def build_finetuned_encoder(
    ft_cfg: DictConfig,
    ckpt_dir: Path,
    device: torch.device,
    *,
    label: str,
    wise_ft_alpha: float | None = None,
) -> Encoder:
    """Rebuild a finetuned task from its config and load the checkpoint weights.

    Builds the adapter + task with :func:`finetune.build.build_task_from_recipe`
    (the build training uses), then loads the saved directory through
    Accelerate (:func:`finetune.build.load_checkpoint_weights` with
    ``reader="accelerate"``). The trained pool head and LoRA deltas live in
    ``model.safetensors``; the trainer's ``TrainState`` sidecar is discarded.
    A lean training checkpoint is refused with a ``ValueError``.

    Works for any task: OWL detection tasks expose ``head``/``semantic_variant``;
    region/crop contrastive tasks have neither (``has_detection=False`` → the OWL
    localisation task is skipped for them, but region pooling / per-patch
    segmentation / multilabel all still run through the shared adapter API).

    ``wise_ft_alpha`` (None = plain finetuned load): produce a WiSE-FT
    interpolation instead (see :func:`finetune.build.load_checkpoint_weights`).
    ``alpha=1`` == this checkpoint;
    ``alpha=0`` == the base backbone through the same (cloned) head. The base is
    the config's own ``default_backbone`` — no separate base ckpt — so a WiSE-FT
    column is just this same entry with an ``alpha``.
    """
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")
    require_full_checkpoint(ckpt_dir)

    built = build_task_from_recipe(ft_cfg, preload_dtype=None, for_training=False)
    vlm = built.adapter.vlm
    task = load_checkpoint_weights(
        built.task, ckpt_dir, reader="accelerate", wise_ft_alpha=wise_ft_alpha, device=device
    )
    task.eval()

    head = getattr(task, "head", None)
    has_detection = head is not None and hasattr(head, "box_head")
    return Encoder(
        name=label,
        vlm=vlm,
        adapter=task.adapter,
        scaler=task.scaler,
        device=device,
        head=head if has_detection else None,
        semantic_variant=getattr(task, "semantic_variant", None),
        has_detection=has_detection,
    )
