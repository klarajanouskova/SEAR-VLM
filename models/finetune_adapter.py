"""Trainable wrapper around a ``BaseVLM``.

The ``BaseVLM`` instances in :mod:`models` are inference-oriented: their
forward methods are decorated with ``@torch.no_grad`` and the underlying HF
model is set to ``eval()``. For finetuning we need a real ``nn.Module`` that
returns image features *with gradients*, plus a way to surface backbone-
specific knobs (LoRA target modules, frozen-text-encoder access) to the
finetune package without leaking them everywhere.

This module provides:

- :class:`FinetuneAdapter` — abstract base; ``nn.Module`` that exposes
  ``image_features(pixel_values)`` returning ``(B, embed_dim)`` features.
- :class:`SigLIP2FinetuneAdapter` — concrete adapter for SigLIP / SigLIP2,
  which pools regions through its attention-pooling (MAP) head.
- :class:`CLSPoolFinetuneAdapter` — shared base for backbones with **no** MAP
  head, which pool regions through the CLS token instead: the final vision
  block, run with its keys/values restricted to the region's patches, *is* an
  attention-pooling head whose query is the image's own CLS token rather than a
  learned probe. :class:`CLIPFinetuneAdapter` is the concrete CLIP case.
- :func:`build_finetune_adapter` — factory dispatched on backbone type.

The adapter does **not** apply the L2-normalize that ``encode_image`` does,
because:

- Linear-probe heads typically operate on raw features.
- Prompt-contrastive heads normalize both image and text features themselves.

Heads that want normalized features can call ``F.normalize`` themselves.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from models.alphaclip import AlphaCLIP
from models.base_vlm import BaseVLM
from models.clip import CLIP
from models.dinov3txt import DINOv3Txt
from models.eva02clip import EVA02CLIP
from models.eva_clip import EvaClip
from models.siglip2 import SigLIP2


def _mean_pool_bags(
    per_token: torch.Tensor,
    region_indices_pad: torch.Tensor,
    region_mask: torch.Tensor,
    region_image_idx: torch.Tensor,
) -> torch.Tensor:
    """Masked mean of per-token features over per-region bags → ``(R, E)``.

    The gather half of ``pool_regions_from_tokens`` without any pooling head:
    used by the ``value_pool`` readout, whose pooling IS the plain mean.
    ``region_indices_pad`` indexes ``per_token``'s token axis (prefix already
    sliced off by the caller); ``-1`` marks padding, ignored via the mask.
    """
    per_region = per_token[region_image_idx]                    # (R, N, E)
    safe_idx = region_indices_pad.clamp(min=0)
    gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, per_region.shape[-1])
    gathered = torch.gather(per_region, dim=1, index=gather_idx)  # (R, K_max, E)
    w = region_mask.to(gathered.dtype).unsqueeze(-1)            # (R, K_max, 1)
    return (gathered * w).sum(1) / w.sum(1).clamp(min=1e-12)


class FinetuneAdapter(nn.Module, ABC):
    """``nn.Module`` wrapping a :class:`BaseVLM` for finetuning.

    Subclasses expose a grad-enabled image forward and the metadata the
    finetune package needs to assemble heads, freeze/LoRA strategies, and
    contrastive prompt classifiers.
    """

    #: How many NON-patch positions :meth:`patch_tokens` puts at the front of the
    #: sequence. 0 = every position is a patch, which is SigLIP2's layout (no CLS)
    #: and the only safe default: an adapter with a prefix must say so, because
    #: region bag indices are 0-based over the PATCH GRID and any consumer that
    #: indexes the token tensor directly is off by exactly this much.
    #: :class:`CLSPoolFinetuneAdapter` overrides it (1 for CLIP, 1 + registers for
    #: DINOv3). Adapters with no dense path at all (Alpha-CLIP) inherit
    #: it harmlessly — their ``patch_tokens`` raises before anyone can index it.
    num_prefix_tokens: int = 0

    def __init__(self, vlm: BaseVLM):
        super().__init__()
        self.vlm = vlm
        # Register the underlying HF module so .to(), DDP/Accelerate, and
        # state_dict traversal see backbone parameters owned by the adapter.
        self.backbone = vlm.model
        self._backbone_frozen = False
        # Optional *second* attention-pooling head, installed by the
        # dual-pool-head strategy (:func:`finetune.adapters.apply_lora_dual_pool_head`).
        # When set, the region-pooling path runs through this head while the
        # backbone's own ``vision_model.head`` stays the global image-embedding
        # head — so the two specialise independently on a shared encoder. ``None``
        # keeps the single-head behaviour (region == global head). Registered as a
        # submodule when assigned, so it participates in ``.to()``, DDP, the
        # optimizer's trainable set, and ``state_dict`` round-trips automatically.
        self.region_head: nn.Module | None = None
        # Capacity ladder: how many trailing trunk blocks the region tail owns
        # (1 = the pooler alone). Set by install_region_pool_head.
        self.pool_layers: int = 1
        # Optional input-resolution override (OWL-style): feed images at a size
        # different from the backbone's native one and bicubically interpolate
        # the learned position embeddings at runtime. ``None`` = native size.
        self._image_size_override: int | None = None
        # Sub-modules that must stay in train mode even when the frozen
        # backbone is forced to eval — e.g. PEFT's lora_dropout (adapters.py).
        self._train_when_frozen: list[nn.Module] = []
        # Train mode by default — caller (adapters.py) decides what to freeze.
        self.train()

    def train(self, mode: bool = True):
        """Keep the backbone in eval mode when it is frozen.

        PyTorch's nn.Module.train() recurses into all children, which would
        re-enable dropout on a frozen backbone. We intercept the call so that
        freeze_backbone's eval() isn't silently undone at the start of each
        training epoch. Modules listed in ``_train_when_frozen`` (the LoRA
        dropouts, which belong to the *trainable* delta path) are re-enabled
        after the backbone-wide eval().
        """
        super().train(mode)
        if mode and self._backbone_frozen:
            self.vlm.model.eval()
            # The region head (dual-pool-head recipe) is trainable but, like the
            # global head inside the frozen backbone, runs with a deterministic
            # forward — keep it in eval mode for parity (it has no dropout/BN, so
            # this never changes its output; gradients flow regardless of mode).
            if self.region_head is not None:
                self.region_head.eval()
            for m in self._train_when_frozen:
                m.train()
        return self

    def install_region_pool_head(self, n_layers: int = 1) -> nn.Module:
        """Clone the backbone's attention-pooling head into a separate region head.

        ``n_layers`` is the capacity ladder — see
        :meth:`BaseVLM.clone_pooling_head`. 1 = the pooler alone (the original
        behaviour); N > 1 additionally clones the last N-1 trunk blocks into a
        region-only tail. The ORIGINAL modules always keep the global job, so the
        preservation guarantee holds at any depth.

        Deep-copies :meth:`BaseVLM.pooling_head` (the global image-embedding head)
        — weights and all — registers the copy as :attr:`region_head`, and marks
        every parameter trainable. After this call the region-pooling path runs
        through the clone while ``vision_model.head`` keeps producing the global
        embedding, so the two heads start identical (both the pretrained MAP head)
        and diverge during training. The rest of the model is shared.

        Fails fast when the backbone exposes no pooling head, or when that head
        carries PEFT LoRA layers (``map_head='lora_mlp'``): a deep copy of a
        LoRA-wrapped head would not round-trip cleanly, so the dual-head recipe
        requires a plain (``map_head='full'``) head to clone.
        """
        head = self.vlm.pooling_head()
        if head is None:
            raise RuntimeError(
                f"install_region_pool_head: {type(self.vlm).__name__}.pooling_head() "
                "returned None; the dual-pool-head recipe needs an attention-pooling head."
            )
        if any("lora_" in name for name, _ in head.named_parameters()):
            raise RuntimeError(
                "install_region_pool_head: the MAP head carries LoRA layers "
                "(map_head='lora_mlp'); cloning it would not round-trip. Use "
                "map_head='full' so the head is plain trainable weights before cloning."
            )
        self.pool_layers = int(n_layers)
        region_head = self.vlm.clone_pooling_head(int(n_layers))
        for p in region_head.parameters():
            p.requires_grad = True
        self.region_head = region_head
        return region_head

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Output dim of :meth:`image_features` and the text-comparable space."""

    @property
    @abstractmethod
    def lora_target_modules(self) -> list[str]:
        """Module names within the *vision* tower to wrap with LoRA."""

    @property
    def lora_block_container(self) -> str:
        """Dotted path from the vision tower to the ModuleList of transformer
        blocks. HF SigLIP/CLIP use ``encoder.layers``; override for other layouts."""
        return "encoder.layers"

    @property
    def lora_attn_attr(self) -> str:
        """Attribute on each block holding the attention module (``self_attn`` on
        HF SigLIP/CLIP; override for other layouts)."""
        return "self_attn"

    @property
    def vision_tower_attr(self) -> str:
        """Name of the ``vlm.model`` attribute holding the vision tower that LoRA
        wrapping swaps (``vision_model`` for HF SigLIP/CLIP)."""
        return "vision_model"

    @property
    def image_size(self) -> int:
        """Side length the model is run at (pixels).

        The ``input_resolution`` override (set via :meth:`set_input_resolution`)
        takes precedence over the backbone's native size; everything downstream
        — the patch grid, the per-patch box prior, the input transform — derives
        from this, while the position embeddings are interpolated at runtime.
        """
        if self._image_size_override is not None:
            return self._image_size_override
        return self.vlm.image_size

    def set_input_resolution(self, resolution: int | None) -> None:
        """Run the backbone at ``resolution`` px (must be a multiple of the patch
        size), interpolating the learned position embeddings to the resulting
        grid. ``None`` keeps the native size. OWL-style high-res finetuning."""
        if resolution is None:
            return
        r = int(resolution)
        if r % self.vlm.patch_size != 0:
            raise ValueError(
                f"input_resolution={r} must be a multiple of patch_size "
                f"{self.vlm.patch_size}."
            )
        self._image_size_override = r

    @property
    def interpolate_pos(self) -> bool:
        """True when running at a non-native size (→ interpolate pos-embeds)."""
        return (
            self._image_size_override is not None
            and self._image_size_override != self.vlm.image_size
        )

    @property
    def patch_size(self) -> int:
        """Patch side length (pixels). Forwarded from ``vlm``."""
        return self.vlm.patch_size

    @property
    def grid_size(self) -> int:
        """Patches per side of the square token grid (``image_size // patch_size``)."""
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        """Total patch tokens produced by one image (``grid_size ** 2``)."""
        return self.grid_size * self.grid_size

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Grad-enabled dense patch tokens ``(B, P, D)`` from the vision tower.

        These are the post-layernorm ``last_hidden_state`` tokens (hidden-dim
        space), the substrate the OWL-style dense detection heads operate on.
        Default raises so backbones without a dense path fail fast; SigLIP2
        overrides.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose dense patch_tokens; "
            "implement it for dense (OWL-style) finetuning on this backbone."
        )

    def pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Pool already-computed patch tokens over per-region patch bags.

        Same contract as :meth:`region_features` but takes precomputed
        ``patch_tokens`` ``(B_img, P, D)`` instead of running the ViT — so a
        caller that already has the dense tokens (e.g. the OWL task, which needs
        them for the box/objectness heads too) can pool predicted- or GT-box
        regions without a second forward. Default raises; SigLIP2 overrides.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement pool_regions_from_tokens."
        )

    def value_pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-pool per-token VALUE-pathway features over per-region bags.

        The CLIPSelf / MaskCLIP dense protocol (their mask-pool and RoI "v2"
        readouts): per-token features from ``vlm.project_patch_tokens`` —
        attention mixing discarded — L2-normalised per token, then a plain
        masked mean over the region's bag. No attention pooling, no CLS.
        Same tensor contract as :meth:`pool_regions_from_tokens`; returns
        ``(R, embed_dim)``. Default raises; the CLS-pool and SigLIP2 families
        override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement value_pool_regions_from_tokens."
        )

    def region_features(
        self,
        pixel_values: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Per-region pooled features in the text-comparable space (with gradients).

        Default implementation raises ``NotImplementedError`` so backbones that
        do not yet expose a region path fail fast. SigLIP2 overrides this in
        :class:`SigLIP2FinetuneAdapter`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement region_features. "
            "Implement it for region-aware finetuning on this backbone."
        )

    def per_patch_features_grad(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Grad-enabled per-patch text-comparable features ``(B, P, D)``.

        Each patch is read out through the trained pooling head as a *single-token
        region* — the grad-enabled, training-time counterpart of the eval-only
        ``project_patch_tokens`` per-patch readout. This is the "local" feature
        the TIPS local→global loss aligns to the global embedding. Default raises;
        SigLIP2 overrides.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement per_patch_features_grad; "
            "implement it for TIPS-style local→global alignment on this backbone."
        )

    def global_features_from_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Grad-enabled global embedding ``(B, D)`` = pooling head over all tokens.

        The "global" feature the TIPS local→global loss aligns patches to. Reuses
        precomputed ``patch_tokens`` (no second ViT forward) and the SAME pooling
        head the global image embedding uses. Default raises; SigLIP2 overrides.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement global_features_from_tokens."
        )

    @abstractmethod
    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Return image features in the text-comparable space (with gradients).

        Args:
            pixel_values: ``(B, 3, H, W)`` already normalized by the dataset
                transform.

        Returns:
            ``(B, embed_dim)`` features, **not** L2-normalized.
        """

    @abstractmethod
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        """Encode classifier prompts once with the frozen text tower.

        Used by ``PromptContrastiveHead`` to build a fixed text-feature
        classifier matrix. Returns ``(num_classes, embed_dim)``, **not**
        L2-normalized — heads handle that.
        """

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.image_features(pixel_values)

    @property
    def text_tower_trainable(self) -> bool:
        """True when any text-tower parameter has ``requires_grad``.

        Tasks use this to pick the grad-enabled :meth:`text_features` path
        over the frozen one. Backbones without a text tower (or without a
        grad text path) return False here and never hit ``text_features``.
        """
        return False

    def text_features(self, texts: list[str]) -> torch.Tensor:
        """Grad-enabled text encoding for backbones whose text tower trains.

        Returns ``(N, embed_dim)`` features, **not** L2-normalized. The
        default raises so a strategy that unfreezes text params on a backbone
        without a grad text path fails fast instead of silently training
        the text tower with no gradient flow.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement text_features; the text "
            "tower cannot be finetuned on this backbone."
        )

    @property
    def vision_tower(self) -> nn.Module:
        """The vision sub-module that LoRA / freezing should target."""
        return self._vision_tower()

    @abstractmethod
    def _vision_tower(self) -> nn.Module:
        ...


class SigLIP2FinetuneAdapter(FinetuneAdapter):
    """Finetune adapter for SigLIP / SigLIP2.

    The "image features" path mirrors ``SigLIP2.encode_image`` but without
    ``@torch.no_grad`` and without the final L2-normalize. Concretely we run
    the vision encoder and the attention pooling head — the same path the
    model was trained with — so finetuning the head adapts the same module
    SigLIP uses to produce its global embedding.
    """

    def __init__(self, vlm: SigLIP2):
        super().__init__(vlm)
        self._embed_dim = vlm.model.config.vision_config.hidden_size

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def lora_target_modules(self) -> list[str]:
        return ["q_proj", "k_proj", "v_proj", "out_proj"]

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.vision_model

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # interpolate_pos_encoding must be threaded here too, not only in
        # patch_tokens: set_input_resolution documents itself as governing
        # "everything downstream", but this global path ignored it, so a
        # non-native resolution died on the position-embedding shape.
        out = self.vlm.model.get_image_features(
            pixel_values=pixel_values,
            interpolate_pos_encoding=self.interpolate_pos,
        )
        return self.vlm._pooled(out)

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Grad-enabled dense patch tokens ``(B, P, D)`` — the FROZEN TRUNK output.

        At ``pool_layers == 1`` (the default) the trunk is the whole vision tower
        and this returns ``last_hidden_state`` (post-layernorm), exactly as before.

        At ``pool_layers = N > 1`` the region tail owns the last ``N-1`` encoder
        blocks, so the trunk must stop short of them — the blocks are stepped
        explicitly and ``post_layernorm`` is NOT applied here (it belongs to the
        tail, and both the region clone and the original global path apply their
        own copy via ``apply_pre_pool_blocks``).

        SigLIP2 has no CLS token, so every position is a patch.
        """
        vm = self.vlm.model.vision_model
        n_tail_blocks = self.pool_layers - 1
        if n_tail_blocks == 0:
            out = vm(
                pixel_values=pixel_values,
                output_hidden_states=False,
                output_attentions=False,
                # Interpolate the learned absolute position embeddings to the input's
                # patch grid when running at a non-native resolution (OWL-style).
                interpolate_pos_encoding=self.interpolate_pos,
            )
            return out.last_hidden_state  # (B, P, D)

        hidden = vm.embeddings(
            pixel_values, interpolate_pos_encoding=self.interpolate_pos
        )
        for layer in vm.encoder.layers[: len(vm.encoder.layers) - n_tail_blocks]:
            hidden = layer(hidden, attention_mask=None)
        return hidden  # (B, P, D), pre-post_layernorm

    def pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Attention-pool precomputed patch tokens over per-region patch bags.

        Gathers each region's patch tokens (padded to a common ``K_max``) from
        ``patch_tokens`` and pools them with the model's attention-pooling head
        under a key-padding mask, so padding positions never influence the
        pooled output. Returns ``(R, embed_dim)``, **not** L2-normalised.

        Args:
            patch_tokens: ``(B_img, P, D)`` dense tokens (e.g. from
                :meth:`patch_tokens`).
            region_indices_pad: ``(R, K_max)`` long; ``-1`` marks padding.
            region_mask: ``(R, K_max)`` bool; ``True`` = valid patch.
            region_image_idx: ``(R,)`` long; source image of each region.
        """
        # Region tail: with pool_layers > 1 the clone owns trailing trunk blocks.
        # They run on the WHOLE image sequence (once per image, not per region), so
        # this is cheap, and only then are the per-region bags gathered.
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=self.region_head
        )
        per_region_tokens = patch_tokens[region_image_idx]  # (R, P, D)
        # Replace -1 (pad) with 0 to avoid out-of-bounds; the mask ignores them.
        safe_idx = region_indices_pad.clamp(min=0)  # (R, K_max)
        gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, per_region_tokens.shape[-1])
        gathered = torch.gather(per_region_tokens, dim=1, index=gather_idx)  # (R, K_max, D)
        key_padding_mask = ~region_mask  # nn.MultiheadAttention: True = mask out
        # ``region_head`` is the dedicated region pooler when the dual-pool-head
        # strategy installed one; ``None`` falls back to the shared global head.
        return self.vlm.pool_with_attention_head_grad(
            gathered, key_padding_mask=key_padding_mask, head=self._region_map_head()
        )

    def value_pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """CLIPSelf-style value readout: per-token value features, masked mean.

        SigLIP2 has no CLS prefix — every token is a patch, so the bag indices
        address ``patch_tokens`` directly. ``project_patch_tokens`` reads
        through the dedicated region MAP head when one exists (``None`` →
        the global head inside the method).
        """
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=self.region_head
        )
        val = self.vlm.project_patch_tokens(
            patch_tokens, head=self._region_map_head()
        )
        return _mean_pool_bags(
            val, region_indices_pad, region_mask, region_image_idx
        )

    def region_features(
        self,
        pixel_values: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Per-region pooled features in the text-comparable space (with gradients).

        Runs one ViT forward over ``pixel_values`` then attention-pools each
        region's patch tokens (see :meth:`pool_regions_from_tokens`).

        Args:
            pixel_values: ``(B_img, 3, H, W)`` already normalised.
            region_indices_pad: ``(R, K_max)`` long; ``-1`` marks padding.
            region_mask: ``(R, K_max)`` bool; ``True`` = valid patch.
            region_image_idx: ``(R,)`` long; source image of each region.

        Returns:
            ``(R, embed_dim)`` features, **not** L2-normalised.
        """
        patch_tokens = self.patch_tokens(pixel_values)  # (B_img, P, D)
        return self.pool_regions_from_tokens(
            patch_tokens, region_indices_pad, region_mask, region_image_idx
        )

    def _region_map_head(self) -> nn.Module | None:
        """The MAP head the region path pools through.

        ``install_region_pool_head`` stores a ModuleDict tail (blocks + post_ln +
        head); the pooler itself is its ``head`` entry. ``None`` (no clone
        installed) falls back to the backbone's own global MAP head.
        """
        if self.region_head is None:
            return None
        return self.region_head["head"]

    def per_patch_features_grad(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Grad-enabled per-patch features ``(B, P, D)`` via the MAP head.

        Pools each patch as a single-token region through the trained
        attention-pooling head. For a one-token bag the probe softmax is trivial,
        so this equals ``out_proj(W_v·token) + mlp(layernorm(·))`` — the
        grad-enabled twin of :meth:`SigLIP2.project_patch_tokens` (the exact
        readout the zero-shot-seg ``perpatch`` mode uses), so the TIPS loss trains
        the very pathway that collapses under region-pool finetuning.

        Note: this runs ``B * P`` single-token bags through the head. At a large
        ``B * P`` (e.g. 64 imgs × 576 patches) the intermediate is sizeable but
        bounded by the ``(B*P, D)`` output it has to produce anyway.
        """
        b, p, d = patch_tokens.shape
        bags = patch_tokens.reshape(b * p, 1, d)
        # Per-patch readout is a single-token *region*, so it shares the region
        # head when the dual-pool-head strategy installed one (``None`` = global).
        pooled = self.vlm.pool_with_attention_head_grad(bags, head=self.region_head)  # (B*P, D)
        return pooled.reshape(b, p, d)

    def global_features_from_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Grad-enabled global embedding ``(B, D)`` = MAP head over all tokens.

        Pools all patch tokens through the attention head with no key mask — the
        same head and operation that produces the global image embedding (matches
        ``image_features`` at native resolution, and is interpolation-safe at
        hires since it consumes already-computed ``patch_tokens``). **Not**
        L2-normalised — the scaler normalises.
        """
        # head=None throughout: the global embedding must come from the ORIGINAL
        # tail (blocks + post_layernorm + MAP head), never the region clone. That is
        # what keeps it identical to image_features and preserves zero-shot exactly.
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=None
        )
        return self.vlm.pool_with_attention_head_grad(patch_tokens)

    @property
    def text_tower_trainable(self) -> bool:
        return any(p.requires_grad for p in self.vlm.model.text_model.parameters())

    def text_features(self, texts: list[str]) -> torch.Tensor:
        """Grad-enabled mirror of :meth:`frozen_text_features`.

        Used by the contrastive tasks when the text tower carries trainable
        params (``apply_lora(text_num_last_layers=...)``). Same tokenization
        contract as the frozen path (``padding="max_length"``, shared
        truncation-safe :meth:`SigLIP2.tokenize_text`).
        """
        inputs = self.vlm.tokenize_text(list(texts), warn=False)
        out = self.vlm.model.get_text_features(**inputs)
        return self.vlm._pooled(out)

    @torch.no_grad()
    def frozen_text_features(self, texts: list[str], *, warn: bool = False) -> torch.Tensor:
        """Encode an arbitrary list of strings with the frozen text tower.

        Used by the contrastive tasks on every training/eval step (open-world
        text labels, not a fixed class vocabulary). Returns ``(N, embed_dim)``
        features, **not** L2-normalized — callers normalize as needed.

        SigLIP must tokenize with ``padding="max_length"`` — that is how it
        was trained; variable-length padding produces misaligned embeddings.
        Over-long captions are truncated by the shared
        :meth:`SigLIP2.tokenize_text` path.

        ``warn`` defaults to ``False`` here: captions come from the controlled
        crop pipeline (short by construction) and this runs every step, so the
        extra truncation-measuring tokenize pass is pure overhead on the hot
        path. Pass ``warn=True`` when feeding unvetted text.
        """
        inputs = self.vlm.tokenize_text(list(texts), warn=warn)
        out = self.vlm.model.get_text_features(**inputs)
        return self.vlm._pooled(out)

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        """Frozen-text-tower encoding of the 1000 ImageNet class prompts.

        SigLIP must tokenize with ``padding="max_length"`` — that's how it was
        trained; ``padding=True`` produces misaligned embeddings.  Class prompts
        are short, but they share the truncation-safe :meth:`SigLIP2.tokenize_text`
        path for consistency.
        """
        feats = []
        # Encode in chunks of 256 to keep peak memory bounded for 1000 classes.
        for i in range(0, len(prompts), 256):
            inputs = self.vlm.tokenize_text(prompts[i : i + 256])
            out = self.vlm.model.get_text_features(**inputs)
            f = self.vlm._pooled(out)
            feats.append(f)
        return torch.cat(feats, dim=0)


class CLSPoolFinetuneAdapter(FinetuneAdapter):
    """Region pooling for CLS-token backbones (CLIP, DINOv3.txt).

    These backbones ship no MAP head, so there is nothing to "train the pool
    head" on in SigLIP2's sense.  What they *do* have is a CLS token that the
    final block produces by attending over the patch tokens — which is the same
    operation a MAP head performs, with the image's own CLS token standing in
    for the learned probe.  Region pooling therefore means: run the last block's
    CLS query row with keys/values restricted to the region's patches.

    Consequences for the rest of the stack, and why they are not hacks:

    * :meth:`patch_tokens` returns the hidden states **entering the last block**
      — the *full* sequence including CLS at index 0 (and any register tokens),
      not just the patches.  The region task treats this tensor as opaque and
      hands it straight back to :meth:`pool_regions_from_tokens`, so widening it
      is safe; the layout is decoded here and nowhere else.
    * Blocks ``0..L-2`` are the frozen encoder; block ``L-1`` is the pool head.
      The block's patch-token *outputs* never reach the readout, so computing
      only its CLS row is exact.
    * Pooling over every patch reproduces the backbone's own global embedding
      bit-for-bit, which keeps the ``eval_at_start`` baseline honest.

    Subclasses supply the sequence layout via :attr:`num_prefix_tokens` (1 for
    CLIP: just CLS; 1 + num_registers for DINOv3).
    """

    #: Tokens before the patch grid in the encoder sequence. Index 0 is always
    #: CLS; DINOv3 inserts register tokens at 1..R between CLS and the patches.
    num_prefix_tokens: int = 1

    @property
    def lora_target_modules(self) -> list[str]:
        return ["q_proj", "k_proj", "v_proj", "out_proj"]

    def install_region_pool_head(self, n_layers: int = 1) -> nn.Module:
        """Clone the pooling head; the ORIGINAL stays frozen and keeps the global job.

        The point of the dual head here: training the shared pooler on region
        captions destroys the global image embedding, because on these backbones
        the pooler *is* the global head (measured: IN-1k zero-shot fell 25-38
        points within half an epoch). Cloning it means the original keeps
        producing the global embedding, untouched — so global performance is
        preserved **exactly, by construction**, with no anchor loss to tune — while
        the copy is free to specialise on regions with no trade-off at all.

        Both heads read off the same frozen trunk, so a step costs one trunk
        forward plus two cheap heads.
        """
        # Same fail-fast guards the base class applies — an override must not drop
        # them. A LoRA-wrapped head deep-copies into a clone whose weights would not
        # round-trip through merged_plain_state_dict.
        _head = self.vlm.pooling_head()
        if _head is None:
            raise RuntimeError(
                f"install_region_pool_head: {type(self.vlm).__name__}.pooling_head() "
                "returned None; the dual-head recipe needs a pooling head."
            )
        if any("lora_" in name for name, _ in _head.named_parameters()):
            raise RuntimeError(
                "install_region_pool_head: the pooling head carries LoRA layers; "
                "cloning it would not round-trip. Use plain trainable weights."
            )
        self.pool_layers = int(n_layers)
        region_head = self.vlm.clone_pooling_head(int(n_layers))
        for p in region_head.parameters():
            p.requires_grad = True
        self.region_head = region_head
        return region_head

    def _split_prefix(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split ``(B, P+N, D)`` into ``(prefix (B, P, D), patches (B, N, D))``.

        The prefix is CLS alone for CLIP, and ``[CLS, reg_0..reg_3]`` for DINOv3
        — which is why the pooling contract carries the whole prefix rather than
        just the CLS vector: DINOv3's head expects the registers in its input
        sequence.
        """
        p = self.num_prefix_tokens
        return tokens[:, :p], tokens[:, p:]

    def pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """CLS-pool precomputed tokens over per-region patch bags. ``(R, embed_dim)``.

        ``patch_tokens`` is the full prefixed sequence from :meth:`patch_tokens`;
        ``region_indices_pad`` indexes the *patch grid* (0-based over patches),
        so the prefix offset is resolved here and nowhere else.
        """
        # Capacity ladder: with pool_layers > 1 the clone owns trailing trunk blocks.
        # They run on the WHOLE image sequence (once per image, not per region), so
        # this must happen BEFORE the per-region gather. Omitting it silently made
        # pool_layers>1 a no-op on CLIP: the cloned blocks were trainable but never
        # executed, so the forward was bit-identical to pool_layers=1.
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=self.region_head
        )
        per_region = patch_tokens[region_image_idx]        # (R, P+N, D)
        prefix, patches = self._split_prefix(per_region)   # (R, P, D), (R, N, D)
        # -1 marks padding; clamp to a valid index and let the mask ignore it.
        safe_idx = region_indices_pad.clamp(min=0)
        gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
        gathered = torch.gather(patches, dim=1, index=gather_idx)  # (R, K_max, D)
        # ``region_head`` is the trained clone when the dual-head strategy installed
        # one; ``None`` falls back to the backbone's own (global) head.
        return self.vlm.pool_cls_over_region_grad(
            prefix, gathered, key_padding_mask=~region_mask, head=self.region_head
        )

    def value_pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """CLIPSelf-style value readout: per-token value features, masked mean.

        Reads through the dedicated region head when the dual-head recipe
        installed one (the ``dense_pool_head`` convention), else the backbone's
        own final block — which for an in-place finetune is the tuned one.
        """
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=self.region_head
        )
        _, patches = self._split_prefix(patch_tokens)               # (B, N, D)
        val = self.vlm.project_patch_tokens(patches, head=self.region_head)
        return _mean_pool_bags(
            val, region_indices_pad, region_mask, region_image_idx
        )

    def region_features(
        self,
        pixel_values: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.patch_tokens(pixel_values)
        return self.pool_regions_from_tokens(
            tokens, region_indices_pad, region_mask, region_image_idx
        )

    def global_features_from_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Global embedding ``(B, embed_dim)`` — the ORIGINAL head over all patches.

        Deliberately ``head=None``: the global embedding must come from the
        backbone's own (frozen) pooling head, never the region clone. That is what
        keeps it identical to ``image_features`` and preserves zero-shot exactly.
        """
        # head=None throughout: the global embedding must come from the ORIGINAL
        # tail, never the region clone. That is what keeps it identical to
        # image_features and preserves zero-shot exactly, at ANY ladder depth.
        patch_tokens = self.vlm.apply_pre_pool_blocks(
            patch_tokens, self.pool_layers, head=None
        )
        prefix, patches = self._split_prefix(patch_tokens)
        return self.vlm.pool_cls_over_region_grad(prefix, patches, head=None)

    def per_patch_features_grad(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Grad-enabled per-patch readout ``(B, N, embed_dim)`` — CLS over one patch.

        The single-token-bag case of the region pool: the TIPS local→global loss
        aligns these to :meth:`global_features_from_tokens`, so both must come
        out of the same head.
        """
        prefix, patches = self._split_prefix(patch_tokens)
        b, n, d = patches.shape
        bags = patches.reshape(b * n, 1, d)
        prefix_rep = prefix.repeat_interleave(n, dim=0)  # (B*N, P, D)
        pooled = self.vlm.pool_cls_over_region_grad(
            prefix_rep, bags, head=self.region_head
        )
        return pooled.reshape(b, n, -1)


class CLIPFinetuneAdapter(CLSPoolFinetuneAdapter):
    """Finetune adapter for OpenAI CLIP — region pooling via the CLS token.

    See :class:`CLSPoolFinetuneAdapter` for the pooling contract. CLIP's
    sequence is ``[CLS, patch_0..patch_{N-1}]`` (no registers), so the prefix is
    one token.
    """

    num_prefix_tokens = 1

    def __init__(self, vlm: CLIP):
        super().__init__(vlm)
        # The text-comparable space is the *projected* one (CLIP's text tower
        # also emits projection_dim), not the vision hidden size.
        self._embed_dim = vlm.model.config.projection_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.vision_model

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # interpolate_pos_encoding must be threaded here too, not just in
        # patch_tokens: CLIP's learned ABSOLUTE position embeddings are sized for
        # the native 224px grid, and get_image_features hard-raises
        # "Input image size doesn't match model" at any other resolution.
        out = self.vlm.model.get_image_features(
            pixel_values=pixel_values,
            interpolate_pos_encoding=self.interpolate_pos,
        )
        return self.vlm._pooled(out)

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Hidden states **entering the last block**: ``(B, 1+N, D)``, CLS at 0.

        Not ``last_hidden_state`` — that is the output of *all* blocks, and the
        last block is the pooling head this recipe trains, so it must not be
        pre-applied here.

        The blocks are stepped explicitly rather than asking the vision model
        for ``output_hidden_states=True``: transformers 5.x builds
        ``CLIPVisionTransformer``'s return as ``BaseModelOutputWithPooling(
        last_hidden_state=..., pooler_output=...)`` and drops ``hidden_states``
        on the floor, so that route silently yields ``None``. Stopping one block
        short also means the block we re-run as the pool head is never computed
        twice.
        """
        vm = self.vlm.model.vision_model
        hidden = vm.embeddings(
            pixel_values, interpolate_pos_encoding=self.interpolate_pos
        )
        hidden = vm.pre_layrnorm(hidden)  # HF's spelling, not a typo
        # Stop `pool_layers` blocks short — those belong to the pooling tail, and
        # pre-applying them here would both double-count them and (worse) leave the
        # cloned copies out of the graph entirely.
        end = len(vm.encoder.layers) - self.pool_layers
        for layer in vm.encoder.layers[:end]:
            hidden = layer(hidden, attention_mask=None)
        return hidden  # (B, 1+N, D)

    @property
    def text_tower_trainable(self) -> bool:
        return any(p.requires_grad for p in self.vlm.model.text_model.parameters())

    def text_features(self, texts: list[str]) -> torch.Tensor:
        inputs = self.vlm.tokenize_text(list(texts), warn=False)
        out = self.vlm.model.get_text_features(**inputs)
        return self.vlm._pooled(out)

    @torch.no_grad()
    def frozen_text_features(self, texts: list[str], *, warn: bool = False) -> torch.Tensor:
        inputs = self.vlm.tokenize_text(list(texts), warn=warn)
        out = self.vlm.model.get_text_features(**inputs)
        return self.vlm._pooled(out)

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        feats = []
        for i in range(0, len(prompts), 256):
            inputs = self.vlm.tokenize_text(prompts[i : i + 256])
            out = self.vlm.model.get_text_features(**inputs)
            feats.append(self.vlm._pooled(out))
        return torch.cat(feats, dim=0)


class DINOv3TxtFinetuneAdapter(CLSPoolFinetuneAdapter):
    """Finetune adapter for DINOv3.txt — region pooling through its vision head.

    The cleanest of the three: DINOv3.txt has a *real*, separable pooling head
    (2 self-attention blocks + LayerNorm + projection) sitting on a frozen
    backbone. ``pool_head`` trains the last head block, the final LayerNorm and
    the projection; the first head block is treated as frozen trunk, as in the
    paper checkpoints. The head carries no positional
    encoding, so restricting it to a region's patches needs no RoPE surgery.

    Sequence prefix is ``[CLS, reg_0..reg_3]`` (5 tokens): DINOv3 inserts 4
    register tokens between CLS and the patch grid, and the head expects them.
    """

    def __init__(self, vlm: DINOv3Txt):
        super().__init__(vlm)
        # The head's input sequence is [CLS] + registers + patches.
        self.num_prefix_tokens = 1 + vlm.num_registers
        # [cls_proj (1024) | mean_patch_proj (1024)] — text is 2048-d to match.
        self._embed_dim = vlm.model.model_config.embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.visual_model

    @property
    def lora_target_modules(self) -> list[str]:
        # DINOv3.txt attention is a FUSED qkv + a proj (not q/k/v/out_proj).
        return ["qkv", "proj"]

    @property
    def lora_block_container(self) -> str:
        # facebookresearch/dinov3 backbone blocks live under backbone.blocks.
        return "backbone.blocks"

    @property
    def lora_attn_attr(self) -> str:
        return "attn"

    @property
    def vision_tower_attr(self) -> str:
        return "visual_model"

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vlm.model.encode_image(pixel_values, normalize=False)

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Frozen-backbone tokens ``(B, 5+N, D)`` — the pooling head's input."""
        return self.vlm.backbone_tokens_grad(pixel_values)

    @property
    def text_tower_trainable(self) -> bool:
        return any(p.requires_grad for p in self.vlm.model.text_model.parameters())

    def text_features(self, texts: list[str]) -> torch.Tensor:
        tokens = self.vlm.tokenize_text(list(texts), warn=False)
        return self.vlm.model.encode_text(tokens, normalize=False)

    @torch.no_grad()
    def frozen_text_features(self, texts: list[str], *, warn: bool = False) -> torch.Tensor:
        tokens = self.vlm.tokenize_text(list(texts), warn=warn)
        return self.vlm.model.encode_text(tokens, normalize=False)

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        feats = []
        for i in range(0, len(prompts), 256):
            tokens = self.vlm.tokenize_text(prompts[i : i + 256], warn=False)
            feats.append(self.vlm.model.encode_text(tokens, normalize=False))
        return torch.cat(feats, dim=0)


class AlphaCLIPFinetuneAdapter(FinetuneAdapter):
    """Eval adapter for Alpha-CLIP — whole-image encoding with an all-foreground alpha.

    Alpha-CLIP's visual tower is the OpenAI-CLIP transformer plus a parallel
    ``conv1_alpha`` patch-embed, so it is **not** an HF ``CLIPVisionModel`` and the
    CLS-over-region pooling contract (:class:`CLSPoolFinetuneAdapter`) does not
    apply. This adapter implements only the batched image/text encoders the
    task-based eval needs; the region-pooling methods stay at their fail-fast
    ``NotImplementedError`` defaults. Alpha-CLIP's native region path is
    :meth:`AlphaCLIP.encode_region_with_mask` (soft mask, not patch bags).

    ``image_features`` feeds an all-foreground alpha, so Alpha-CLIP scores like a
    GRIT-finetuned CLIP and lines up with ``clip_large_336`` for classification.
    """

    def __init__(self, vlm: AlphaCLIP):
        super().__init__(vlm)
        self._embed_dim = vlm.embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def lora_target_modules(self) -> list[str]:
        # Alpha-CLIP's attention is the OpenAI-CLIP fused-qkv block; LoRA is not
        # wired for this backbone (eval-only), so this is unused.
        return ["in_proj", "out_proj"]

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.visual

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        alpha = self.vlm.whole_image_alpha(pixel_values)
        return self.vlm.model.encode_image(pixel_values, alpha)  # (B, D), un-normalized

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        feats = []
        for i in range(0, len(prompts), 256):
            tokens = self.vlm.tokenize_text(prompts[i : i + 256])
            feats.append(self.vlm.model.encode_text(tokens))
        return torch.cat(feats, dim=0)


class EVA02CLIPFinetuneAdapter(FinetuneAdapter):
    """Eval adapter for frozen EVA02-CLIP — global image/text encoders only.

    Same position as :class:`AlphaCLIPFinetuneAdapter`: the visual tower is a timm ``Eva`` trunk,
    not an HF ``CLIPVisionModel``, so the CLS-over-region pooling contract
    (:class:`CLSPoolFinetuneAdapter`) does not apply to it unmodified. Only the
    batched encoders the CROP readout needs are implemented; the region-pooling
    methods stay at their fail-fast defaults.

    That is deliberate rather than unfinished. The region-pooled EVA02-B/16
    rows (frozen baseline and SEAR-EVA-CLIP) use :class:`models.eva_clip.EvaClip`
    and :class:`EvaClipFinetuneAdapter`; this wrapper serves only the crop
    readout, so the two pooling definitions never share a column.
    """

    def __init__(self, vlm: "EVA02CLIP"):
        super().__init__(vlm)
        self._embed_dim = vlm.embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def lora_target_modules(self) -> list[str]:
        # EVA02 blocks carry q/k/v projections (subln) and a fused `proj`. LoRA
        # is not wired for this backbone (eval-only), so this is unused.
        return ["q_proj", "k_proj", "v_proj", "proj"]

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.visual

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vlm.image_features(pixel_values)  # (B, D), un-normalized

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        feats = []
        for i in range(0, len(prompts), 256):
            feats.append(self.vlm.text_features(list(prompts[i : i + 256])))
        return torch.cat(feats, dim=0)


class EvaClipFinetuneAdapter(CLSPoolFinetuneAdapter):
    """Finetune adapter for EVA02-CLIP (``open_clip`` / ``timm``'s ``Eva`` trunk).

    Same "last block = the pooling head" situation as CLIP (CLS-token pooling
    via full self-attention in every block, no separate MAP-head module) — see
    :class:`CLSPoolFinetuneAdapter` and :class:`~models.eva_clip.EvaClip` for
    the shared design. Differs from :class:`CLIPFinetuneAdapter` only in the
    attention internals (RoPE + sub-LN, separate ``q_proj``/``k_proj``/``v_proj``
    instead of nested ``self_attn.{q,k,v,out}_proj}``) reproduced in
    ``EvaClip.pool_cls_over_region_grad``.
    """

    num_prefix_tokens = 1

    def __init__(self, vlm: EvaClip):
        super().__init__(vlm)
        self._embed_dim = vlm.model.visual.trunk.head.out_features

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model.visual

    @property
    def lora_target_modules(self) -> list[str]:
        # EVA02's attention has SEPARATE q/k/v projections (not fused, unlike
        # DINOv3.txt's `qkv`; not HF CLIP's nested `self_attn.*_proj`).
        return ["q_proj", "k_proj", "v_proj", "proj"]

    @property
    def lora_block_container(self) -> str:
        # vision_tower_attr="visual" -> open_clip's TimmModel; the real
        # timm.models.eva.Eva trunk (and its 12 ViT-B blocks) lives at
        # visual.trunk.
        return "trunk.blocks"

    @property
    def lora_attn_attr(self) -> str:
        return "attn"

    @property
    def vision_tower_attr(self) -> str:
        return "visual"

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vlm.model.encode_image(pixel_values, normalize=False)

    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Hidden states **entering the last block**: ``(B, 1+N, D)``, CLS at 0."""
        return self.vlm.trunk_tokens_grad(pixel_values)

    def pool_regions_from_tokens(
        self,
        patch_tokens: torch.Tensor,
        region_indices_pad: torch.Tensor,
        region_mask: torch.Tensor,
        region_image_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Same as :meth:`CLSPoolFinetuneAdapter.pool_regions_from_tokens`, but
        also threads the gather indices through to
        ``pool_cls_over_region_grad`` as ``patch_indices`` — RoPE is
        position-dependent, so rotating a region's patches needs their
        original grid positions, unlike CLIP/DINOv3.txt's index-free pooling.
        """
        per_region = patch_tokens[region_image_idx]        # (R, P+N, D)
        prefix, patches = self._split_prefix(per_region)   # (R, P, D), (R, N, D)
        safe_idx = region_indices_pad.clamp(min=0)
        gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
        gathered = torch.gather(patches, dim=1, index=gather_idx)  # (R, K_max, D)
        return self.vlm.pool_cls_over_region_grad(
            prefix, gathered, key_padding_mask=~region_mask, patch_indices=safe_idx,
        )

    @property
    def text_tower_trainable(self) -> bool:
        return any(p.requires_grad for p in self.vlm.model.text.parameters())

    def text_features(self, texts: list[str]) -> torch.Tensor:
        tokens = self.vlm.tokenize_text(list(texts), warn=False)
        return self.vlm.model.encode_text(tokens, normalize=False)

    @torch.no_grad()
    def frozen_text_features(self, texts: list[str], *, warn: bool = False) -> torch.Tensor:
        tokens = self.vlm.tokenize_text(list(texts), warn=warn)
        return self.vlm.model.encode_text(tokens, normalize=False)

    @torch.no_grad()
    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        feats = []
        for i in range(0, len(prompts), 256):
            tokens = self.vlm.tokenize_text(prompts[i : i + 256], warn=False)
            feats.append(self.vlm.model.encode_text(tokens, normalize=False))
        return torch.cat(feats, dim=0)


def build_finetune_adapter(vlm: BaseVLM) -> FinetuneAdapter:
    """Factory: pick the right adapter for ``vlm``.

    Three region-pooling paths, all "frozen encoder + trained pooler":

    * SigLIP2 — pools through its attention-pooling (MAP) head.
    * CLIP — has no MAP head; its final vision block, run with keys restricted
      to the region's patches, *is* one, with the image's CLS token as the query
      (see :class:`CLSPoolFinetuneAdapter`).
    * DINOv3.txt — pools through the dinotxt vision head, restricted to the
      region's patches.
    """
    if isinstance(vlm, SigLIP2):
        return SigLIP2FinetuneAdapter(vlm)
    if isinstance(vlm, AlphaCLIP):
        return AlphaCLIPFinetuneAdapter(vlm)
    if isinstance(vlm, EVA02CLIP):
        return EVA02CLIPFinetuneAdapter(vlm)
    if isinstance(vlm, EvaClip):
        return EvaClipFinetuneAdapter(vlm)
    if isinstance(vlm, CLIP):
        return CLIPFinetuneAdapter(vlm)
    if isinstance(vlm, DINOv3Txt):
        return DINOv3TxtFinetuneAdapter(vlm)
    raise NotImplementedError(
        f"No FinetuneAdapter for backbone {type(vlm).__name__}. "
        "Add one in models/finetune_adapter.py."
    )
