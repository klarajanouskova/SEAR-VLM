"""DINOv3.txt backbone wrapper — DINOv3 with text alignment (DINOv3 Meets Text)."""

import copy
import logging

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.base_vlm import BaseVLM

_log = logging.getLogger(__name__)


class DINOv3Txt(BaseVLM):
    """
    Wraps the DINOv3.txt model: DINOv3 with CLIP-style text alignment,
    following the same "DINOv2 Meets Text" framework applied to DINOv3.

    Architecture mirrors DinoTxt but uses a DINOv3 ViT-L/16 vision backbone
    (RoPE embeddings, 4 register tokens, patch_size=16) instead of DINOv2's
    ViT-L/14.  The embedding structure is identical:

        embedding = [global_cls_projected (1024) | mean_patch_projected (1024)]

    Both image and text embeddings are 2048-dim.  Patch-level text comparison:
        ``encode_text(text)[1024:]``

    Loaded via PyTorch Hub from ``facebookresearch/dinov3``.  Unlike DINOv2.txt,
    the hub entry point returns a **tuple** ``(model, tokenizer)`` directly, so
    no sys.path manipulation is needed.

    CAPACITY LADDER (``pool_layers > 1``) — NOT IMPLEMENTED, and why
    ----------------------------------------------------------------
    The ladder clones the last N trunk blocks into a region-only tail. Note how it
    works, because the naming misleads: the cloned *pre-pool* blocks run on the
    FULL image sequence (all patches, once per image). Only the LAST block — the
    pooler — restricts its keys/values to a region's patches. So "pool_layers=N"
    means "N trailing layers are tunable", NOT "N layers see only the region".

    That distinction matters here. It is tempting to say RoPE forbids the ladder on
    DINOv3 — it does not. A cloned RoPE block would be a *pre-pool* block, so it
    sees the complete patch grid its sin/cos was built for, and the alignment is
    identical to the original forward. There is no subset to re-index.

    What is actually missing is plumbing, in three places:

      1. ``clone_pooling_head`` copies a SINGLE block. It must build an
         ``nn.ModuleList`` (cf. :meth:`CLIP.clone_pooling_head`). The tail grows
         backwards: head.blocks[-1] (pooler) <- head.blocks[0] <- backbone.blocks[-1]
         <- ...
      2. ``apply_pre_pool_blocks`` must pass ``rope`` to cloned BACKBONE blocks and
         NOT to head blocks. Upstream does
         ``rope = backbone.rope_embed(H, W); x = blk(x, rope)``, while
         ``VisionHead.forward`` calls ``block(x)`` with no rope at all (there is a
         FIXME upstream saying RoPE is unused in the head). This asymmetry is
         precisely why pooling a region SUBSET works on DINOv3 in the first place.
      3. ``backbone_tokens_grad`` must stop the trunk N blocks short, not always one.

    TWO TRAPS if someone implements it:
      * Calling a backbone block WITHOUT rope does not raise — it silently drops
         position information. That is the failure mode to guard against.
      * ``n=2`` (both dinotxt head blocks) needs none of the rope work at all: the
         head is positionless, so it would work as soon as (1) and (3) are done.
         Only ``n>=3`` reaches the backbone and needs (2).

    Not done because capacity is the weakest effect measured (+1.8 mean for 4x the
    head on SigLIP2, with per-benchmark deltas at or under the noise floor), so the
    RoPE-threading risk is not worth it yet.

    DINOv3 backbone weights are gated (Meta request form); the dinotxt head and
    text encoder weights are publicly downloadable.  Pass explicit ``weights``
    and ``backbone_weights`` URLs/paths via ``hub_kwargs`` if the defaults fail:

        DINOv3Txt(hub_kwargs=dict(
            backbone_weights="<URL_OR_PATH>",
            weights="<URL_OR_PATH>",
        ))
    """

    HUB_REPO = "facebookresearch/dinov3"
    DEFAULT_HUB_MODEL = "dinov3_vitl16_dinotxt_tet1280d20h24l"

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        hub_model: str = DEFAULT_HUB_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
        hub_kwargs: dict | None = None,
        torch_dtype=None,
    ):
        self.device = torch.device(device)
        self.hub_model = hub_model

        # ``cache_dir`` is deliberately IGNORED here, and that is not an oversight.
        #
        # It used to be forwarded to ``torch.hub.set_dir``. But the DINOv3 backbone
        # weights are GATED: they are already sitting in the default hub cache
        # (~/.cache/torch/hub/checkpoints) because someone accepted Meta's terms and
        # downloaded them once. Pointing the hub cache anywhere else makes torch.hub
        # find nothing, try to re-download, and die on `HTTP 403: Forbidden`.
        #
        # That is a live trap rather than a hypothetical: ``load_model`` defaults
        # ``cache_dir`` to ``cfg.path.ckpt`` whenever ``models.cache_dir`` is unset,
        # so every finetune config would have hit it at startup.
        #
        # ``cache_dir`` is an HF-hub concept; this is not an HF model. To relocate
        # torch.hub's cache, set the TORCH_HOME environment variable (and move the
        # gated checkpoints there yourself).
        if cache_dir is not None:
            _log.info(
                "DINOv3Txt: ignoring cache_dir=%r — the gated DINOv3 weights live in "
                "the default torch.hub cache and redirecting it forces a 403 "
                "re-download. Use TORCH_HOME to relocate the hub cache.",
                cache_dir,
            )

        # hub.load returns (model, tokenizer) for dinotxt entry points.
        loaded = torch.hub.load(
            self.HUB_REPO,
            hub_model,
            trust_repo=True,
            **(hub_kwargs or {}),
        )
        self.model, self._tokenizer = loaded
        self.model = self.model.to(self.device).eval()
        # torch.hub has no torch_dtype argument, so the cast happens after load.
        # ``load_model`` forwards torch_dtype to every backbone (the finetune entry
        # point preloads in bf16 on CPU), so it must be honoured, not rejected.
        if torch_dtype is not None:
            self.model = self.model.to(dtype=torch_dtype)

        # Standard ImageNet eval preprocessing.
        self._transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=self._IMAGENET_MEAN, std=self._IMAGENET_STD),
        ])

        # DINOv3 ViT-L/16: patch_size=16, trained at 224×224.
        self._patch_size = 16
        self._image_size = 224

        # Cached global embedding (first 1024 dims) for encode_region.
        self._last_global: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        """Preprocess a PIL image to a (1, 3, 224, 224) tensor on self.device."""
        return self._transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    # ------------------------------------------------------------------
    # BaseVLM interface
    # ------------------------------------------------------------------

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def image_size(self) -> int:
        return self._image_size

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Return L2-normalised global image embedding, shape (2048,).

        The 2048-dim vector encodes both global (first 1024) and pooled-patch
        (second 1024) information.
        """
        pixel_values = self._to_tensor(image)
        with torch.no_grad():
            features = self.model.encode_image(pixel_values, normalize=True)
        return features.squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """
        Return L2-normalised text embedding, shape (2048,).

        Structured to align with both image-level and patch-level features:
          - ``encode_text(text)[:1024]``  — aligned to the global CLS token
          - ``encode_text(text)[1024:]``  — aligned to per-patch features
        """
        tokens = self._tokenizer.tokenize(text).to(self.device)  # (1, 77)
        with torch.no_grad():
            features = self.model.encode_text(tokens, normalize=True)
        return features.squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return post-head patch token embeddings, shape (num_patches, 1024).

        Calls ``model.encode_image_with_patch_tokens`` which returns three tensors:
            ``(full_embedding (2048), patch_tokens (N, 1024), backbone_patch_tokens (N, D))``

        The full_embedding's first 1024 dims (global part) are cached for use by
        ``encode_region``.

        Note: These 1024-dim patch embeddings occupy the *second half* of the
        joint embedding space.  For pixel-level text comparison use:
            ``encode_text(text)[1024:]``
        """
        pixel_values = self._to_tensor(image)
        with torch.no_grad():
            full_emb, patch_tokens, _ = self.model.encode_image_with_patch_tokens(
                pixel_values, normalize=False
            )
        # Cache the global (cls) half of the image embedding for encode_region.
        self._last_global = full_emb.squeeze(0)[:1024].detach()
        return patch_tokens.squeeze(0)  # (num_patches, 1024)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Build a 2048-dim region embedding: ``[global_cls (1024) | region_mean (1024)]``.

        The global part reuses the first 1024 dims of the full image embedding from
        the last ``get_patch_tokens`` call.  The local part is the mean of the
        selected post-head patch embeddings.  This mirrors the structure of
        ``encode_image`` and is directly comparable to ``encode_text`` via
        dot-product / ``similarity``.

        Args:
            patch_tokens: (num_patches, 1024) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (2048,).
        """
        region_part = patch_tokens[indices].mean(dim=0)  # (1024,)
        if self._last_global is not None:
            global_part = self._last_global
        else:
            global_part = torch.zeros_like(region_part)
        embedding = torch.cat([global_part, region_part])  # (2048,)
        return F.normalize(embedding, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        DINOv3.txt calibrated score: logit_scale * dot.

        Same training objective as CLIP: a scaled dot-product over L2-normalised
        embeddings intended for softmax over a set of candidates.
        """
        dot = (a @ b).clamp(-1, 1)
        logit_scale = self.model.logit_scale.exp()
        return (logit_scale * dot).item()

    # ------------------------------------------------------------------
    # Region pooling — the dinotxt vision head as a region pooler
    # ------------------------------------------------------------------

    @property
    def num_registers(self) -> int:
        """Register (storage) tokens between CLS and the patch grid — 4 for DINOv3."""
        return self.model.visual_model.num_register_tokens

    def image_normalization(self) -> tuple[list[float], list[float]]:
        """``(mean, std)`` for pixel normalisation.

        DINOv3.txt ships torchvision transforms rather than an HF image
        processor, so callers that need the raw stats (e.g. to build a
        box-alignment-preserving *square resize* instead of this class's default
        ``Resize(256) + CenterCrop(224)``, which would crop the frame and shift
        every ground-truth box) cannot read them off ``self.processor``.
        """
        return list(self._IMAGENET_MEAN), list(self._IMAGENET_STD)

    def clone_pooling_head(self, n_layers: int = 1) -> nn.Module:
        """Deep-copy the pooling head into a standalone, trainable module.

        ``n_layers > 1`` (the capacity ladder) is not wired for DINOv3.txt: its
        tail would have to grow into the RoPE-carrying backbone blocks, which
        cannot be run on a token subset without re-indexing the rotary embeddings
        — unlike SigLIP2/CLIP, whose trailing blocks are plain self-attention.
        Fail loudly rather than silently train a different depth than asked for.

        Only the **last** head block is cloned, plus the final LayerNorm and the
        projection. The dinotxt head is 2 self-attention blocks, and training both
        would mean pooling through TWO attention layers where SigLIP2 (one MAP
        head) and CLIP (one final block) pool through one — ~25.3M trainable
        params against their ~13M, and a structurally different readout. So
        ``head.blocks[0]`` is treated as the last layer of the frozen trunk (see
        :meth:`backbone_tokens_grad`) and only ``head.blocks[-1]`` is the pooler.

        That also makes DINOv3 exactly parallel to CLIP: context accumulates in
        frozen layers, then a single masked attention layer pools the region.

        The ORIGINAL blocks stay frozen and keep producing the global embedding,
        so zero-shot performance is preserved exactly with no anchor loss.
        """
        if int(n_layers) != 1:
            raise NotImplementedError(
                f"DINOv3Txt supports pool_layers=1 only (got {n_layers}). This is an "
                "IMPLEMENTATION GAP, not an architectural limit — see the module "
                "docstring section 'CAPACITY LADDER (pool_layers > 1) — NOT IMPLEMENTED' "
                "for exactly what is missing and the two traps to avoid. Use SigLIP2 or "
                "CLIP for the capacity ladder today."
            )
        head = self.model.visual_model.head
        return nn.ModuleDict({
            "block": copy.deepcopy(head.blocks[-1]),
            "ln_final": copy.deepcopy(head.ln_final),
            "proj": copy.deepcopy(head.linear_projection),
        })

    def pooling_head(self) -> nn.Module:
        """The trainable tail of the dinotxt pooling head: its last attention
        block, final LayerNorm and linear projection.

        The dinotxt head is two ``SelfAttentionBlock``s (SwiGLU FFN) applied to the
        whole ``[CLS, reg_0..reg_3, patch_0..patch_N]`` sequence. Only the last one
        is the pooler: ``head.blocks[0]`` belongs to the frozen trunk and is applied
        to the full, unmasked sequence by :meth:`backbone_tokens_grad`, exactly as
        in the pretrained model. Region pooling therefore runs a single masked
        attention block, like SigLIP2's MAP head and CLIP's final block.

        This is the module ``pool_head`` training unfreezes, so it must not include
        ``head.blocks[0]``: the SEAR-DINOv3 checkpoints were trained with that
        block frozen. The head carries no positional encoding, so running it on a
        subset of patch tokens needs no RoPE re-indexing.
        """
        head = self.model.visual_model.head
        return nn.ModuleList([head.blocks[-1], head.ln_final, head.linear_projection])

    def logit_calibration(self) -> tuple[float, float | None]:
        """DINOv3.txt has a logit_scale (stored as log) and no logit_bias."""
        return self.model.logit_scale.exp().item(), None

    @staticmethod
    def _head_block_masked(block: nn.Module, x: torch.Tensor, keep: torch.Tensor):
        """One head ``SelfAttentionBlock`` with a key-padding mask.

        Inlines the block's *non-stochastic* reference path

            x_attn = x + ls1(attn(norm1(x)))
            x_ffn  = x_attn + ls2(mlp(norm2(x_attn)))

        (``dinov3/layers/block.py::SelfAttentionBlock._forward``) because the
        upstream attention hard-asserts ``attn_bias is None`` and so cannot mask
        padded keys — and regions have variable patch counts, which forces
        padding. The stochastic-depth branch is deliberately not reproduced: the
        ``pool_head`` recipe runs the backbone in eval mode (as it does for
        SigLIP2), where upstream takes this same deterministic path.

        ``rope`` is always None here — the head has no positional encoding.

        Args:
            keep: ``(R, S)`` bool, ``True`` at positions that participate.
        """
        attn = block.attn
        r, s, _ = x.shape
        c = attn.qkv.in_features
        heads = attn.num_heads
        head_dim = c // heads

        h = block.norm1(x)
        qkv = attn.qkv(h).reshape(r, s, 3, heads, head_dim)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (R, H, S, hd)
        # SDPA bool mask: True = attend. Broadcast the key mask over query rows.
        # Padded *query* rows still see the (always-valid) CLS key, so no row is
        # fully masked and no NaN can appear; their outputs are discarded anyway.
        attn_mask = keep[:, None, None, :]  # (R, 1, 1, S)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).reshape(r, s, c)
        o = attn.proj_drop(attn.proj(o))

        x_attn = x + block.ls1(o)
        return x_attn + block.ls2(block.mlp(block.norm2(x_attn)))

    def apply_pre_pool_blocks(
        self, tokens: torch.Tensor, n_layers: int, head: nn.Module | None = None
    ) -> torch.Tensor:
        """No-op: DINOv3.txt supports pool_layers=1 only.

        Present so the shared CLS-pool adapter can call it unconditionally. Depth
        > 1 is rejected in :meth:`clone_pooling_head` — see there for why (an
        implementation gap, plus a RoPE-plumbing step that would otherwise fail
        SILENTLY by dropping position information). The guard is repeated here so
        that enabling the ladder in one place without the other cannot go unnoticed.
        """
        if int(n_layers) != 1:
            raise NotImplementedError(
                f"DINOv3Txt supports pool_layers=1 only (got {n_layers})."
            )
        return tokens

    def pool_cls_over_region_grad(
        self,
        prefix_tokens: torch.Tensor,
        token_sets: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        head: nn.Module | None = None,
    ) -> torch.Tensor:
        """Region pooling through the dinotxt head's LAST block (gradable). ``(R, 2048)``.

        ``head`` is a :meth:`clone_pooling_head` bundle; ``None`` uses the
        backbone's own (frozen, global) modules.

        Only ONE attention block runs here — ``head.blocks[0]`` has already been
        applied to the full sequence by :meth:`backbone_tokens_grad` and is part
        of the frozen trunk, so the pooler is a single masked attention layer,
        matching SigLIP2's MAP head and CLIP's final block.

        Runs that block on the *restricted* sequence
        ``[CLS, reg_0..reg_3, region_patches]`` and reads out the same two halves
        the model's own global embedding uses:

            region_emb = [ head_out[CLS] | mean(head_out[region patches]) ]

        so both halves become region-specific. (The stock
        :meth:`encode_region` reuses the *whole-image* CLS for the first half,
        which is not a region readout at all — it is the same 1024 dims for every
        box in the image.)

        Restricted to the full patch grid this reproduces ``VisionTower.forward``
        exactly, so pooling over all patches equals ``encode_image`` and the
        untuned model scores its true zero-shot baseline at step 0.

        Args:
            prefix_tokens: ``(R, 1+R_reg, D)`` backbone CLS + register tokens.
            token_sets: ``(R, K_max, D)`` the region's backbone patch tokens, padded.
            key_padding_mask: ``(R, K_max)`` bool, ``True`` at padding positions.

        Returns:
            ``(R, 2048)`` region embeddings, **not** L2-normalised.
        """
        if head is None:
            _h = self.model.visual_model.head
            block, ln_final, linear_projection = _h.blocks[-1], _h.ln_final, _h.linear_projection
        else:
            block, ln_final, linear_projection = head["block"], head["ln_final"], head["proj"]
        r, k, _ = token_sets.shape
        p = prefix_tokens.shape[1]

        seq = torch.cat([prefix_tokens, token_sets], dim=1)  # (R, P+K, D)
        if key_padding_mask is not None:
            valid = ~key_padding_mask  # True = real patch
        else:
            valid = torch.ones(
                (r, k), dtype=torch.bool, device=token_sets.device
            )
        prefix_keep = torch.ones((r, p), dtype=torch.bool, device=seq.device)
        keep = torch.cat([prefix_keep, valid], dim=1)  # (R, P+K)

        # GRADIENT-CHECKPOINT the head block. Unlike CLIP — whose pooler computes
        # only the CLS query row, so its tensors are (R, S, D) — this block runs
        # FULL self-attention over the restricted sequence, because the dinotxt
        # embedding is [cls | mean(patch)] and the patch half needs the block's
        # patch outputs. Its qkv projection alone is (R, S, 3D): at R=4608,
        # S=581, D=1024 that is ~16 GiB, with a SwiGLU hidden of similar size on
        # top. Storing those for backward OOM'd a 143GB H200 where CLIP and
        # SigLIP2 sat comfortably at the same batch.
        #
        # Recomputing one block is cheap next to the frozen 24-layer trunk, and it
        # is what lets all three runs share a batch size — which they must, since
        # batch size is the in-batch negative pool.
        #
        # use_reentrant=False: the inputs are frozen-trunk activations that do not
        # require grad (only the head's params do), which the reentrant version
        # cannot handle.
        if torch.is_grad_enabled() and any(p_.requires_grad for p_ in block.parameters()):
            seq = torch.utils.checkpoint.checkpoint(
                self._head_block_masked, block, seq, keep, use_reentrant=False
            )
        else:
            seq = self._head_block_masked(block, seq, keep)
        seq = ln_final(seq)
        seq = linear_projection(seq)  # (R, P+K, 1024)

        cls_part = seq[:, 0]                      # (R, 1024)
        patch_part = seq[:, p:]                   # (R, K, 1024)
        # Masked mean over the region's real patches only — padding must not dilute.
        w = valid.unsqueeze(-1).to(patch_part.dtype)
        patch_mean = (patch_part * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return torch.cat([cls_part, patch_mean], dim=-1)  # (R, 2048)

    def backbone_tokens_grad(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Grad-enabled frozen-trunk tokens ``(B, 1+R_reg+N, D)``, CLS at 0.

        The trunk is the DINOv3 backbone **plus all but the last head block**.
        The dinotxt head has 2 self-attention blocks; only the last is the pooler
        (see :meth:`clone_pooling_head`), so the earlier one is applied here, to
        the full unmasked sequence, exactly as the pretrained model does. Keeping
        it in the trunk is what makes one pooling layer — and ~13M trainable
        params — comparable across SigLIP2 / CLIP / DINOv3.

        The sequence is assembled exactly as
        ``VisionTower.get_class_and_patch_tokens`` assembles it.
        """
        vt = self.model.visual_model
        cls_token, patch_tokens, register_tokens = vt.get_backbone_features(pixel_values)
        seq = torch.cat(
            [cls_token.unsqueeze(1), register_tokens, patch_tokens], dim=1
        )
        for block in vt.head.blocks[:-1]:
            seq = block(seq)  # unmasked, full sequence — pretrained behaviour
        return seq

    def tokenize_text(self, texts: str | list[str], *, warn: bool = True):
        """Tokenize for the dinotxt text tower, returning a device-placed batch."""
        if isinstance(texts, str):
            texts = [texts]
        device = next(self.model.parameters()).device
        return self._tokenizer.tokenize(list(texts)).to(device)

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision tower (backbone + head)."""
        return self.model.visual_model

    def preprocess(self, image: Image.Image) -> dict:
        """Return preprocessed image tensor in a dict on the correct device."""
        return {"pixel_values": self._to_tensor(image)}
