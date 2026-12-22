"""EVA02-CLIP backbone wrapper (via ``open_clip`` / ``timm``'s ``Eva`` trunk).

Two wrappers load the same EVA02-CLIP weights: this one (:class:`EvaClip`,
backbone alias ``eva02_clip_base_16_224``) provides region [CLS] pooling and the
finetuning adapters, and :mod:`models.eva02clip` (``EVA02CLIP``, alias
``eva02_b16``) provides only the ``crop`` readout. The checkpoints and aliases of
both are defined in :mod:`models.eva02_checkpoints`, which also explains why the
two share one result label.
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from models.base_vlm import BaseVLM
from models.eva02_checkpoints import EVA02_CHECKPOINTS

_log = logging.getLogger(__name__)


class EvaClip(BaseVLM):
    """
    Wraps EVA02-CLIP, loaded through ``open_clip`` (whose vision tower is
    ``timm.models.eva.Eva`` — NOT an HF model, so this follows
    :class:`~models.dinov3txt.DINOv3Txt`'s non-HF-processor pattern).

    EVA02-CLIP uses CLS-token pooling (``trunk.global_pool == "token"``): the
    global embedding is the CLS token after ALL vision blocks' full
    self-attention, then a final LayerNorm (``trunk.norm``) and a linear
    projection (``trunk.head``). There is no separate attention-pooling module
    outside the transformer blocks — the same structural situation as CLIP
    (see :class:`~models.clip.CLIP`) — so region pooling reuses CLIP's
    analogy: the LAST vision block IS the pooling head
    (see :meth:`pooling_head`).

    Unlike CLIP, ``EvaAttention`` uses separate ``q_proj``/``k_proj``/``v_proj``
    (not fused, not HF's ``self_attn.{q,k,v,out}_proj}``), a post-attention
    "sub-LN" (``attn.norm``) before the output ``proj``, RoPE applied to Q/K
    (patch positions only — the CLS/prefix row is never rotated), and a SwiGLU
    MLP. :meth:`pool_cls_over_region_grad` reproduces
    ``timm.models.eva.EvaBlock``/``EvaAttention``'s forward bit-exact for a
    CLS-query restricted to a region's patches.
    """

    #: (open_clip model name, pretrained tag). ViT-B/16 @ 224px.
    EVA02_BASE_16_224 = EVA02_CHECKPOINTS["b16"]
    #: (open_clip model name, pretrained tag). ViT-L/14 @ 336px.
    EVA02_LARGE_14_336 = EVA02_CHECKPOINTS["l14_336"]
    DEFAULT_MODEL = EVA02_BASE_16_224

    #: EVA02-CLIP's preprocessing matches OpenAI CLIP's normalisation stats.
    _OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    _OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        model_id: tuple[str, str] = DEFAULT_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
        torch_dtype=None,
    ):
        import open_clip

        self.device = torch.device(device)
        self.model_id = model_id
        model_name, pretrained_tag = model_id

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained_tag, cache_dir=cache_dir,
        )
        self.model = model.to(self.device).eval()
        # open_clip has no torch_dtype= at load time; cast after, like DINOv3Txt.
        if torch_dtype is not None:
            self.model = self.model.to(dtype=torch_dtype)
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self._preprocess = preprocess

        trunk = self.model.visual.trunk
        self._patch_size = trunk.patch_embed.patch_size[0]
        self._image_size = trunk.patch_embed.img_size[0]
        self._text_max_length = getattr(self._tokenizer, "context_length", 77)

        if trunk.global_pool != "token" or trunk.num_prefix_tokens != 1:
            raise NotImplementedError(
                f"EvaClip only supports CLS-token pooling with a single prefix "
                f"token (got global_pool={trunk.global_pool!r}, "
                f"num_prefix_tokens={trunk.num_prefix_tokens!r}); "
                "pool_cls_over_region_grad assumes this layout."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)

    def trunk_tokens_grad(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Grad-enabled hidden states **entering the last vision block**,
        ``(B, 1+N, D)``, CLS at index 0.

        Reproduces ``Eva.forward_features`` up to (not including) the last
        block: ``patch_embed`` -> concat CLS -> add the learned absolute
        position embedding -> ``pos_drop`` -> ``norm_pre`` -> ``blocks[:-1]``.
        The absolute position embedding is added ONCE here (baked into the
        residual stream); only RoPE needs re-deriving per block, which is why
        :meth:`pool_cls_over_region_grad` fetches its own ``rope`` table
        instead of caching one from this call.
        """
        trunk = self.model.visual.trunk
        x = trunk.patch_embed(pixel_values)
        x, rope = trunk._pos_embed(x)
        x = trunk.norm_pre(x)
        for blk in trunk.blocks[:-1]:
            x = blk(x, rope=rope)
        return x  # (B, 1+N, D)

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
        """Return L2-normalised global image embedding, shape (embed_dim,)."""
        pixel_values = self._to_tensor(image)
        with torch.no_grad():
            feats = self.model.encode_image(pixel_values, normalize=True)
        return feats.squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """Return L2-normalised text embedding, shape (embed_dim,)."""
        inputs = self.tokenize_text(text, warn=False)
        with torch.no_grad():
            feats = self.model.encode_text(inputs, normalize=True)
        return feats.squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return per-patch token embeddings (no CLS), POST full encoder + final
        LayerNorm — i.e. ``trunk.forward_features``'s output, patches only.

        These are pre-projection (hidden_dim=768 space) and NOT
        text-comparable. Use ``encode_region`` for a text-comparable region
        embedding. (This is the simple, inference-only path — mirroring
        ``CLIP.get_patch_tokens`` — not the exact gradable region-attention
        pooling the finetune adapter uses; see
        :meth:`EvaClipFinetuneAdapter.patch_tokens`/``pool_cls_over_region_grad``
        for that.)
        """
        pixel_values = self._to_tensor(image)
        with torch.no_grad():
            hidden = self.model.visual.trunk.forward_features(pixel_values)
        return hidden.squeeze(0)[1:]  # (N, D), no CLS

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Project each selected (post-norm) patch token through ``trunk.head``,
        then mean — matching ``CLIP.encode_region``'s "project-then-average"
        pattern (``trunk.norm`` is already baked into ``patch_tokens`` from
        ``get_patch_tokens``, so only the final linear projection remains).

        Args:
            patch_tokens: (num_patches, 768) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (embed_dim,).
        """
        with torch.no_grad():
            projected = self.model.visual.trunk.head(patch_tokens[indices])
            region = projected.mean(dim=0)
        return F.normalize(region, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """EVA02-CLIP calibrated score: ``logit_scale * dot`` (no bias)."""
        dot = (a @ b).clamp(-1, 1)
        logit_scale = self.model.logit_scale.exp()
        return (logit_scale * dot).item()

    # ------------------------------------------------------------------
    # Region pooling — the last block reinterpreted as a MAP head
    # ------------------------------------------------------------------

    def pooling_head(self) -> nn.Module:
        """The modules that constitute EVA02-CLIP's *pooling head*: the last
        vision block, the final LayerNorm, and the linear projection — the
        same analogy as ``CLIP.pooling_head`` (see its docstring)."""
        trunk = self.model.visual.trunk
        return nn.ModuleList([trunk.blocks[-1], trunk.norm, trunk.head])

    def apply_pre_pool_blocks(
        self, tokens: torch.Tensor, n_layers: int, head: nn.Module | None = None
    ) -> torch.Tensor:
        """No-op for the single-block pooling head (``pool_layers=1``).

        The shared CLS-pool adapter calls this unconditionally. Deeper pooling
        tails and cloned region heads are not implemented for EVA02-CLIP.
        """
        if int(n_layers) != 1 or head is not None:
            raise NotImplementedError(
                f"EvaClip supports pool_layers=1 without a cloned head (got {n_layers})."
            )
        return tokens

    def clone_pooling_head(self, n_layers: int = 1) -> nn.Module:
        """Not supported: EVA02-CLIP checkpoints train the head in place."""
        raise NotImplementedError(
            "EvaClip does not support the dual-pool-head recipes."
        )

    def logit_calibration(self) -> tuple[float, float | None]:
        """EVA02-CLIP has a logit_scale (stored as log) and no logit_bias."""
        return self.model.logit_scale.exp().item(), None

    def pool_cls_over_region_grad(
        self,
        prefix_tokens: torch.Tensor,
        token_sets: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        patch_indices: torch.Tensor | None = None,
        head: nn.Module | None = None,
    ) -> torch.Tensor:
        """CLS-query attention pooling over per-region patch bags (gradable).

        Bit-exact reproduction of ``timm.models.eva.EvaBlock.forward`` ->
        ``EvaAttention.forward`` for the LAST block, with the query restricted
        to the CLS row and keys/values restricted to
        ``[CLS] + the region's patch tokens`` — the RoPE-aware twin of
        ``CLIP.pool_cls_over_region_grad`` (see its docstring for why this is
        exact, not an approximation: the block's patch-token outputs are
        discarded by the readout anyway).

        RoPE is position-dependent, so rotating the region's patches requires
        each patch's OWN grid position — ``patch_indices`` (the same gather
        indices used to build ``token_sets`` from the full patch grid) slices
        the model's own rotary table in lockstep. ``patch_indices=None`` means
        ``token_sets`` already covers the full grid in its natural order (the
        "pool over every patch" call from ``global_features_from_tokens``),
        so the un-gathered table applies directly.

        Args:
            prefix_tokens: ``(R, 1, D)`` each region's source image's CLS
                token, as it enters the last block.
            token_sets: ``(R, K_max, D)`` the region's patch tokens, padded.
            key_padding_mask: ``(R, K_max)`` bool, ``True`` at padding
                positions to be ignored by the attention.
            patch_indices: ``(R, K_max)`` the patch-grid indices ``token_sets``
                was gathered from (``None`` = natural full-grid order).

        Returns:
            ``(R, embed_dim)`` region embeddings, **not** L2-normalised.
        """
        if head is not None:
            raise NotImplementedError(
                "EvaClip pools through its own last block only; a cloned region "
                "head (dual-pool-head recipes) is not supported."
            )
        trunk = self.model.visual.trunk
        block = trunk.blocks[-1]
        attn = block.attn
        if block.gamma_1 is not None:
            raise NotImplementedError(
                "EvaClip.pool_cls_over_region_grad does not handle LayerScale "
                "(block.gamma_1/gamma_2) — this checkpoint sets it, so the "
                "reproduction below (which omits it) would silently diverge "
                "from the real forward."
            )

        r, k, d = token_sets.shape
        heads, head_dim = attn.num_heads, attn.head_dim
        cls_tokens = prefix_tokens[:, 0]  # (R, D) — the query

        kv = torch.cat([prefix_tokens, token_sets], dim=1)  # (R, 1+K, D)
        if key_padding_mask is not None:
            prefix_keep = torch.zeros(
                (r, 1), dtype=key_padding_mask.dtype, device=key_padding_mask.device
            )
            kv_mask = torch.cat([prefix_keep, key_padding_mask], dim=1)  # (R, 1+K)
        else:
            kv_mask = None

        q_in = block.norm1(cls_tokens)  # (R, D)
        kv_in = block.norm1(kv)         # (R, 1+K, D)

        q = attn.q_proj(q_in).view(r, heads, head_dim)
        key = attn.k_proj(kv_in).view(r, 1 + k, heads, head_dim).transpose(1, 2)  # (R,H,1+K,hd)
        val = attn.v_proj(kv_in).view(r, 1 + k, heads, head_dim).transpose(1, 2)  # (R,H,1+K,hd)

        q = attn.q_norm(q)
        key = attn.k_norm(key)

        # RoPE: CLS (prefix) is never rotated (matches upstream's `q[:, :, :npt,
        # :]` passthrough — with a single CLS query, npt consumes the whole Q,
        # so Q needs no rotation at all here). Patch rows of K rotate using
        # each patch's OWN position, sliced from the live rotary table.
        from timm.layers import apply_rot_embed_cat

        rope_table = trunk.rope.get_embed()  # (num_patches, 2*head_dim); NOT cached — tracks device/dtype live
        if patch_indices is None:
            if k != rope_table.shape[0]:
                raise NotImplementedError(
                    "EvaClip.pool_cls_over_region_grad: patch_indices is "
                    "required unless token_sets covers the full patch grid in "
                    "natural order (got token_sets with "
                    f"{k} positions vs. {rope_table.shape[0]} in the grid)."
                )
            rope = rope_table.unsqueeze(0).expand(r, k, -1)  # (R, K, 2*hd)
        else:
            rope = rope_table[patch_indices]  # (R, K, 2*hd)
        rope = rope.unsqueeze(1)  # (R, 1, K, 2*hd) — broadcasts over heads

        half = attn.rotate_half
        key_patches = apply_rot_embed_cat(key[:, :, 1:, :], rope, half=half).type_as(val)
        key = torch.cat([key[:, :, :1, :], key_patches], dim=2)  # (R, H, 1+K, hd)

        q = q * attn.scale
        logits = torch.einsum("rhd,rhkd->rhk", q, key)  # (R, H, 1+K)
        if kv_mask is not None:
            logits = logits.masked_fill(
                kv_mask.unsqueeze(1), torch.finfo(logits.dtype).min
            )
        probs = logits.softmax(dim=-1)
        ctx = torch.einsum("rhk,rhkd->rhd", probs, val).reshape(r, heads * head_dim)

        ctx = attn.norm(ctx)   # sub-LN
        ctx = attn.proj(ctx)   # output projection

        hidden = cls_tokens + ctx                          # residual 1
        hidden = hidden + block.mlp(block.norm2(hidden))    # residual 2 (SwiGLU)

        hidden = trunk.norm(hidden)  # final LN — per-token op, CLS row only is
                                      # equivalent to running it over the full
                                      # sequence and slicing (see docstring note
                                      # in EvaClipFinetuneAdapter.patch_tokens)
        return trunk.head(hidden)    # (R, embed_dim)

    def image_normalization(self) -> tuple[list[float], list[float]]:
        """``(mean, std)`` for pixel normalisation — EVA02-CLIP ships a
        torchvision transform (no HF image processor), matching
        ``DINOv3Txt.image_normalization``'s reason for existing."""
        return list(self._OPENAI_CLIP_MEAN), list(self._OPENAI_CLIP_STD)

    def tokenize_text(self, texts: str | list[str], *, warn: bool = True):
        """Tokenize for the EVA02-CLIP text tower, returning a device-placed batch.

        ``open_clip``'s ``SimpleTokenizer`` truncates to ``context_length``
        (77) internally; ``warn`` additionally logs when truncation occurs,
        matching ``CLIP.tokenize_text``'s contract.
        """
        if isinstance(texts, str):
            texts = [texts]
        if warn:
            lengths = [
                len(self._tokenizer.encode(t)) + 2  # + SOT/EOT, mirrors open_clip's own tokenize()
                for t in texts
            ]
            over = [n for n in lengths if n > self._text_max_length]
            if over:
                _log.warning(
                    "Truncating %d/%d caption(s) over the %d-token EVA02-CLIP "
                    "text context (longest=%d tokens).",
                    len(over), len(texts), self._text_max_length, max(over),
                )
        device = next(self.model.parameters()).device
        return self._tokenizer(texts).to(device)

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision tower module (``open_clip``'s ``TimmModel`` wrapper)."""
        return self.model.visual

    def preprocess(self, image: Image.Image) -> dict:
        """Return preprocessed image tensor in a dict on the correct device."""
        return {"pixel_values": self._to_tensor(image)}
