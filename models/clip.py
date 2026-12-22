"""CLIP backbone wrapper."""

import copy
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

from models.base_vlm import BaseVLM

_log = logging.getLogger(__name__)


class CLIP(BaseVLM):
    """
    Wraps HuggingFace CLIP (OpenAI) vision-language model.

    CLIP uses a CLS token at index 0 of the vision encoder output.
    The global image embedding is the CLS token passed through
    ``visual_projection`` into the shared embedding space.

    ``get_patch_tokens`` returns the patch tokens (indices 1..N of
    ``last_hidden_state``) *before* projection.  These live in ``hidden_dim``
    space and are **not** directly comparable to text embeddings.  Use
    ``encode_region`` to get text-comparable region embeddings.

    Region pooling (see :meth:`pool_cls_over_region_grad`) does *not* mean-pool
    patches.  It reinterprets the **final vision block** as an attention-pooling
    head whose query is the image's own CLS token, restricted to the region's
    patches — the structural twin of SigLIP2's MAP head, but initialised from
    pretrained weights instead of from scratch.
    """

    DEFAULT_MODEL = "openai/clip-vit-base-patch32"
    #: ViT-B/16 — 14x14 = 196 patch tokens at 224px. The B/32 default gives a
    #: 7x7 = 49-patch grid, on which most annotated regions collapse to one or
    #: two tokens, so region-pooling recipes use this variant.
    CLIP_BASE_16 = "openai/clip-vit-base-patch16"
    CLIP_BASE_32 = "openai/clip-vit-base-patch32"
    #: ViT-L/14 at 336px — 336/14 = 24, i.e. a 24x24 = 576-token grid at the
    #: checkpoint's NATIVE resolution (no position-embedding interpolation), and
    #: ~304M vision params. This is the variant that lines CLIP up with
    #: SigLIP2-large-384 and DINOv3.txt ViT-L/16 on both grid and capacity.
    CLIP_LARGE_336 = "openai/clip-vit-large-patch14-336"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
        torch_dtype=None,
    ):
        self.device = torch.device(device)
        self.model_id = model_id

        self.processor = CLIPProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        # torch_dtype: the finetune entry point preloads weights in bf16 on CPU
        # and moves them to CUDA afterwards. ``load_model`` forwards it to every
        # backbone, so this must be accepted here and not only by SigLIP2.
        self.model = (
            CLIPModel.from_pretrained(model_id, cache_dir=cache_dir, torch_dtype=torch_dtype)
            .to(self.device)
            .eval()
        )

        vision_cfg = self.model.config.vision_config
        self._patch_size = vision_cfg.patch_size
        self._image_size = vision_cfg.image_size
        self._text_max_length = self.model.config.text_config.max_position_embeddings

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
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
        # TF5.0 returns BaseModelOutputWithPooling; pooler_output is the projected
        # (text-comparable) embedding. Falls back to a raw tensor on older versions.
        feats = self._pooled(out)  # (1, embed_dim)
        return F.normalize(feats, dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """Return L2-normalised text embedding, shape (embed_dim,)."""
        inputs = self._processor_to_tensors(text=[text], padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
        feats = self._pooled(out)  # (1, embed_dim)
        return F.normalize(feats, dim=-1).squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return raw patch token embeddings from the vision encoder (no CLS).

        These are pre-projection (hidden_dim space) and NOT text-comparable.
        Use ``encode_region`` to obtain text-comparable region embeddings.

        Returns:
            Tensor of shape (num_patches, hidden_dim).
        """
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model.vision_model(
                pixel_values=inputs["pixel_values"],
                output_hidden_states=False,
            )
        # last_hidden_state: (1, N+1, hidden_dim); index 0 is CLS
        return out.last_hidden_state.squeeze(0)[1:]  # (num_patches, hidden_dim)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Mean-pool selected patch tokens and project to the shared embedding
        space (text-comparable).

        Each token goes through the exact transform CLIP applies to the CLS
        token in ``get_image_features`` — ``post_layernorm`` then
        ``visual_projection`` — and the projected embeddings are averaged.
        Skipping ``post_layernorm`` (projecting raw ``last_hidden_state``)
        lands in a different space: cosine to ``encode_image`` drops from
        ~0.5 to ~-0.2 on natural images.

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (embed_dim,).
        """
        with torch.no_grad():
            tokens = self.model.vision_model.post_layernorm(patch_tokens[indices])
            region = self.model.visual_projection(tokens).mean(dim=0)  # (embed_dim,)
        return F.normalize(region, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        CLIP calibrated score: logit_scale * dot.

        Returns a scaled logit.  CLIP's training objective is softmax over
        a batch of negatives, so this score is not a stand-alone probability —
        use it for ranking or feed multiple candidates into softmax.
        """
        dot = (a @ b).clamp(-1, 1)
        logit_scale = self.model.logit_scale.exp()
        return (logit_scale * dot).item()

    # ------------------------------------------------------------------
    # Region pooling — the final block reinterpreted as a MAP head
    # ------------------------------------------------------------------

    def pooling_head(self) -> nn.Module:
        """The modules that constitute CLIP's *pooling head*.

        CLIP ships no separate attention-pooling head: the global embedding is
        the CLS token, which the **final vision block** produces by attending
        over the patch tokens.  That block *is* the pooler — structurally the
        same op as SigLIP2's MAP head (an MHA whose query is a single vector,
        plus LayerNorm and an MLP residual), differing only in that the query is
        the image's own CLS token rather than a learned probe.  Pooling
        therefore means: the last encoder layer, the ``post_layernorm`` that
        follows it, and the ``visual_projection`` into the text space.

        Returned as a fresh ``ModuleList`` *view* over the live submodules (not
        a copy), so ``freeze_except_pool_head`` flips ``requires_grad`` on the
        real parameters.  Blocks ``0..L-2`` — the encoder proper — stay frozen
        and produce the patch tokens the head pools over, exactly mirroring the
        SigLIP2 ``pool_head`` recipe where the encoder is frozen and only the
        MAP head trains.

        Parameter budget (ViT-B/16): last block ~7.1M + post_layernorm ~1.5k +
        visual_projection ~0.4M — within a rounding error of SigLIP2-base's
        ~7.1M MAP head, so ``pool_head`` is a like-for-like comparison.
        """
        vm = self.model.vision_model
        return nn.ModuleList([
            vm.encoder.layers[-1],
            vm.post_layernorm,
            self.model.visual_projection,
        ])

    def logit_calibration(self) -> tuple[float, float | None]:
        """CLIP has a logit_scale (stored as log) and no logit_bias."""
        return self.model.logit_scale.exp().item(), None

    def clone_pooling_head(self, n_layers: int = 1) -> nn.Module:
        """Deep-copy the pooling tail into a standalone, trainable module.

        The dual-head recipe: the ORIGINAL modules stay frozen and keep producing
        the global CLS embedding (so zero-shot is preserved *exactly*, with no
        anchor loss to tune), while this copy is re-aimed at regions. Both read
        off the same frozen trunk, so a step costs one trunk forward plus two
        cheap tails.

        ``n_layers`` is the CAPACITY LADDER: how many trailing encoder blocks the
        region path gets for itself. 1 = the final block only (the pooler). With
        N > 1, blocks ``L-N .. L-2`` are cloned too and run on the *whole* image
        sequence (once per image, not per region — they are cheap), giving the
        region path its own trainable tail before the last block does the
        CLS-over-region pooling. Global still reads the ORIGINAL blocks, so the
        preservation guarantee is untouched at any depth.
        """
        vm = self.model.vision_model
        if not 1 <= n_layers <= len(vm.encoder.layers):
            raise ValueError(
                f"n_layers must be in [1, {len(vm.encoder.layers)}]; got {n_layers}."
            )
        return nn.ModuleDict({
            "blocks": nn.ModuleList(
                [copy.deepcopy(b) for b in vm.encoder.layers[-n_layers:]]
            ),
            "post_ln": copy.deepcopy(vm.post_layernorm),
            "proj": copy.deepcopy(self.model.visual_projection),
        })

    def apply_pre_pool_blocks(
        self, tokens: torch.Tensor, n_layers: int, head: nn.Module | None = None
    ) -> torch.Tensor:
        """Run the tail blocks that come *before* the pooler, on the full sequence.

        With ``n_layers > 1`` the region tail owns blocks ``L-N .. L-1``; all but
        the last of them are ordinary full-sequence blocks and run once per image.
        ``head=None`` uses the ORIGINAL blocks (the global path).
        """
        if n_layers <= 1:
            return tokens
        blocks = (
            self.model.vision_model.encoder.layers[-n_layers:-1]
            if head is None
            else head["blocks"][:-1]
        )
        for b in blocks:
            tokens = b(tokens, attention_mask=None)
        return tokens

    def pool_cls_over_region_grad(
        self,
        prefix_tokens: torch.Tensor,
        token_sets: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        head: nn.Module | None = None,
    ) -> torch.Tensor:
        """CLS-query attention pooling over per-region patch bags (gradable).

        ``head`` is a :meth:`clone_pooling_head` bundle to pool through; ``None``
        uses the backbone's own (frozen, global) modules — which is what keeps
        ``pool(all patches) == get_image_features`` exact.

        Runs the **final vision block** on the CLS row alone, with the keys and
        values restricted to ``[CLS] + the region's patch tokens``.  Only the CLS
        query row of that block is computed: the block's patch-token outputs are
        discarded by the pooling readout anyway, so skipping them is exact, not
        an approximation — and it makes the cost O(K) per region instead of
        O(K^2).

        Inputs are the hidden states **entering** the last block (i.e. the output
        of block ``L-2``), which is what :meth:`patch_tokens` on the finetune
        adapter returns.  The op reproduced here is, verbatim, HF's
        ``CLIPEncoderLayer.forward`` followed by ``post_layernorm`` and
        ``visual_projection``:

            LN1 -> self-attn -> +residual -> LN2 -> MLP -> +residual
                -> post_layernorm -> visual_projection

        Because CLS is kept in the key/value set, pooling over the *full* patch
        bag is bit-for-bit ``get_image_features`` — so an untuned model scores
        its true zero-shot baseline at step 0 (see ``tests/test_clip_region_pool``).

        Args:
            prefix_tokens: ``(R, P, D)`` the non-patch prefix of each region's
                source image, as it enters the last block. CLIP's prefix is the
                single CLS token (``P == 1``); the argument is a sequence so the
                contract also fits backbones that carry register tokens between
                CLS and the patch grid (DINOv3). Index 0 is always CLS and is the
                query.
            token_sets: ``(R, K_max, D)`` the region's patch tokens, padded.
            key_padding_mask: ``(R, K_max)`` bool, ``True`` at padding positions
                to be ignored by the attention. ``None`` = every position valid.

        Returns:
            ``(R, projection_dim)`` region embeddings, **not** L2-normalised —
            the contrastive scaler normalises.
        """
        if head is None:
            layer = self.model.vision_model.encoder.layers[-1]
            post_ln = self.model.vision_model.post_layernorm
            proj = self.model.visual_projection
        else:
            # The pooler is the LAST block of the tail; any earlier tail blocks
            # were already applied to the full sequence by apply_pre_pool_blocks.
            layer, post_ln, proj = head["blocks"][-1], head["post_ln"], head["proj"]
        attn = layer.self_attn
        r, k, d = token_sets.shape
        p = prefix_tokens.shape[1]
        heads, head_dim = attn.num_heads, attn.head_dim
        cls_tokens = prefix_tokens[:, 0]  # (R, D) — the query

        # Keep the prefix in the key/value set: in the real block CLS attends to
        # itself (and to the registers) as well as to the patches. Dropping it
        # would make pooling over all patches differ from ``get_image_features``
        # and move the step-0 baseline off CLIP's true zero-shot point.
        kv = torch.cat([prefix_tokens, token_sets], dim=1)  # (R, P+K, D)
        if key_padding_mask is not None:
            prefix_keep = torch.zeros(
                (r, p), dtype=key_padding_mask.dtype, device=key_padding_mask.device
            )
            kv_mask = torch.cat([prefix_keep, key_padding_mask], dim=1)  # (R, P+K)
        else:
            kv_mask = None

        q_in = layer.layer_norm1(cls_tokens)   # (R, D)
        kv_in = layer.layer_norm1(kv)          # (R, P+K, D)

        q = (attn.q_proj(q_in) * attn.scale).view(r, heads, head_dim)
        key = attn.k_proj(kv_in).view(r, p + k, heads, head_dim).transpose(1, 2)
        val = attn.v_proj(kv_in).view(r, p + k, heads, head_dim).transpose(1, 2)

        logits = torch.einsum("rhd,rhkd->rhk", q, key)  # (R, H, P+K)
        if kv_mask is not None:
            logits = logits.masked_fill(
                kv_mask.unsqueeze(1), torch.finfo(logits.dtype).min
            )
        probs = logits.softmax(dim=-1)
        ctx = torch.einsum("rhk,rhkd->rhd", probs, val).reshape(r, d)
        ctx = attn.out_proj(ctx)

        hidden = cls_tokens + ctx                                    # residual 1
        hidden = hidden + layer.mlp(layer.layer_norm2(hidden))       # residual 2

        return proj(post_ln(hidden))  # (R, projection_dim)

    def project_patch_tokens(
        self, patch_tokens: torch.Tensor, head: nn.Module | None = None
    ) -> torch.Tensor:
        """Per-token value-pathway projection (MaskCLIP / CLIPSelf "v2" dense).

        The final vision block with the self-attention **mixing discarded**: each
        token independently passes the block's value + output projections with
        the residual and MLP kept, then ``post_layernorm`` + ``visual_projection``
        — CLIPSelf's ``forward_without_attn`` ("maskclip-zhou style"), the dense
        readout its zero-shot region benchmark (and SFF-CLIP's Table 1) uses:

            x + out_proj(v_proj(LN1(x)))  ->  + MLP(LN2(·))
              -> post_layernorm -> visual_projection -> L2-normalise

        Inputs are hidden states **entering** the last block — what the finetune
        adapter's ``patch_tokens`` returns — with the CLS row already sliced off
        by the caller (the transform is per-token either way).

        ``head`` is a :meth:`clone_pooling_head` bundle to read through (the
        dual-head convention every dense readout follows — see
        ``Encoder.dense_pool_head``); ``None`` uses the backbone's own final
        block, which for an in-place finetune is the tuned one.

        Returns:
            ``(..., projection_dim)``, L2-normalised per token (CLIPSelf
            normalises the dense map before pooling; a mean of normalised
            tokens is then scored as-is).
        """
        if head is None:
            layer = self.model.vision_model.encoder.layers[-1]
            post_ln = self.model.vision_model.post_layernorm
            proj = self.model.visual_projection
        else:
            layer, post_ln, proj = head["blocks"][-1], head["post_ln"], head["proj"]
        attn = layer.self_attn
        with torch.no_grad():
            v = attn.out_proj(attn.v_proj(layer.layer_norm1(patch_tokens)))
            hidden = patch_tokens + v                                # residual 1
            hidden = hidden + layer.mlp(layer.layer_norm2(hidden))   # residual 2
            projected = proj(post_ln(hidden))
        return F.normalize(projected, dim=-1)

    def tokenize_text(self, texts: str | list[str], *, warn: bool = True):
        """Tokenize for the CLIP text tower, returning a device-placed batch.

        CLIP has a hard 77-token context and pools at the EOS position, so
        over-long captions are **truncated** (matching training) rather than
        allowed to raise inside the model. Shared by ``encode_text`` and the
        finetune adapter's ``frozen_text_features`` so every text path
        tokenizes identically.
        """
        if isinstance(texts, str):
            texts = [texts]
        if warn:
            lengths = [len(ids) for ids in self.processor.tokenizer(texts)["input_ids"]]
            over = [n for n in lengths if n > self._text_max_length]
            if over:
                _log.warning(
                    "Truncating %d/%d caption(s) over the %d-token CLIP text "
                    "context (longest=%d tokens).",
                    len(over), len(texts), self._text_max_length, max(over),
                )
        # Read the device off a live parameter: finetune loads on CPU and moves
        # the model to CUDA afterwards, which leaves ``self.device`` stale.
        device = next(self.model.parameters()).device
        return self._processor_to_tensors(
            text=texts,
            padding="max_length",
            max_length=self._text_max_length,
            truncation=True,
        ).to(device)

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision transformer encoder module."""
        return self.model.vision_model

    def preprocess(self, image: Image.Image) -> dict:
        """Return processor outputs as a dict of tensors on the correct device."""
        return self._processor_to_tensors(images=image).to(self.device)
