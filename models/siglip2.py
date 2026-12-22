"""SigLIP2 backbone wrapper."""

import copy
import logging

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModel

import transformers.models.siglip.modeling_siglip

from models.base_vlm import BaseVLM
from models.map_head import split_in_proj

_log = logging.getLogger(__name__)


def canonicalize_siglip_text(text: str) -> str:
    """Lowercase text before SigLIP tokenization.

    SigLIP2's tokenizer (Gemma sentencepiece) does **not** lowercase on its
    own: its ``tokenizer.json`` has no ``Lowercase`` normalizer, and the
    ``do_lower_case: true`` flag in ``tokenizer_config.json`` is a no-op for a
    sentencepiece tokenizer. SigLIP2 is case-sensitive, so mixed-case prompts
    — e.g. 155 of the 1000 ImageNet classnames like "Komodo dragon" or
    "Nile crocodile" — tokenize differently and measurably lower zero-shot
    accuracy. Lowercasing matches the preprocessing the released checkpoints
    score best with. This is the single source of truth for SigLIP text
    canonicalization; every tokenization path routes through it.
    """
    return text.lower()


class SigLIP2(BaseVLM):
    """
    Wraps HuggingFace SigLIP v1 or v2 vision-language model.

    SigLIP uses no CLS token.  The global image embedding is obtained via
    a pooling head (mean-pool for v1; learned multi-head attention pooling for
    v2) followed by ``visual_projection`` into the shared embedding space.

    ``get_patch_tokens`` returns the raw vision encoder output
    (``last_hidden_state``, post-layernorm) before the pooling head.  Unlike
    CLIP, SigLIP has no separate projection layer (``hidden_size == embed_dim``),
    so mean-pooling the selected patch tokens and L2-normalising is sufficient
    for text comparison.  Use ``encode_region`` for this.
    """

    SIGLIP_V1_BASE = "google/siglip-base-patch16-224"
    SIGLIP_V2_BASE = "google/siglip2-base-patch16-224"
    SIGLIP_V2_BASE_384 = "google/siglip2-base-patch16-384"
    SIGLIP_V2_BASE_512 = "google/siglip2-base-patch16-512"
    #: ViT-L/16 at 384px — 384/16 = 24, i.e. a 24x24 = 576-token grid at the
    #: checkpoint's native resolution, ~316M vision params, hidden 1024. Matches
    #: CLIP-L/14-336 and DINOv3.txt ViT-L/16 on grid, capacity and hidden size.
    SIGLIP_V2_LARGE_384 = "google/siglip2-large-patch16-384"
    SIGLIP_V2_SO400M = "google/siglip2-so400m-patch14-384"
    DEFAULT_MODEL = SIGLIP_V2_BASE

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
        torch_dtype=None,
        attn_implementation: str | None = "sdpa",
    ):
        self.device = torch.device(device)
        self.model_id = model_id

        try:
            self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        except AttributeError:
            # Transformers 5.0 removed slow tokenizers; SigLIP2 checkpoints still
            # declare tokenizer_class=GemmaTokenizer (slow), which the auto path
            # maps to None and crashes on. Compose the processor explicitly.
            # Gated to the SigLIP family: a foreign checkpoint hitting the same
            # AttributeError must not get a Gemma tokenizer silently. For v1
            # (sentencepiece vocab, no fast class in TF5) the converter builds
            # from the checkpoint's own tokenizer files — warn so text-side use
            # is auditable.
            if "siglip" not in model_id.lower():
                raise
            if "siglip2" not in model_id.lower():
                _log.warning(
                    "TF5 processor fallback: composing GemmaTokenizerFast for "
                    "non-SigLIP2 checkpoint %s — verify text-side tokenization.",
                    model_id)
            from transformers import AutoImageProcessor, GemmaTokenizerFast, SiglipProcessor

            self.processor = SiglipProcessor(
                image_processor=AutoImageProcessor.from_pretrained(model_id, cache_dir=cache_dir),
                tokenizer=GemmaTokenizerFast.from_pretrained(model_id, cache_dir=cache_dir),
            )
        # ``torch_dtype`` is forwarded to ``from_pretrained`` so the model is
        # materialised in that dtype on the CPU, avoiding a large intermediate
        # fp32 allocation before a subsequent `.to(bf16)` cast.
        hf_kwargs = {"cache_dir": cache_dir}
        if torch_dtype is not None:
            hf_kwargs["torch_dtype"] = torch_dtype
        # Memory-efficient attention. Defaults to PyTorch SDPA (fused
        # flash/mem-efficient kernels, no extra dependency) so the ViT
        # self-attention over the patch grid scales to higher resolutions
        # without the quadratic eager-attention activation blowup — this is
        # what lets the 512px (1024-token) finetune fit a usable batch size.
        # Pass ``flash_attention_2`` (needs the flash-attn package) or ``eager``
        # to override; ``None`` falls back to the HF default.
        if attn_implementation is not None:
            hf_kwargs["attn_implementation"] = attn_implementation
        self.model = AutoModel.from_pretrained(model_id, **hf_kwargs).to(self.device).eval()

        # Infer patch and image size from config
        vision_cfg = self.model.config.vision_config
        self._patch_size = vision_cfg.patch_size
        self._image_size = vision_cfg.image_size
        # SigLIP must tokenize with padding="max_length" — that's how it was trained.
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
        """Return L2-normalised global image embedding, shape (hidden_dim,)."""
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
        feats = self._pooled(out) # (1, hidden_dim)
        feats = F.normalize(feats, dim=-1)
        return feats.squeeze(0)

    def tokenize_text(self, texts: str | list[str], *, warn: bool = True):
        """Tokenize text for the SigLIP text tower, returning a device-placed batch.

        SigLIP must tokenize with ``padding="max_length"`` — that is how it was
        trained; ``padding=True`` produces misaligned embeddings.  The text
        tower also has a hard ``max_position_embeddings`` context, so captions
        above that length are **truncated** (matching training) rather than
        allowed to raise inside the model.  When truncation actually drops
        tokens and ``warn`` is set, a warning is logged so the (rare) event is
        visible instead of silent (project convention: no silent defaults).

        This is the single tokenization path shared by ``encode_text`` and the
        finetune adapter's text encoders, so train/eval/demo behave identically.
        """
        if isinstance(texts, str):
            texts = [texts]
        # Lowercase is the single SigLIP text-canonicalization step (the Gemma
        # tokenizer does not lowercase and SigLIP2 is case-sensitive). Applying
        # it here means every text path — ``encode_text`` and the finetune
        # adapter's ``frozen_text_features`` / ``encode_class_prompts`` — is
        # canonicalized identically, before truncation is measured.
        texts = [canonicalize_siglip_text(t) for t in texts]
        if warn:
            # Cheap measuring pass (no padding) to detect real truncation.
            lengths = [len(ids) for ids in self.processor.tokenizer(texts)["input_ids"]]
            over = [n for n in lengths if n > self._text_max_length]
            if over:
                _log.warning(
                    "Truncating %d/%d caption(s) over the %d-token SigLIP text "
                    "context (longest=%d tokens).",
                    len(over), len(texts), self._text_max_length, max(over),
                )
        # Place tokens on the model's *live* device, not the construction-time
        # ``self.device``: finetune loads on CPU then moves the model to CUDA
        # (models.device=cpu → adapter.to('cuda')), which leaves self.device
        # stale. Reading the device off a parameter keeps tokens and weights
        # together regardless of where the model currently lives.
        device = next(self.model.parameters()).device
        return self._processor_to_tensors(
            text=texts,
            padding="max_length",
            max_length=self._text_max_length,
            truncation=True,
        ).to(device)

    def encode_text(self, text: str) -> torch.Tensor:
        """Return L2-normalised text embedding, shape (hidden_dim,).

        Captions longer than the text tower's context are truncated (with a
        warning) via :meth:`tokenize_text`.
        """
        inputs = self.tokenize_text(text)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
        feats = self._pooled(out) # (1, hidden_dim)
        feats = F.normalize(feats, dim=-1)
        return feats.squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return raw patch token embeddings from the vision encoder.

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
        # last_hidden_state: (1, num_patches, hidden_dim)
        return out.last_hidden_state.squeeze(0)

    def project_patch_tokens(
        self, patch_tokens: torch.Tensor, head: torch.nn.Module | None = None
    ) -> torch.Tensor:
        """Per-token projection via the attention head's value + output projections.

        Passes each token through the V projection and output projection of
        the cross-attention head — the same linear transforms that the
        attention would apply — then through the residual LN + MLP.  The only
        thing skipped is the query-dependent softmax weighting, so each token
        is independently mapped into the "value space" the head was trained to
        produce.

        ``head`` defaults to the global ``vision_model.head``; pass a separate
        region head (dual-pool-head recipe) to read patches out through the head
        that was trained on region pooling.
        """
        head = head if head is not None else self.model.vision_model.head
        attn = head.attention

        with torch.no_grad():
            # in_proj packs [W_q; W_k; W_v] — models.map_head owns the split.
            *_, W_v, b_v = split_in_proj(attn.in_proj_weight, attn.in_proj_bias)

            # Value projection per token
            v = F.linear(patch_tokens, W_v, b_v)            # (..., embed_dim)
            # Output projection (same as applied after attention)
            v = attn.out_proj(v)                             # (..., embed_dim)

            # Residual + LN + MLP (same path as the original head)
            projected = v + head.mlp(head.layernorm(v))

        return F.normalize(projected, dim=-1)

    def encode_region_projected(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """Mean-pool selected tokens, then apply pooler LN+MLP (no cross-attention).

        Treats the mean-pooled vector as a stand-in for the cross-attention
        output, then refines it with the same LN+MLP the pooler uses.
        """
        selected = patch_tokens[indices]
        pooled = selected.mean(dim=0)
        head = self.model.vision_model.head
        with torch.no_grad():
            refined = pooled + head.mlp(head.layernorm(pooled))
        return F.normalize(refined, dim=-1)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Mean-pool selected patch tokens and project to the shared embedding
        space (text-comparable).

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (embed_dim,).
        """
        # SigLIP has no visual_projection layer (hidden_size == embed_dim).
        # last_hidden_state is already post-layernorm.  Pass the selected
        # patch tokens through the same MH attention pooler used by encode_image
        # so that encode_region(all_patches) == encode_image exactly.
        selected = patch_tokens[indices].unsqueeze(0)  # (1, K, embed_dim)
        pooled = self.model.vision_model.head(selected)  # (1, embed_dim)
        return F.normalize(pooled.squeeze(0), dim=-1)

    def has_attention_pool_head(self) -> bool:
        """True — ``pool_with_attention_head_grad`` below is a real implementation."""
        return True

    def pooling_head(self) -> torch.nn.Module:
        """SigLIP/SigLIP2's attention-pooling head — ``vision_model.head``.

        Used as the target of the ``pool_head`` adapter strategy and as
        the source of the ``pool_head.pt`` sidecar checkpoint.
        """
        return self.model.vision_model.head

    def clone_pooling_head(self, n_layers: int = 1) -> torch.nn.Module:
        """Deep-copy the pooling tail: the MAP head, plus optional trailing blocks.

        ``n_layers`` is the capacity ladder. SigLIP2's pooler is the MAP head, so:
          n=1 : the MAP head alone (the trunk already includes post_layernorm)
          n>1 : the last ``n-1`` encoder blocks + post_layernorm + the MAP head

        The ORIGINAL modules stay frozen and keep producing the global embedding,
        so preservation holds at any depth.
        """
        vm = self.model.vision_model
        n_blocks = n_layers - 1
        if not 0 <= n_blocks <= len(vm.encoder.layers):
            raise ValueError(
                f"n_layers must be in [1, {len(vm.encoder.layers) + 1}]; got {n_layers}."
            )
        return torch.nn.ModuleDict({
            "blocks": torch.nn.ModuleList(
                [copy.deepcopy(b) for b in vm.encoder.layers[len(vm.encoder.layers) - n_blocks:]]
                if n_blocks else []
            ),
            # Only meaningful when the tail owns blocks: with n=1 the trunk's own
            # forward has already applied post_layernorm (see ``patch_tokens``).
            "post_ln": copy.deepcopy(vm.post_layernorm),
            "head": copy.deepcopy(vm.head),
        })

    def apply_pre_pool_blocks(
        self, tokens: torch.Tensor, n_layers: int, head: torch.nn.Module | None = None
    ) -> torch.Tensor:
        """Run the tail's non-pooler blocks + post_layernorm on the full sequence.

        No-op at ``n_layers == 1`` (the trunk already ends at post_layernorm).
        ``head=None`` uses the ORIGINAL modules — the global path.
        """
        if n_layers <= 1:
            return tokens
        vm = self.model.vision_model
        n_blocks = n_layers - 1
        if head is None:
            blocks = vm.encoder.layers[len(vm.encoder.layers) - n_blocks:]
            post_ln = vm.post_layernorm
        else:
            blocks, post_ln = head["blocks"], head["post_ln"]
        for b in blocks:
            tokens = b(tokens, attention_mask=None)
        return post_ln(tokens)

    def logit_calibration(self) -> tuple[float, float | None]:
        """SigLIP exposes both a logit_scale (stored as log) and a logit_bias."""
        scale = self.model.logit_scale.exp().item()
        bias = self.model.logit_bias.item() if hasattr(self.model, "logit_bias") else None
        return scale, bias

    def pool_with_attention_head_grad(
        self,
        token_sets: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        head: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        """Gradable, batched, mask-aware counterpart of ``pool_with_attention_head``.

        Inlines the HF ``SiglipMultiheadAttentionPoolingHead.forward`` so that
        a ``key_padding_mask`` (True = ignore that key position) can be
        threaded into ``nn.MultiheadAttention``. The output is **not**
        L2-normalised — callers in the finetune path normalise explicitly
        before computing similarities.

        Args:
            token_sets: ``(R, K_max, D)`` token sets (typically per-region
                token bags gathered from the patch grid, padded to K_max).
            key_padding_mask: ``(R, K_max)`` bool tensor, ``True`` at positions
                that should be ignored by the attention pool (i.e. padding).
                Use ``None`` when every position is valid.
            head: the attention-pooling head module to pool through. ``None``
                (default) uses the backbone's own ``vision_model.head`` — the
                global image-embedding head. The dual-pool-head recipe passes a
                *separate* region head here so region pooling and global pooling
                specialise independently while sharing the encoder (see
                :meth:`models.finetune_adapter.SigLIP2FinetuneAdapter.pool_regions_from_tokens`).

        Returns:
            ``(R, D)`` pooled features, unnormalised, gradients flow.
        """
        head = head if head is not None else self.model.vision_model.head
        batch_size = token_sets.shape[0]
        probe = head.probe.expand(batch_size, -1, -1)
        attn_out, _ = head.attention(
            probe, token_sets, token_sets, key_padding_mask=key_padding_mask
        )
        residual = attn_out
        hidden_state = head.layernorm(attn_out)
        hidden_state = residual + head.mlp(hidden_state)
        return hidden_state[:, 0]

    def pool_with_attention_head(
        self, token_sets: torch.Tensor, head: torch.nn.Module | None = None
    ) -> torch.Tensor:
        """Apply the full attention pooling head to batches of token sets.

        This runs the learned cross-attention probe over each token set,
        producing one text-aligned embedding per set.  Unlike
        ``project_patch_tokens`` (which skips cross-attention), this uses the
        same pooling path as ``encode_image`` and should produce embeddings
        that are properly text-aligned.

        Args:
            token_sets: (B, K, hidden_dim) — B sets of K tokens each.
            head: attention-pooling head to use; ``None`` (default) uses the
                global ``vision_model.head``. Pass a region head (dual-pool-head
                recipe) to pool windows through the region-trained head — e.g.
                the sliding-window dense readout in
                :func:`dense.sliding_window.extract_attn_window_features`.

        Returns:
            (B, hidden_dim) L2-normalised embeddings.
        """
        head = head if head is not None else self.model.vision_model.head
        with torch.no_grad():
            pooled = head(token_sets)  # (B, hidden_dim)
        return F.normalize(pooled, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        SigLIP calibrated score: sigmoid(logit_scale * dot + logit_bias).

        Returns a per-pair probability in (0, 1).  Values above ~0.5 indicate
        the pair is a match according to the model's training objective.
        """
        dot = (a @ b).clamp(-1, 1)
        logit_scale = self.model.logit_scale.exp()
        logit_bias = self.model.logit_bias
        return torch.sigmoid(logit_scale * dot + logit_bias).item()

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision transformer encoder module."""
        return self.model.vision_model

    def preprocess(self, image: Image.Image) -> dict:
        """Return processor outputs as a dict of tensors on the correct device."""
        return self._processor_to_tensors(images=image).to(self.device)
