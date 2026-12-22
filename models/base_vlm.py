"""Abstract base class for Vision-Language Model wrappers."""

from abc import ABC, abstractmethod
import torch
import torch.nn.functional as F


class BaseVLM(ABC):
    """Common interface for VLM backbones."""

    def _processor_to_tensors(self, **kwargs):
        """Run the HF processor and return a tensor batch (no ``return_tensors``).

        Under Transformers 5.0 + huggingface_hub 1.2.4, passing
        ``return_tensors`` to the processor raises
        ``StrictDataclassFieldValidationError`` — hub's strict typed-dict
        validator cannot handle the ``TensorType`` arm of that kwarg's union
        (even ``return_tensors=None`` fails). Omitting it and calling
        ``.convert_to_tensors("pt")`` afterwards is equivalent and
        version-robust. The single processor-call path for every wrapper
        (subclasses must expose ``self.processor``).
        """
        return self.processor(**kwargs).convert_to_tensors("pt")

    @staticmethod
    def _pooled(out) -> torch.Tensor:
        """Pooled/projected embedding from a ``get_*_features`` output.

        Transformers 5.0 returns ``BaseModelOutputWithPooling`` (the projected,
        text-comparable embedding lives in ``pooler_output``); older versions
        return the raw tensor. One unwrap for every call site.
        """
        return out.pooler_output if hasattr(out, "pooler_output") else out

    @abstractmethod
    def encode_image(self, image) -> torch.Tensor:
        """
        Encode image to a global embedding.

        Args:
            image: PIL.Image or preprocessed tensor.

        Returns:
            Tensor of shape (hidden_dim,).
        """
        pass

    @abstractmethod
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Encode text to an embedding.

        Args:
            text: Raw string.

        Returns:
            Tensor of shape (hidden_dim,).
        """
        pass

    @abstractmethod
    def get_patch_tokens(self, image) -> torch.Tensor:
        """
        Return per-patch token embeddings (no CLS).

        These are *pre-projection* and live in the vision encoder's hidden
        space.  They are NOT directly comparable to text embeddings.
        Use ``encode_region`` to obtain text-comparable region embeddings.

        Args:
            image: PIL.Image or preprocessed tensor.

        Returns:
            Tensor of shape (num_patches, hidden_dim).
        """
        pass

    @abstractmethod
    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Mean-pool selected patch tokens and project to the shared embedding
        space, matching the space of ``encode_text``.

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.
            indices: Patch indices that belong to the region.

        Returns:
            L2-normalised tensor of shape (embed_dim,).
        """
        pass

    @abstractmethod
    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        Compute a calibrated similarity score between two L2-normalised
        embeddings using the model's own logit scale (and bias where applicable).

        SigLIP returns ``sigmoid(scale * dot + bias)`` — a per-pair probability
        in (0, 1) that is independently calibrated without needing negatives.

        CLIP returns ``scale * dot`` — a raw logit intended to feed into
        softmax over a set of candidates; not a stand-alone probability.

        Args:
            a: L2-normalised embedding, shape (embed_dim,).
            b: L2-normalised embedding, shape (embed_dim,).

        Returns:
            Scalar float.
        """
        pass

    def cosine(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Raw cosine similarity (dot product of L2-normalised vectors)."""
        return (a @ b).clamp(-1, 1).item()

    @property
    @abstractmethod
    def patch_size(self) -> int:
        """Patch size in pixels."""
        pass

    @property
    @abstractmethod
    def image_size(self) -> int:
        """Expected square input image size in pixels."""
        pass

    def encode_region_projected(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """Mean-pool selected patch tokens, then project to text space.

        Unlike ``encode_region`` which feeds tokens through the full pooling
        head (including learned cross-attention in SigLIP2), this method
        mean-pools the selected raw tokens first, then applies the pooler's
        LN+MLP projection (skipping cross-attention).  This treats the
        mean-pooled vector like the attention output, which is what the
        LN+MLP was trained to refine.

        Subclasses with a different projection architecture should override.

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (embed_dim,).
        """
        selected = patch_tokens[indices]
        pooled = selected.mean(dim=0)
        return F.normalize(pooled, dim=-1)

    def pool_with_attention_head_grad(
        self,
        token_sets: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Gradable batched pool-head call with key-padding mask support.

        Concrete backbones that ship an attention-pooling head (e.g. SigLIP2)
        should override this. The default raises ``NotImplementedError`` so
        backbones without a pooler fail fast when the region-finetune path
        is invoked.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide a gradable pool head. "
            "Override pool_with_attention_head_grad to support region finetuning."
        )

    def has_attention_pool_head(self) -> bool:
        """Whether :meth:`pool_with_attention_head_grad` is actually implemented.

        Ask this before routing a global embedding through the pool head, so a
        caller can choose the backbone's own global path instead of hitting the
        ``NotImplementedError`` above.

        Deliberately NOT the same question as ``pooling_head() is not None``:
        CLIP returns a real module there (its final vision block, reinterpreted
        as the pooler) while providing no batched, mask-aware pooling call. The
        two answers differ, and conflating them is what sent the crop readout
        into an unimplemented method.
        """
        return False

    def pooling_head(self) -> "torch.nn.Module | None":
        """The module whose state we serialise as ``pool_head.pt``.

        Used by the ``pool_head`` adapter strategy and by the trainer's
        sidecar checkpoint. Backbones without an attention pooling head
        (CLIP, DINOv2) return ``None`` and the sidecar write is skipped.

        Concrete backbones with a pool head should override.
        """
        return None

    def logit_calibration(self) -> tuple[float, float | None]:
        """Pretrained ``(logit_scale, logit_bias)`` calibration for contrastive heads.

        Used by ``ContrastiveScaler`` and ``PromptContrastiveHead`` so they
        start from the backbone's own zero-shot calibration. Backbones without
        a learned bias term (CLIP) return ``(scale, None)``.

        The default raises ``NotImplementedError`` so backbones without a
        well-defined calibration fail fast when a contrastive task is
        configured against them.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose a logit_scale/logit_bias "
            "calibration. Override logit_calibration() for contrastive finetuning."
        )

    def project_patch_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Project per-patch tokens into the text-comparable embedding space.

        Unlike ``encode_region`` (which pools multiple tokens into one), this
        returns one embedding **per token**, suitable for dense per-patch
        similarity maps.

        Subclasses should override this with the appropriate per-token
        projection for their architecture (e.g. CLIP's ``visual_projection``,
        SigLIP's pooler LN+MLP without the cross-attention).

        The default fallback just L2-normalises the raw tokens.

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.

        Returns:
            (num_patches, embed_dim), L2-normalised.
        """
        return F.normalize(patch_tokens, dim=-1)

    @property
    def grid_size(self) -> int:
        """Number of patches along each spatial dimension."""
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        """Total number of patch tokens."""
        return self.grid_size * self.grid_size
