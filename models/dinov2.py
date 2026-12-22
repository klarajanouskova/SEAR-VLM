"""DINOv2 backbone wrapper."""

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from models.base_vlm import BaseVLM


class DINOv2(BaseVLM):
    """
    Wraps HuggingFace DINOv2 (Meta AI) vision-only model.

    DINOv2 is a pure vision encoder with no text branch.  It uses a CLS
    token at index 0 of ``last_hidden_state``; patch tokens follow at
    indices 1..N.  The global image embedding is ``pooler_output`` (CLS
    token after the pooler layer).

    Because there is no text encoder, ``encode_text`` and ``similarity``
    cannot be used for cross-modal retrieval.  ``similarity`` falls back to
    plain cosine similarity.  For region-level embeddings, ``encode_region``
    mean-pools the selected patch tokens and L2-normalises them — no
    projection is needed since patch and CLS embeddings share the same
    hidden space.
    """

    DEFAULT_MODEL = "facebook/dinov2-base"
    DINOV2_SMALL = "facebook/dinov2-small"
    DINOV2_BASE = "facebook/dinov2-base"
    DINOV2_LARGE = "facebook/dinov2-large"
    DINOV2_GIANT = "facebook/dinov2-giant"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
    ):
        self.device = torch.device(device)
        self.model_id = model_id

        self.processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModel.from_pretrained(model_id, cache_dir=cache_dir).to(self.device).eval()

        cfg = self.model.config
        self._patch_size = cfg.patch_size
        self._image_size = cfg.image_size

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
        """Return L2-normalised global image embedding (CLS token), shape (hidden_dim,)."""
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        # pooler_output: (1, hidden_dim) — CLS token after the pooler
        return F.normalize(self._pooled(out), dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """Not supported — DINOv2 is a vision-only model."""
        raise NotImplementedError(
            "DINOv2 has no text encoder.  Use a VLM with a text branch "
            "(e.g. CLIP or SigLIP2) for cross-modal retrieval."
        )

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return raw patch token embeddings from the vision encoder (no CLS).

        DINOv2 sequence layout: [CLS, patch_0, patch_1, ..., patch_N-1].
        Indices 1..N are returned.

        Returns:
            Tensor of shape (num_patches, hidden_dim).
        """
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        # last_hidden_state: (1, 1 + num_patches, hidden_dim)
        return out.last_hidden_state.squeeze(0)[1:]  # (num_patches, hidden_dim)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Mean-pool selected patch tokens and L2-normalise.

        DINOv2 has no separate projection layer — the patch hidden space
        equals the CLS/global embedding space, so mean-pooling is sufficient.

        Args:
            patch_tokens: (num_patches, hidden_dim) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (hidden_dim,).
        """
        region = patch_tokens[indices].mean(dim=0)  # (hidden_dim,)
        return F.normalize(region, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        Cosine similarity between two L2-normalised embeddings.

        DINOv2 has no learned logit scale.  Returns the raw dot product of
        two L2-normalised vectors, i.e. cosine similarity in [-1, 1].
        """
        return (a @ b).clamp(-1, 1).item()

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision transformer encoder module."""
        return self.model

    def preprocess(self, image: Image.Image) -> dict:
        """Return processor outputs as a dict of tensors on the correct device."""
        return self._processor_to_tensors(images=image).to(self.device)
