"""DINOv3 backbone wrapper."""

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from models.base_vlm import BaseVLM


class DINOv3(BaseVLM):
    """
    Wraps HuggingFace DINOv3 (Meta AI) vision-only model.

    DINOv3 extends DINOv2 with learnable *register tokens* inserted between
    the CLS token and the patch tokens.  The sequence layout is:

        [CLS, reg_0, ..., reg_R-1, patch_0, ..., patch_N-1]

    where ``R = config.num_register_tokens`` (default 4).  Registers act as
    dedicated memory slots and reduce high-norm artefacts in attention maps.

    Additional architectural changes vs DINOv2:
    - RoPE positional embeddings instead of absolute learned embeddings.
    - ConvNeXt backbone variant alongside the standard ViT.
    - Default patch size is 16 (vs 14 in DINOv2).

    Because there is no text encoder, ``encode_text`` raises
    ``NotImplementedError``.  ``similarity`` returns plain cosine similarity.
    ``encode_region`` mean-pools the selected patch tokens; no projection
    is needed because the patch and CLS spaces are the same hidden space.
    """

    DEFAULT_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    DINOV3_SMALL = "facebook/dinov3-vits16-pretrain-lvd1689m"
    DINOV3_BASE = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    DINOV3_LARGE = "facebook/dinov3-vitl16-pretrain-lvd1689m"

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
        # Number of register tokens inserted between CLS and patches.
        self._num_registers = getattr(cfg, "num_register_tokens", 0)

    # ------------------------------------------------------------------
    # BaseVLM interface
    # ------------------------------------------------------------------

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def num_registers(self) -> int:
        """Number of register tokens (between CLS and patch tokens)."""
        return self._num_registers

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Return L2-normalised global image embedding (CLS token), shape (hidden_dim,)."""
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        # pooler_output: (1, hidden_dim) — CLS token after the pooler
        return F.normalize(self._pooled(out), dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """Not supported — DINOv3 is a vision-only model."""
        raise NotImplementedError(
            "DINOv3 has no text encoder.  Use a VLM with a text branch "
            "(e.g. CLIP or SigLIP2) for cross-modal retrieval."
        )

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """
        Return raw patch token embeddings from the vision encoder (no CLS or registers).

        DINOv3 sequence layout:
            [CLS, reg_0, ..., reg_{R-1}, patch_0, ..., patch_{N-1}]

        This method skips index 0 (CLS) and indices 1..R (registers), returning
        only the patch tokens at indices ``1 + R`` onward.

        Returns:
            Tensor of shape (num_patches, hidden_dim).
        """
        inputs = self._processor_to_tensors(images=image).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        # last_hidden_state: (1, 1 + num_registers + num_patches, hidden_dim)
        start = 1 + self._num_registers
        return out.last_hidden_state.squeeze(0)[start:]  # (num_patches, hidden_dim)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Mean-pool selected patch tokens and L2-normalise.

        DINOv3 has no separate projection layer — the patch hidden space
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

        DINOv3 has no learned logit scale.  Returns the raw dot product of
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
