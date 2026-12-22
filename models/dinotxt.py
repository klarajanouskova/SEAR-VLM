"""dino.txt backbone wrapper — DINOv2 Meets Text (https://arxiv.org/abs/2412.16334)."""

import glob
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.base_vlm import BaseVLM


class DinoTxt(BaseVLM):
    """
    Wraps the dino.txt model: "DINOv2 Meets Text — A Unified Framework for
    Image- and Pixel-Level Vision-Language Alignment."

    dino.txt couples a frozen DINOv2 ViT-L/14 (with registers) vision backbone
    with a CLIP-style text transformer.  The embedding dimension is **2048**,
    structured as a concatenation of two 1024-dim projections:

        embedding = [global_cls_projected (1024) | mean_patch_projected (1024)]

    Both image and text embeddings follow this layout, enabling simultaneous
    image-level retrieval (dot-product on the full 2048-dim vectors) and
    pixel-level alignment (dot-product on the second 1024-dim half only):

        text_features_for_patches = encode_text(text)[1024:]

    Loaded via PyTorch Hub — **not** HuggingFace Transformers — because the
    model is not (yet) on HuggingFace Hub.  This means ``torch.hub.load``
    clones the ``facebookresearch/dinov2`` repository on first use.

    Only one checkpoint is currently released:
        ``dinov2_vitl14_reg4_dinotxt_tet1280d20h24l``
        (DINOv2 ViT-L/14 with 4 registers + text transformer 1280d/20h/24l)
    """

    HUB_REPO = "facebookresearch/dinov2"
    DEFAULT_MODEL = "dinov2_vitl14_reg4_dinotxt_tet1280d20h24l"

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "cpu",
        cache_dir: str | None = None,
    ):
        self.device = torch.device(device)
        self.model_id = model_id

        # Load model via PyTorch Hub (clones the repo + downloads weights on first run).
        # torch.hub manages its own cache (TORCH_HOME, default ~/.cache/torch); when a
        # cache_dir is supplied (e.g. cfg.path.ckpt) redirect the hub cache there so
        # downloads land in the shared ckpt location instead. get_dir() in
        # _load_tokenizer() then resolves the cloned repo under the same dir.
        if cache_dir is not None:
            torch.hub.set_dir(cache_dir)
        self.model = (
            torch.hub.load(self.HUB_REPO, model_id, trust_repo=True)
            .to(self.device)
            .eval()
        )

        # The tokenizer is part of the dinov2 package, not exposed via hubconf.py.
        # After torch.hub.load the repo is cloned into the hub cache; we add
        # that path to sys.path and import from it directly.
        self._tokenizer = self._load_tokenizer()

        # Standard ImageNet eval preprocessing (same as dinov2.data.transforms).
        self._transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=self._IMAGENET_MEAN, std=self._IMAGENET_STD),
        ])

        # ViT-L/14 backbone: patch_size=14, trained at 224×224.
        self._patch_size = 14
        self._image_size = 224

        # Cache the class token across get_patch_tokens → encode_region calls.
        self._last_cls_token: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_tokenizer(self):
        """
        Import and return the dino.txt BPE tokenizer from the hub-cached repo.

        ``get_tokenizer()`` downloads the BPE vocabulary from fbaipublicfiles
        on first call and returns a ``Tokenizer`` instance.
        """
        hub_dir = torch.hub.get_dir()
        candidates = sorted(glob.glob(f"{hub_dir}/facebookresearch_dinov2_*"))
        if not candidates:
            raise RuntimeError(
                "dinov2 repo not found in PyTorch Hub cache.  "
                "The model must be loaded before the tokenizer."
            )
        dinov2_path = candidates[0]
        if dinov2_path not in sys.path:
            sys.path.insert(0, dinov2_path)
        from dinov2.hub.dinotxt import get_tokenizer  # noqa: PLC0415
        return get_tokenizer()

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

        The text embedding is structured to align with both image-level and
        patch-level features:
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

        Calls ``model.get_visual_class_and_patch_tokens`` which runs the full
        vision tower (backbone + head) and returns both the projected class token
        and projected patch tokens.  The class token is cached internally and
        used by ``encode_region`` to reconstruct the 2048-dim region embedding.

        Note: These 1024-dim patch embeddings occupy the *second half* of the
        joint embedding space.  For pixel-level text comparison use:
            ``encode_text(text)[1024:]``
        """
        pixel_values = self._to_tensor(image)
        with torch.no_grad():
            cls, patches = self.model.get_visual_class_and_patch_tokens(pixel_values)
        # Cache CLS for encode_region.
        self._last_cls_token = cls.squeeze(0).detach()
        return patches.squeeze(0)  # (num_patches, 1024)

    def encode_region(
        self, patch_tokens: torch.Tensor, indices: list[int]
    ) -> torch.Tensor:
        """
        Build a 2048-dim region embedding: ``[global_cls (1024) | region_mean (1024)]``.

        The global part reuses the class token from the last ``get_patch_tokens``
        call (it captures whole-image context).  The local part is the mean of
        the selected post-head patch embeddings.  This mirrors the structure of
        ``encode_image`` and is directly comparable to ``encode_text`` via
        dot-product / ``similarity``.

        Args:
            patch_tokens: (num_patches, 1024) from ``get_patch_tokens``.
            indices: Patch indices belonging to the region.

        Returns:
            L2-normalised tensor of shape (2048,).
        """
        region_part = patch_tokens[indices].mean(dim=0)  # (1024,)
        if self._last_cls_token is not None:
            global_part = self._last_cls_token
        else:
            global_part = torch.zeros_like(region_part)
        embedding = torch.cat([global_part, region_part])  # (2048,)
        return F.normalize(embedding, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """
        dino.txt calibrated score: logit_scale * dot.

        Same training objective as CLIP: a scaled dot-product over L2-normalised
        embeddings intended for softmax over a set of candidates.
        """
        dot = (a @ b).clamp(-1, 1)
        logit_scale = self.model.logit_scale.exp()
        return (logit_scale * dot).item()

    # ------------------------------------------------------------------
    # Low-level access for attention interventions
    # ------------------------------------------------------------------

    def get_vision_encoder(self):
        """Return the vision tower (backbone + head)."""
        return self.model.visual_model

    def preprocess(self, image: Image.Image) -> dict:
        """Return preprocessed image tensor in a dict on the correct device."""
        return {"pixel_values": self._to_tensor(image)}
