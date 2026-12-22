"""Alpha-CLIP backbone wrapper.

Alpha-CLIP (Sun et al., CVPR 2024, https://github.com/SunzeY/AlphaCLIP) is an
OpenAI-CLIP visual encoder augmented with a parallel ``conv1_alpha`` patch-embed
that ingests a soft region mask (an "alpha" channel) alongside the RGB image, so
the model can be *pointed* at a region while still seeing the whole frame. The
text tower is CLIP's, untouched.

This wrapper loads the released **full-finetune** checkpoints (``*_fultune_*``)
through the vendored :mod:`models._alpha_clip` package. Two ways to use it:

* **Whole-image** (this file's default, and what the classification eval needs):
  feed an all-foreground alpha, i.e. Alpha-CLIP behaves as a drop-in CLIP whose
  visual encoder was GRIT-finetuned. Directly comparable to the ``clip_large_336``
  backbone — same OpenAI-CLIP text tower, same 336px/patch-14 grid, same pixel
  normalisation — so the only moving parts are the finetuned visual weights and
  the alpha channel.
* **Region** (:meth:`encode_region_with_mask`): pass a real per-pixel mask to use
  Alpha-CLIP as intended.

The alpha channel is normalised the way Alpha-CLIP trained it: a binary mask in
``[0, 1]`` standardised by ``Normalize(mean=0.5, std=0.26)``. An all-foreground
mask is therefore the constant ``(1 - 0.5) / 0.26`` (:data:`ALPHA_FOREGROUND`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor

from models import _alpha_clip as alpha_clip
from models.base_vlm import BaseVLM

_log = logging.getLogger(__name__)

#: Alpha-channel standardisation used by Alpha-CLIP (Normalize(0.5, 0.26) on a
#: binary [0,1] mask). Foreground (mask=1) maps to this constant; background
#: (mask=0) to ``-0.5/0.26``.
ALPHA_MEAN = 0.5
ALPHA_STD = 0.26
ALPHA_FOREGROUND = (1.0 - ALPHA_MEAN) / ALPHA_STD
ALPHA_BACKGROUND = (0.0 - ALPHA_MEAN) / ALPHA_STD


class AlphaCLIP(BaseVLM):
    """Wraps the vendored Alpha-CLIP model (OpenAI-CLIP + alpha patch-embed).

    ``variant`` selects the backbone + its released checkpoint. The alpha
    checkpoint is expected under ``<cache_dir>/alphaclip/<filename>`` (download
    it with ``scripts/download/alphaclip_ckpt.py``); the base OpenAI-CLIP weights
    (text tower + init) are fetched by the vendored loader into
    ``<cache_dir>/clip`` on first use.
    """

    #: variant -> (alpha model name, HF processor id for pixel stats/size,
    #: released full-finetune checkpoint filename, Google-Drive file id).
    _VARIANTS: dict[str, dict] = {
        # ViT-L/14 @ 336px, GRIT-20M full finetune — matches the ``clip_large_336``
        # baseline (openai/clip-vit-large-patch14-336) grid-for-grid.
        "l14_336": {
            "alpha_name": "ViT-L/14@336px",
            "processor_id": "openai/clip-vit-large-patch14-336",
            "ckpt_filename": "clip_l14_336_grit20m_fultune_4xe.pth",
            "gdrive_id": "1dUq1deeLcou26RuxZbBG57m2ALPWev6-",
        },
        # ViT-B/16 @ 224px, GRIT-20M full finetune — the backbone MaskInversion
        # (arXiv:2407.20034) Table 2 reports its AlphaCLIP* baseline on.
        "b16": {
            "alpha_name": "ViT-B/16",
            "processor_id": "openai/clip-vit-base-patch16",
            "ckpt_filename": "clip_b16_grit20m_fultune_2xe.pth",
            "gdrive_id": "1cj3cYwrzBivx0h0NzSjlCg9HAd5aTkDW",
        },
        # ViT-L/14 @ 224px, GRIT-20M full finetune.
        "l14": {
            "alpha_name": "ViT-L/14",
            "processor_id": "openai/clip-vit-large-patch14",
            "ckpt_filename": "clip_l14_grit20m_fultune_2xe.pth",
            "gdrive_id": "1WykuBYWePriCVeW5lOwBsgxgeBMzb1nd",
        },
    }

    def __init__(
        self,
        variant: str = "l14_336",
        device: str = "cpu",
        cache_dir: str | None = None,
        torch_dtype=None,
    ):
        if variant not in self._VARIANTS:
            raise ValueError(
                f"Unknown Alpha-CLIP variant {variant!r}; "
                f"choose from {sorted(self._VARIANTS)}."
            )
        spec = self._VARIANTS[variant]
        self.variant = variant
        self.device = torch.device(device)

        ckpt_path = self._resolve_ckpt(spec, cache_dir)
        # Base OpenAI-CLIP weights (text tower + non-alpha init) land here; the
        # alpha checkpoint overwrites the whole visual tower afterwards.
        clip_root = str(Path(cache_dir) / "clip") if cache_dir else None

        # Load on CPU (the vendored loader returns fp32 there; on CUDA it would
        # hand back fp16 params), then cast ourselves.
        model, _ = alpha_clip.load(
            spec["alpha_name"],
            alpha_vision_ckpt_pth=str(ckpt_path),
            device="cpu",
            download_root=clip_root,
        )
        model = model.float()
        if torch_dtype is not None:
            # Cast EVERYTHING EXCEPT LayerNorm. Alpha-CLIP's LayerNorm
            # force-upcasts its *input* to fp32 (the OpenAI-CLIP design), so
            # low-precision params there desync from that fp32 input and raise
            # "expected scalar type Float but found BFloat16". This mirrors
            # upstream ``convert_weights``, which likewise converts only
            # Conv/Linear/attention and leaves every LayerNorm in fp32.
            model = model.to(torch_dtype)
            for m in model.modules():
                if isinstance(m, nn.LayerNorm):
                    m.float()
        self.model = model.to(self.device).eval()

        # HF processor drives the eval transform (pixel mean/std + size) and the
        # single-image API. Its normalisation == OpenAI-CLIP's, i.e. exactly what
        # the alpha visual tower expects, so pixels are shared with clip_large_336.
        self.processor = CLIPProcessor.from_pretrained(spec["processor_id"], cache_dir=cache_dir)

        visual = self.model.visual
        self._patch_size = int(visual.conv1.kernel_size[0])
        self._image_size = int(visual.input_resolution)
        self._embed_dim = int(visual.proj.shape[1])

    @classmethod
    def _resolve_ckpt(cls, spec: dict, cache_dir: str | None) -> Path:
        root = Path(cache_dir) / "alphaclip" if cache_dir else Path("~/.cache/alphaclip").expanduser()
        ckpt_path = root / spec["ckpt_filename"]
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Alpha-CLIP checkpoint not found: {ckpt_path}\n"
                f"Download it with:\n"
                f"    python scripts/download/alphaclip_ckpt.py variant={{...}}\n"
                f"or manually via gdown (id={spec['gdrive_id']!r}) into {root}/."
            )
        return ckpt_path

    # ------------------------------------------------------------------
    # dims / helpers
    # ------------------------------------------------------------------

    @property
    def patch_size(self) -> int:
        return self._patch_size

    @property
    def image_size(self) -> int:
        return self._image_size

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def _live_device(self) -> torch.device:
        # Read off a live parameter: load happens on CPU and the model is moved
        # afterwards, which leaves ``self.device`` stale on the finetune path.
        return next(self.model.parameters()).device

    def whole_image_alpha(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """All-foreground alpha ``(B, 1, H, W)`` matching ``pixel_values``.

        Uses Alpha-CLIP as a plain (region-agnostic) CLIP: the mask says "the
        whole frame is the region of interest".
        """
        b, _, h, w = pixel_values.shape
        return pixel_values.new_full((b, 1, h, w), ALPHA_FOREGROUND)

    def alpha_from_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Standardise a soft ``[0, 1]`` mask ``(B, 1, H, W)`` into an alpha map.

        ``mask`` must already be at the model's input resolution.
        """
        return (mask - ALPHA_MEAN) / ALPHA_STD

    def tokenize_text(self, texts: str | list[str]) -> torch.Tensor:
        """CLIP BPE tokenisation (77-ctx, truncating) on the model's device."""
        if isinstance(texts, str):
            texts = [texts]
        return alpha_clip.tokenize(texts, truncate=True).to(self._live_device).long()

    # ------------------------------------------------------------------
    # BaseVLM interface
    # ------------------------------------------------------------------

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """L2-normalised whole-image embedding ``(embed_dim,)`` (all-foreground alpha)."""
        pixel_values = self._pixels(image)
        alpha = self.whole_image_alpha(pixel_values)
        with torch.no_grad():
            feats = self.model.encode_image(pixel_values, alpha)  # (1, D)
        return F.normalize(feats, dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """L2-normalised text embedding ``(embed_dim,)``."""
        tokens = self.tokenize_text([text])
        with torch.no_grad():
            feats = self.model.encode_text(tokens)  # (1, D)
        return F.normalize(feats, dim=-1).squeeze(0)

    def encode_region_with_mask(
        self, image: Image.Image, mask: torch.Tensor
    ) -> torch.Tensor:
        """Alpha-CLIP's *native* region path: re-encode the image with ``mask``.

        Args:
            image: source PIL image.
            mask: soft ``[0, 1]`` region mask ``(H, W)`` or ``(1, H, W)`` at the
                ORIGINAL image resolution; it is resized to the model input.

        Returns:
            L2-normalised region embedding ``(embed_dim,)``.
        """
        pixel_values = self._pixels(image)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        mask = mask.unsqueeze(0).float().to(pixel_values.device)  # (1,1,h,w)
        mask = F.interpolate(mask, size=pixel_values.shape[-2:], mode="bilinear", align_corners=False)
        alpha = self.alpha_from_mask(mask)
        with torch.no_grad():
            feats = self.model.encode_image(pixel_values, alpha)
        return F.normalize(feats, dim=-1).squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """Raw patch tokens ``(num_patches, width)`` from the visual tower (no CLS).

        Pre-projection (width space), NOT text-comparable — the counterpart of
        ``CLIP.get_patch_tokens``. Uses an all-foreground alpha.
        """
        pixel_values = self._pixels(image)
        alpha = self.whole_image_alpha(pixel_values)
        with torch.no_grad():
            tokens = self._visual_tokens(pixel_values, alpha)  # (1, 1+N, width)
        return tokens.squeeze(0)[1:]

    def encode_region(self, patch_tokens: torch.Tensor, indices: list[int]) -> torch.Tensor:
        """Mean-pool selected patch tokens and project to the text space.

        The patch-index region readout (mask reduced to a set of patches),
        mirroring ``CLIP.encode_region`` — ``ln_post`` then the visual projection,
        averaged. For Alpha-CLIP's soft-mask region path use
        :meth:`encode_region_with_mask` instead.
        """
        visual = self.model.visual
        with torch.no_grad():
            tokens = visual.ln_post(patch_tokens[indices])
            region = (tokens @ visual.proj).mean(dim=0)
        return F.normalize(region, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """CLIP calibrated score: ``logit_scale * cos``."""
        dot = (a @ b).clamp(-1, 1)
        return (self.model.logit_scale.exp() * dot).item()

    def logit_calibration(self) -> tuple[float, float | None]:
        """CLIP-style logit scale, no bias."""
        return self.model.logit_scale.exp().item(), None

    def preprocess(self, image: Image.Image) -> dict:
        """Processor pixels as a dict of tensors on the model device (parity API)."""
        return {"pixel_values": self._pixels(image)}

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _pixels(self, image: Image.Image) -> torch.Tensor:
        inputs = self._processor_to_tensors(images=image)
        return inputs["pixel_values"].to(self._live_device)

    def _visual_tokens(self, pixel_values: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Full token sequence ``(B, 1+N, width)`` after the visual transformer,
        before ``ln_post``/projection — mirrors ``VisionTransformer.forward``."""
        v = self.model.visual
        dtype = v.conv1.weight.dtype
        x = v.conv1(pixel_values.type(dtype))
        x = x + v.conv1_alpha(alpha.type(dtype))
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # (B, N, width)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(
            x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device
        )
        x = torch.cat([cls, x], dim=1)
        x = x + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = v.transformer(x)
        return x.permute(1, 0, 2)  # LND -> NLD, (B, 1+N, width)
