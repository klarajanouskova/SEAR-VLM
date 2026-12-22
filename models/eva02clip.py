"""EVA02-CLIP backbone wrapper (open_clip).

Two wrappers load the same EVA02-CLIP weights: this one (``EVA02CLIP``,
backbone alias ``eva02_b16``) provides only the ``crop`` readout, and
:mod:`models.eva_clip` (``EvaClip``, alias ``eva02_clip_base_16_224``) provides
region [CLS] pooling. The checkpoints and aliases of both are defined in
:mod:`models.eva02_checkpoints`, which also explains why the two share one
result label.

EVA02-CLIP-B/16 @224 (``merged2b_s8b_b131k``) is the frozen baseline of
SEAR-EVA-CLIP. The results table already
carries a ``base_EVA02-B-16`` row at region [CLS] pooling;
this wrapper exists so the ``crop`` readout — cut the region's box out of the
pixels and run the ordinary global image path — can be produced HERE, on the same
drivers that produced every other crop row in that table.

WHAT THIS WRAPPER IS FOR, AND WHAT IT IS NOT
--------------------------------------------
The region-grid and dense-bench crop rows need exactly three things from a
backbone: a batched global image encode, a batched text encode, and the logit
calibration to score them. Those are implemented here and were verified against
``open_clip``'s own forward.

:meth:`get_patch_tokens` / :meth:`encode_region` are implemented too — they are
the mechanical CLS-model readout (``norm``-ed trunk tokens, then the trunk's
projection head, mean-pooled), the same shape as ``CLIP.encode_region`` — but
NOTE that this is *not* the pooling behind the table's existing
``base_EVA02-B-16`` pooled row, which :mod:`models.eva_clip` produces.
Do not fill that row from here; a second producer for one row is how a column
silently ends up mixing two protocols. The configs shipped alongside this file
(``conf/eval/eva02_region*.yaml``, ``conf/eval/ovseg_gt_eva02.yaml``) declare
crop rows only.

PIXELS. open_clip's released preprocessing for this checkpoint is
shortest-side resize + centre crop, bicubic. The eval drivers here build their
own transform from :meth:`image_normalization` and their configured
``resize_mode`` — SQUASH on the region grid, because that shard's alpha rows
need image/mask pixel alignment. That is a deliberate protocol choice of the
shard, not a property of this backbone, and it is the SAME geometry the
neighbouring ``base_CLIP-B-16 · crop`` cells
were measured under, which is the comparison those columns exist for. The pixel
statistics are OpenAI-CLIP's, identical to both.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.base_vlm import BaseVLM
from models.eva02_checkpoints import EVA02_CHECKPOINTS

_log = logging.getLogger(__name__)

__all__ = ["EVA02CLIP"]


class EVA02CLIP(BaseVLM):
    """Wraps an open_clip EVA02-CLIP checkpoint (timm ``Eva`` trunk + CLIP text).

    Weights load through open_clip's hub path into ``cache_dir`` (i.e.
    ``cfg.path.ckpt``), where ``models--timm--eva02_*`` already lives — so a run
    on a machine with no network still resolves offline.
    """

    #: variant -> (open_clip model name, pretrained tag), shared with
    #: :class:`models.eva_clip.EvaClip`. B/16 is the variant the
    #: baseline rows use.
    _VARIANTS: dict[str, tuple[str, str]] = EVA02_CHECKPOINTS

    def __init__(
        self,
        variant: str = "b16",
        device: str = "cpu",
        cache_dir: str | None = None,
        torch_dtype=None,
    ):
        if variant not in self._VARIANTS:
            raise ValueError(
                f"Unknown EVA02-CLIP variant {variant!r}; choose from {sorted(self._VARIANTS)}."
            )
        import open_clip  # local: heavy import, and only this backbone needs it

        model_name, pretrained = self._VARIANTS[variant]
        self.variant = variant
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = torch.device(device)

        # Load on CPU and move ourselves, so the dtype cast below is applied to
        # fp32 weights (open_clip hands back fp16 for some CUDA loads).
        model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=cache_dir, device="cpu",
        )
        self._tokenizer = open_clip.get_tokenizer(model_name)

        if torch_dtype is not None:
            # Cast everything EXCEPT LayerNorm — the same rule as
            # models/alphaclip.py. The EVA trunk normalises in its input dtype,
            # and the eval paths feed it fp32 under autocast, so low-precision
            # LayerNorm params there desync from their input.
            model = model.to(torch_dtype)
            for m in model.modules():
                if isinstance(m, nn.LayerNorm):
                    m.float()
        self.model = model.to(self.device).eval()

        cfg = open_clip.get_model_preprocess_cfg(model)
        self._mean = list(cfg["mean"])
        self._std = list(cfg["std"])
        size = cfg["size"]
        self._image_size = int(size[0] if isinstance(size, (tuple, list)) else size)

        trunk = self.model.visual.trunk
        self._patch_size = int(trunk.patch_embed.patch_size[0])
        self._num_prefix_tokens = int(trunk.num_prefix_tokens)
        self._embed_dim = int(trunk.head.out_features)
        self._transform = self._build_transform(self._image_size)
        _log.info(
            "EVA02-CLIP %s (%s): %dpx / patch %d / embed %d",
            model_name, pretrained, self._image_size, self._patch_size, self._embed_dim,
        )

    @staticmethod
    def _build_transform(image_size: int) -> transforms.Compose:
        """SQUASH resize + OpenAI-CLIP stats — the geometry the eval shards use.

        Matches :func:`datasets.transforms.build_region_transform_stats`, so the
        pixels a region sees through this wrapper's single-image API and through
        the dense-eval pipeline agree. (open_clip's own released transform is
        shortest-resize + centre crop; see this module's header for why the
        shards do not use it.)
        """
        return transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                 std=(0.26862954, 0.26130258, 0.27577711)),
        ])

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
    def num_prefix_tokens(self) -> int:
        """Non-patch positions at the front of the trunk sequence (CLS = 1)."""
        return self._num_prefix_tokens

    @property
    def _live_device(self) -> torch.device:
        # Read off a live parameter: the load happens on CPU and the model is
        # moved afterwards, which leaves ``self.device`` stale on some paths.
        return next(self.model.parameters()).device

    def image_normalization(self) -> tuple[list[float], list[float]]:
        """Pixel ``(mean, std)`` — this backbone ships no HF processor.

        Read by :func:`datasets.transforms.vlm_norm_stats`, which every eval
        transform goes through.
        """
        return list(self._mean), list(self._std)

    def tokenize_text(self, texts: str | list[str], warn: bool = False) -> torch.Tensor:
        """CLIP BPE tokenisation (77-ctx, truncating) on the model's device."""
        if isinstance(texts, str):
            texts = [texts]
        return self._tokenizer(list(texts)).to(self._live_device).long()

    # ------------------------------------------------------------------
    # batched encoders (what the crop readout actually calls)
    # ------------------------------------------------------------------

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Un-normalised global image embeddings ``(B, D)`` for a pixel batch."""
        return self.model.encode_image(pixel_values, normalize=False)

    def text_features(self, texts: list[str]) -> torch.Tensor:
        """Un-normalised text embeddings ``(N, D)`` for a list of prompts."""
        return self.model.encode_text(self.tokenize_text(list(texts)), normalize=False)

    # ------------------------------------------------------------------
    # BaseVLM interface
    # ------------------------------------------------------------------

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """L2-normalised whole-image embedding ``(embed_dim,)``."""
        with torch.no_grad():
            feats = self.image_features(self._pixels(image))
        return F.normalize(feats, dim=-1).squeeze(0)

    def encode_text(self, text: str) -> torch.Tensor:
        """L2-normalised text embedding ``(embed_dim,)``."""
        with torch.no_grad():
            feats = self.text_features([text])
        return F.normalize(feats, dim=-1).squeeze(0)

    def get_patch_tokens(self, image: Image.Image) -> torch.Tensor:
        """Raw patch tokens ``(num_patches, width)`` from the trunk (no CLS).

        Post-``norm``, pre-projection (width space), NOT text-comparable — the
        counterpart of ``CLIP.get_patch_tokens``.
        """
        with torch.no_grad():
            tokens = self.model.visual.trunk.forward_features(self._pixels(image))
        return tokens.squeeze(0)[self._num_prefix_tokens:]

    def encode_region(self, patch_tokens: torch.Tensor, indices: list[int]) -> torch.Tensor:
        """Mean-pool selected patch tokens and project into the text space.

        The mechanical patch-index readout (``fc_norm`` + the trunk's projection
        head, the exact modules the CLS path uses), mirroring
        ``AlphaCLIP.encode_region``. It is NOT the pooling behind the table's
        ``base_EVA02-B-16 · MAP-head pooling`` row — see this module's header.
        """
        trunk = self.model.visual.trunk
        with torch.no_grad():
            region = trunk.head(trunk.fc_norm(patch_tokens[indices])).mean(dim=0)
        return F.normalize(region, dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """CLIP calibrated score: ``logit_scale * cos``."""
        dot = (a @ b).clamp(-1, 1)
        return (self.model.logit_scale.exp() * dot).item()

    def logit_calibration(self) -> tuple[float, float | None]:
        """CLIP-style logit scale, no bias."""
        return self.model.logit_scale.exp().item(), None

    def preprocess(self, image: Image.Image) -> dict:
        """Transform pixels as a dict of tensors on the model device (parity API)."""
        return {"pixel_values": self._pixels(image)}

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _pixels(self, image: Image.Image) -> torch.Tensor:
        return self._transform(image).unsqueeze(0).to(self._live_device)
