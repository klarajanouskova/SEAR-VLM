"""TextRegion (Xiao et al., TMLR 2025; arXiv:2505.23769) — training-free
text-aligned region tokens from a frozen image-text model.

The method reads a region embedding out of the backbone's OWN pooling
machinery, with the pooling attention replaced by the region mask:

- **CLIP** — run the trunk up to the input of the LAST block, take that
  block's per-patch VALUE features ``v_i``, and form the region token as the
  block's attention output under mask weights instead of attention scores:
  ``y_r = out_proj(Σ_i m_{r,i} · v_i)`` (soft weights, deliberately NOT
  normalised to sum 1), then the block's own MLP *without* the residual
  stream (``y_r + mlp(ln_2(y_r))``), then ``visual_projection(post_ln(·))``.
- **SigLIP2** — take the trunk output (post ``post_layernorm``) and read it
  through the MAP head with every key replaced by a constant, which makes the
  probe's softmax exactly UNIFORM over the region's member patches. Under
  uniform attention the multi-head output collapses (by linearity) to
  ``out_proj(v_proj(mean of member tokens))`` — the closed form implemented
  here; :mod:`tests.test_textregion` pins the equivalence against the literal
  masked-attention formulation. Membership is ``soft mask > 0`` (the official
  SigLIP path thresholds the soft mask into the attention mask). The MAP
  head's LN+MLP residual is NOT applied — the official implementation stops
  at the output projection for SigLIP2, and this port follows it.

Two published tricks, both config flags (:class:`TextRegionConfig`):

- **multi-resolution** — rescale the image to fit ``scale=(max_long,
  max_short)`` keeping aspect ratio, tile it into ``max(dim // input_size,
  1)`` crops per axis, encode every tile plus the squashed global view, and
  stitch a high-resolution feature grid as ``tile + global_blend ·
  upsample(global)`` (``global_blend`` is the official per-backbone constant:
  1.0 for CLIP, 0.5 for SigLIP2).
- **global-patch filter** — drop patches whose mean feature similarity to the
  regions containing them exceeds their similarity to the other regions by
  less than ``global_patch_threshold`` (such patches behave like global/sink
  tokens, not local evidence). The score is computed over the WHOLE region
  set of the call, so what the filter does depends on how many regions the
  benchmark presents together — with a single region the "outside" term is 0
  and the score degenerates to the raw in-region similarity.

Two deliberate divergences from the official code, both forced by the
fixed-cardinality embedder contract (one embedding per requested region):

- a region whose mask vanishes on the patch grid falls back to its box
  coverage, then to the single patch under the box centre (the official
  pipeline silently DROPS such regions);
- a region whose every patch is removed by the global-patch filter reverts to
  its unfiltered mask instead of being dropped.

Engines take the raw HF model + processor normalisation (the same shape as
:mod:`maskinversion.legrad`), so they are unit-testable on tiny synthetic
models; :func:`build_textregion` is the wrapper-facing entry point and the
single source of truth for which backbones have a recipe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from maskinversion.legrad import preprocess_image
from models.map_head import split_in_proj

__all__ = [
    "TextRegionConfig",
    "ClipTextRegion",
    "Siglip2TextRegion",
    "build_textregion",
]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TextRegionConfig:
    """Which of TextRegion's tricks run, and their (explicit) knobs.

    No silent defaults for the knobs that move published numbers: a config
    that turns a trick ON must state its parameter (``scale`` for
    multi-resolution, ``global_patch_threshold`` for the filter).
    ``tile_batch_size`` is a pure memory knob — it chunks the tile forwards
    and cannot move a number.
    """

    multi_resolution: bool
    global_patch_filter: bool
    scale: tuple[int, int] | None = None
    global_patch_threshold: float | None = None
    #: encode the squashed whole image alongside the tiles (official default;
    #: the official CLIP path exposes the same toggle).
    encode_global_image: bool = True
    tile_batch_size: int = 32

    def __post_init__(self):
        if self.multi_resolution:
            if self.scale is None:
                raise ValueError(
                    "TextRegionConfig: multi_resolution=True needs `scale` "
                    "(max_long, max_short) — the official default is (2016, 672)."
                )
            long_edge, short_edge = (int(s) for s in self.scale)
            if not long_edge >= short_edge > 0:
                raise ValueError(
                    f"TextRegionConfig: scale must be (max_long >= max_short > 0); "
                    f"got {tuple(self.scale)}."
                )
        if self.global_patch_filter and self.global_patch_threshold is None:
            raise ValueError(
                "TextRegionConfig: global_patch_filter=True needs "
                "`global_patch_threshold` — the official default is 0.07."
            )
        if int(self.tile_batch_size) < 1:
            raise ValueError("TextRegionConfig: tile_batch_size must be >= 1.")

    @classmethod
    def faithful(cls, *, scale, global_patch_threshold,
                 tile_batch_size: int = 32) -> "TextRegionConfig":
        """The paper's recipe: multi-resolution + global-patch filter."""
        return cls(
            multi_resolution=True, global_patch_filter=True,
            scale=(int(scale[0]), int(scale[1])),
            global_patch_threshold=float(global_patch_threshold),
            tile_batch_size=int(tile_batch_size),
        )

    @classmethod
    def plain(cls) -> "TextRegionConfig":
        """No tricks: ONE forward at the backbone's native input resolution —
        the readout alone, protocol-matched to the learnt readout columns."""
        return cls(multi_resolution=False, global_patch_filter=False)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #

def _rescale_size(w: int, h: int, scale: tuple[int, int]) -> tuple[int, int]:
    """mmcv ``imrescale`` semantics: fit (max_long, max_short), keep aspect.

    The factor may exceed 1 (small images are UPSCALED) — official behaviour.
    """
    max_long, max_short = scale
    f = min(max_long / max(w, h), max_short / min(w, h))
    return int(w * f + 0.5), int(h * f + 0.5)


def _box_coverage(box_xywh_norm, gh: int, gw: int) -> torch.Tensor:
    """``(gh, gw)`` fractional patch coverage of a normalised xywh box.

    Analytic per-cell overlap — the continuous limit of rasterise-then-
    bilinear-downsample, so a box region gets the same soft edges a mask gets
    from the interpolation path.
    """
    x, y, w, h = (float(v) for v in box_xywh_norm)
    x0, x1 = x * gw, (x + w) * gw
    y0, y1 = y * gh, (y + h) * gh
    cols = torch.arange(gw, dtype=torch.float32)
    rows = torch.arange(gh, dtype=torch.float32)
    col_cov = (torch.minimum(cols + 1, torch.tensor(x1)) -
               torch.maximum(cols, torch.tensor(x0))).clamp(0.0, 1.0)
    row_cov = (torch.minimum(rows + 1, torch.tensor(y1)) -
               torch.maximum(rows, torch.tensor(y0))).clamp(0.0, 1.0)
    return row_cov[:, None] * col_cov[None, :]


def _center_cell(box_xywh_norm, gh: int, gw: int) -> torch.Tensor:
    """``(gh, gw)`` one-hot at the patch under the box centre (last resort)."""
    x, y, w, h = (float(v) for v in box_xywh_norm)
    cy = min(max(int((y + h / 2.0) * gh), 0), gh - 1)
    cx = min(max(int((x + w / 2.0) * gw), 0), gw - 1)
    m = torch.zeros(gh, gw, dtype=torch.float32)
    m[cy, cx] = 1.0
    return m


def _filter_global_patches(tokens: torch.Tensor, masks: torch.Tensor,
                           threshold: float) -> torch.Tensor:
    """The global-patch filter, ported from the official readout functions.

    Per patch ``i``: mean cosine similarity (on the assembled token/value
    features) to the regions containing ``i`` minus the mean similarity to the
    regions not containing it; patches below ``threshold`` are zeroed in EVERY
    region's mask. A region left with no patches reverts to its unfiltered
    mask (the official code drops it — see the module docstring).
    """
    feats = F.normalize(tokens[0].float(), dim=-1)                    # (P, C)
    sim = feats @ feats.T                                             # (P, P)
    member = (masks > 0).float()                                      # (R, P)
    patch2region = (sim @ member.T) / member.sum(dim=1)               # (P, R)
    belong = (patch2region * member.T).sum(dim=1) / (member.sum(dim=0) + 1e-9)
    outside = ((patch2region * (1.0 - member.T)).sum(dim=1)
               / ((1.0 - member).sum(dim=0) + 1e-9))
    keep = ((belong - outside) >= threshold).to(masks.dtype)          # (P,)
    filtered = masks * keep[None, :]
    dead = filtered.sum(dim=1) <= 0
    if dead.any():
        filtered[dead] = masks[dead]
    return filtered


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #

class _TextRegionBase:
    """Shared plumbing; subclasses implement the two backbone-specific halves:
    ``_token_features`` (pixels → per-patch feature map) and ``_readout``
    (feature map + grid masks → region embeddings)."""

    #: weight of the upsampled global view in the multi-resolution blend —
    #: the official per-backbone constant (see subclasses).
    global_blend: float

    def __init__(self, hf_model, image_mean, image_std,
                 config: TextRegionConfig):
        self.hf = hf_model
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.config = config
        vision_cfg = hf_model.config.vision_config
        self.patch_size = int(vision_cfg.patch_size)
        self.input_size = int(vision_cfg.image_size)
        self.grid = self.input_size // self.patch_size

    @property
    def device(self) -> torch.device:
        """Where the backbone currently lives (models may move after init)."""
        return next(self.hf.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.hf.parameters()).dtype

    # -- public entry ------------------------------------------------------ #

    @torch.no_grad()
    def region_embeddings(self, image: Image.Image, rows) -> torch.Tensor:
        """``(R, D)`` L2-normalised float32 region embeddings.

        ``rows`` are the readout-axis geometry rows: ``(box_xywh_norm,
        mask_or_None, miss_flag)`` per region (see
        :func:`evaluation.dense.region_embedders._geometry`). Every row gets
        an embedding — see the module docstring for the two fallbacks that
        guarantee it.
        """
        if not len(rows):
            return torch.zeros(0, self._embed_dim(), device=self.device)
        tokens, grid_hw = self._token_grid(image)                 # (1, P, C)
        masks = self._grid_masks(rows, grid_hw)                   # (R, P)
        if self.config.global_patch_filter:
            masks = _filter_global_patches(
                tokens, masks, float(self.config.global_patch_threshold)
            )
        return self._readout(tokens, masks)

    # -- pixels → assembled feature grid ----------------------------------- #

    def _preprocess(self, view: Image.Image) -> torch.Tensor:
        return preprocess_image(
            view, self.input_size, self.image_mean, self.image_std
        )

    def _token_grid(self, image: Image.Image):
        """Assembled per-patch feature map ``((1, gh·gw, C), (gh, gw))``."""
        if not self.config.multi_resolution:
            px = self._preprocess(image).to(self.device, self.dtype)
            return self._token_features(px), (self.grid, self.grid)

        w0, h0 = image.size
        w, h = _rescale_size(w0, h0, tuple(self.config.scale))
        img = image.convert("RGB").resize((w, h), Image.BILINEAR)
        ch, cw = max(h // self.input_size, 1), max(w // self.input_size, 1)
        gh, gw = ch * self.grid, cw * self.grid

        views: list[Image.Image] = []
        if self.config.encode_global_image:
            views.append(img)
        # Tile layout as in the official code: ceil-sized tiles, edge tiles
        # shifted inward (never clipped), so every tile is exactly one crop of
        # (crop_h, crop_w) pixels squashed to the native input square.
        crop_h, crop_w = math.ceil(h / ch), math.ceil(w / cw)
        for yi in range(ch):
            for xi in range(cw):
                y2, x2 = min((yi + 1) * crop_h, h), min((xi + 1) * crop_w, w)
                y1, x1 = max(y2 - crop_h, 0), max(x2 - crop_w, 0)
                views.append(img.crop((x1, y1, x2, y2)))

        pixels = torch.cat([self._preprocess(v) for v in views])
        pixels = pixels.to(self.device, self.dtype)
        bs = int(self.config.tile_batch_size)
        feats = torch.cat([
            self._token_features(pixels[i : i + bs])
            for i in range(0, pixels.shape[0], bs)
        ])                                                     # (B, g·g, C)
        c = feats.shape[-1]
        maps = feats.permute(0, 2, 1).reshape(-1, c, self.grid, self.grid)

        if self.config.encode_global_image:
            base = F.interpolate(
                maps[:1].float(), size=(gh, gw), mode="bilinear"
            ).to(maps.dtype) * self.global_blend
            tiles = maps[1:]
        else:
            base = torch.zeros(1, c, gh, gw, device=maps.device, dtype=maps.dtype)
            tiles = maps
        i = 0
        for yi in range(ch):
            for xi in range(cw):
                base[:, :, yi * self.grid : (yi + 1) * self.grid,
                     xi * self.grid : (xi + 1) * self.grid] += tiles[i]
                i += 1
        return base.reshape(1, c, gh * gw).permute(0, 2, 1), (gh, gw)

    # -- region geometry → grid masks -------------------------------------- #

    def _grid_masks(self, rows, grid_hw) -> torch.Tensor:
        """``(R, gh·gw)`` soft masks in ``[0, 1]``; every row has support."""
        gh, gw = grid_hw
        out = torch.zeros(len(rows), gh * gw, dtype=torch.float32)
        for i, (box, mask, _miss) in enumerate(rows):
            if mask is not None:
                m = torch.as_tensor(np.asarray(mask), dtype=torch.float32)
                m = F.interpolate(
                    m[None, None], size=(gh, gw), mode="bilinear"
                )[0, 0].clamp_(0.0, 1.0)
            else:
                m = _box_coverage(box, gh, gw)
            if m.sum() <= 0:
                m = _box_coverage(box, gh, gw)
            if m.sum() <= 0:
                m = _center_cell(box, gh, gw)
            out[i] = m.reshape(-1)
        return out.to(self.device)

    # -- backbone-specific halves ------------------------------------------ #

    def _embed_dim(self) -> int:
        raise NotImplementedError

    def _token_features(self, pixels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _readout(self, tokens: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ClipTextRegion(_TextRegionBase):
    """TextRegion on HF ``CLIPModel`` — the last-block value recipe."""

    global_blend = 1.0

    @classmethod
    def from_wrapper(cls, vlm, config: TextRegionConfig) -> "ClipTextRegion":
        proc = vlm.processor.image_processor
        return cls(vlm.model, proc.image_mean, proc.image_std, config)

    def _embed_dim(self) -> int:
        return int(self.hf.config.projection_dim)

    def _token_features(self, pixels: torch.Tensor) -> torch.Tensor:
        """Last-block VALUE features of the patch tokens, ``(B, g·g, D)``.

        The value path applies the last encoder layer's ``layer_norm1`` and
        ``v_proj`` to the sequence ENTERING that layer, then drops the CLS row.
        The entering sequence is captured with a forward pre-hook —
        ``CLIPModel.vision_model`` is the bare inner transformer, whose
        ``output_hidden_states`` recording TF5 does not expose (the same
        constraint :mod:`maskinversion.legrad` documents and hooks around).
        """
        vm = self.hf.vision_model
        layer = vm.encoder.layers[-1]
        captured: dict[str, torch.Tensor] = {}

        def _grab(_module, args, kwargs):
            captured["h"] = args[0] if args else kwargs["hidden_states"]

        handle = layer.register_forward_pre_hook(_grab, with_kwargs=True)
        try:
            vm(pixel_values=pixels)
        finally:
            handle.remove()
        return layer.self_attn.v_proj(layer.layer_norm1(captured["h"]))[:, 1:]

    def _readout(self, tokens: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """``out_proj(m_r @ V)`` → last-block MLP (no input residual) →
        ``post_layernorm`` → ``visual_projection`` → L2-normalise.

        The mask weights are soft and NOT normalised to sum 1, and the block's
        residual stream is dropped — both exactly as in the official readout.
        """
        vm = self.hf.vision_model
        layer = vm.encoder.layers[-1]
        y = layer.self_attn.out_proj(masks.to(tokens.dtype) @ tokens[0])
        y = y + layer.mlp(layer.layer_norm2(y))
        z = self.hf.visual_projection(vm.post_layernorm(y))
        return F.normalize(z.float(), dim=-1)


class Siglip2TextRegion(_TextRegionBase):
    """TextRegion on HF ``SiglipModel`` (v1/v2) — the MAP-head recipe."""

    global_blend = 0.5

    @classmethod
    def from_wrapper(cls, vlm, config: TextRegionConfig) -> "Siglip2TextRegion":
        proc = getattr(vlm.processor, "image_processor", vlm.processor)
        return cls(vlm.model, proc.image_mean, proc.image_std, config)

    def _embed_dim(self) -> int:
        return int(self.hf.config.vision_config.hidden_size)

    def _token_features(self, pixels: torch.Tensor) -> torch.Tensor:
        """Trunk output after ``post_layernorm`` (pre-head), ``(B, g·g, D)``."""
        return self.hf.vision_model(pixel_values=pixels).last_hidden_state

    def _readout(self, tokens: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """Uniform-attention MAP readout: ``out_proj(v_proj(mean over members))``.

        The closed form of the official masked pool (constant keys → uniform
        softmax over ``mask > 0`` members; the mean commutes with the value
        projection). The MAP head's LN+MLP residual is deliberately NOT
        applied — the official SigLIP2 readout stops at the output projection.
        """
        attn = self.hf.vision_model.head.attention
        *_, w_v, b_v = split_in_proj(attn.in_proj_weight, attn.in_proj_bias)
        member = (masks > 0).to(tokens.dtype)
        member = member / member.sum(dim=1, keepdim=True)
        pooled = member @ tokens[0]                              # (R, D)
        y = attn.out_proj(F.linear(pooled, w_v, b_v))
        return F.normalize(y.float(), dim=-1)


def build_textregion(vlm, config: TextRegionConfig):
    """Engine for a BaseVLM wrapper: :class:`CLIP` or :class:`SigLIP2` (v1/v2).

    The single source of truth for which backbones have a TextRegion recipe —
    the capability probe in :mod:`evaluation.dense.region_embedders` mirrors
    this dispatch, and :class:`~models.alphaclip.AlphaCLIP` (a ``BaseVLM``, not
    a ``CLIP``) is deliberately not one.
    """
    from models.clip import CLIP          # deferred: keeps the import graph light
    from models.siglip2 import SigLIP2

    if isinstance(vlm, CLIP):
        return ClipTextRegion.from_wrapper(vlm, config)
    if isinstance(vlm, SigLIP2):
        return Siglip2TextRegion.from_wrapper(vlm, config)
    raise TypeError(f"No TextRegion recipe for wrapper type {type(vlm).__name__}")
