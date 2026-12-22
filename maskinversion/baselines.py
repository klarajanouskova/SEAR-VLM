"""Zero-shot region-embedding baselines from the MaskInversion paper.

Reimplements the training-free baselines that MaskInversion (Bousselham et
al., "MaskInversion: Localized Embeddings via Optimization of Explainability
Maps", arXiv:2407.20034) compares against in Table 1: mask/region embeddings
obtained *without* any learned inversion, by manipulating the input image or
selecting patch tokens before a single forward pass through an off-the-shelf
VLM (``BaseVLM`` — SigLIP2, CLIP, ...).

Every baseline shares the signature ``(model, image, mask) -> torch.Tensor``,
takes a binary mask at the image's own resolution (``H, W = image.height,
image.width``), and returns an L2-normalised 1-D embedding living in the same
space as ``model.encode_text``. This uniformity is what lets ``BASELINES``
(a ``name -> callable`` registry) be iterated over by a demo/eval script.

Baselines implemented here:

* ``global_embedding`` — no localisation at all; the plain global image
  embedding. Included only so the method grid has a "no region info"
  reference point (MaskInversion Table 1, "Global").
* ``crop`` — crop to the (optionally context-expanded) mask bounding box and
  re-encode (MaskInversion Table 1, "Crop").
* ``masked_crop`` — paint the background with the processor's mean pixel
  colour, crop to bbox, re-encode. The strongest simple baseline in the paper
  (MaskInversion Table 1, "Masked Crop").
* ``fgvp_blur`` — Fine-Grained Visual Prompting's "reverse blur": keep the
  masked region sharp, Gaussian-blur everything else (Yang et al.,
  "Fine-Grained Visual Prompting", NeurIPS 2023).
* ``red_circle`` — draw a red ellipse around the region (Shtedritski et al.,
  "What does CLIP know about a red circle? Visual prompt engineering for
  VLMs", ICCV 2023). Relies on a CLIP-specific training-data bias (red
  circles drawing viewer attention in captioned web images) and is expected
  to transfer poorly to SigLIP2, which was not trained on such data.
* ``masked_pool`` — the RIS-analog: select patch tokens whose footprint
  overlaps the mask above a threshold and pool them through the model's own
  region head (MaskInversion Table 1, "Mask Pooling" / attention masking).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

from pooling.crop_pooling import crop_embed
from regions.patch_mapping import InputGeometry, mask_to_patch_indices

MaskLike = "np.ndarray | torch.Tensor"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _to_mask_array(mask) -> np.ndarray:
    """Convert a numpy array or torch tensor mask to a 2-D boolean array."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2-D (H, W); got shape {arr.shape}")
    return arr.astype(bool)


def _nonempty_mask_array(mask) -> np.ndarray:
    """``_to_mask_array`` plus the fail-fast empty-mask check every baseline needs."""
    arr = _to_mask_array(mask)
    if not arr.any():
        raise ValueError("mask is empty (no foreground pixels)")
    return arr


def _mask_bbox(mask) -> tuple[int, int, int, int]:
    """Pixel bounding box ``(x1, y1, x2, y2)`` of the foreground of *mask*.

    ``x2``/``y2`` are exclusive, matching ``regions.bbox.crop_to_bbox`` /
    ``PIL.Image.crop`` conventions. Raises ``ValueError`` if *mask* has no
    foreground pixels.
    """
    arr = _nonempty_mask_array(mask)
    rows = np.flatnonzero(np.any(arr, axis=1))
    cols = np.flatnonzero(np.any(arr, axis=0))
    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    x1, x2 = int(cols[0]), int(cols[-1]) + 1
    return x1, y1, x2, y2


def _expand_bbox(
    bbox: tuple[int, int, int, int], context: float, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Expand *bbox* by *context* fraction of its width/height per side.

    Clamped to ``(0, 0, W, H)`` where ``size = (W, H)`` is the image size.
    ``context=0.0`` is an identity transform.
    """
    x1, y1, x2, y2 = bbox
    w, h = size
    dx = context * (x2 - x1)
    dy = context * (y2 - y1)
    nx1 = max(0, round(x1 - dx))
    ny1 = max(0, round(y1 - dy))
    nx2 = min(w, round(x2 + dx))
    ny2 = min(h, round(y2 + dy))
    return nx1, ny1, nx2, ny2


def _processor_mean_fill(model) -> tuple[int, int, int]:
    """Processor's pixel-normalisation mean, scaled to a ``[0, 255]`` RGB fill.

    Backbone-specific: OpenAI-CLIP's ImageNet-style mean is ~``(123, 117,
    104)``; SigLIP/SigLIP2 use a flat ``(128, 128, 128)`` mean. Painting
    background pixels this colour makes them normalise to ~0 under the
    model's own preprocessing.
    """
    mean = model.processor.image_processor.image_mean
    return tuple(round(float(m) * 255) for m in mean)


def _apply_mean_fill(image: Image.Image, mask, fill: tuple[int, int, int]) -> Image.Image:
    """Replace background (``mask == 0``) pixels of *image* with flat colour *fill*.

    Pure pixel-manipulation helper factored out of ``masked_crop`` so it can
    be unit-tested directly without a real backbone.
    """
    mask_arr = _to_mask_array(mask)
    arr = np.array(image.convert("RGB"))
    if arr.shape[:2] != mask_arr.shape:
        raise ValueError(
            f"mask shape {mask_arr.shape} does not match image size "
            f"{(image.height, image.width)}"
        )
    arr = arr.copy()
    arr[~mask_arr] = fill
    return Image.fromarray(arr, mode="RGB")


def _fgvp_composite(image: Image.Image, mask, blur_radius: float) -> Image.Image:
    """FGVP "reverse blur": sharp original inside the mask, blurred outside.

    Pure pixel-manipulation helper factored out of ``fgvp_blur`` for direct
    unit testing.
    """
    mask_arr = _nonempty_mask_array(mask)
    rgb = image.convert("RGB")
    blurred = rgb.filter(ImageFilter.GaussianBlur(blur_radius))
    mask_img = Image.fromarray((mask_arr.astype(np.uint8) * 255), mode="L")
    # Image.composite keeps `image1` where mask==255 and `image2` where mask==0.
    return Image.composite(rgb, blurred, mask_img)


def _draw_red_circle(
    image: Image.Image, mask, width_frac: float, color: tuple[int, int, int]
) -> Image.Image:
    """Draw a red ellipse outline inscribed in the (slightly expanded) mask bbox.

    Pure pixel-manipulation helper factored out of ``red_circle`` for direct
    unit testing.
    """
    bbox = _mask_bbox(mask)
    expanded = _expand_bbox(bbox, 0.1, image.size)
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = max(2, round(width_frac * max(image.size)))
    draw.ellipse(expanded, outline=color, width=width)
    return canvas


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def global_embedding(model, image: Image.Image) -> torch.Tensor:
    """No localisation — the plain global image embedding.

    Trivial, but included so the baseline grid is uniform (MaskInversion
    Table 1, "Global"). Ignores any region information.
    """
    return model.encode_image(image)


def crop(model, image: Image.Image, mask, context: float = 0.0) -> torch.Tensor:
    """Bbox-crop the mask (optionally context-expanded) and re-encode.

    MaskInversion paper baseline ("Crop"): re-encodes a tight crop of the
    region through the full model, discarding all context outside the box.

    Args:
        context: Fraction of the bbox width/height to pad on each side
            before cropping, clamped to the image bounds. ``0.0`` = tight
            bbox (no context).
    """
    bbox = _mask_bbox(mask)
    expanded = _expand_bbox(bbox, context, image.size)
    return crop_embed(model, image, expanded)


def masked_crop(
    model,
    image: Image.Image,
    mask,
    crop_to_bbox: bool = True,
    context: float = 0.0,
) -> torch.Tensor:
    """Paint the background with the processor's mean pixel colour, then encode.

    MaskInversion paper baseline ("Masked Crop") — the strongest simple
    baseline in the paper. Background (``mask == 0``) pixels are replaced by
    the processor's own normalisation mean (scaled to ``[0, 255]`` and
    rounded), so they contribute ~0 signal after the model's own pixel
    normalisation. The fill colour is backbone-specific: OpenAI-CLIP's mean
    is ~``(123, 117, 104)``; SigLIP2's is ``(128, 128, 128)``.

    Args:
        crop_to_bbox: If True, crop to the (context-expanded) mask bbox after
            filling, like ``crop``. If False, encode the full masked image.
        context: Bbox context expansion fraction, only used when
            ``crop_to_bbox`` is True.
    """
    mask_arr = _nonempty_mask_array(mask)
    fill = _processor_mean_fill(model)
    filled = _apply_mean_fill(image, mask_arr, fill)
    if crop_to_bbox:
        bbox = _mask_bbox(mask_arr)
        expanded = _expand_bbox(bbox, context, image.size)
        return crop_embed(model, filled, expanded)
    return model.encode_image(filled)


def fgvp_blur(model, image: Image.Image, mask, blur_radius: float = 10.0) -> torch.Tensor:
    """Fine-Grained Visual Prompting "reverse blur" baseline.

    Yang et al., "Fine-Grained Visual Prompting", NeurIPS 2023. Keeps the
    masked region pixel-identical to the original and Gaussian-blurs
    everything else, then encodes the *full* composited image (context is
    kept, just defocused).
    """
    composite = _fgvp_composite(image, mask, blur_radius)
    return model.encode_image(composite)


def red_circle(
    model,
    image: Image.Image,
    mask,
    width_frac: float = 0.01,
    color: tuple[int, int, int] = (255, 0, 0),
) -> torch.Tensor:
    """"Red circle" visual-prompt baseline.

    Shtedritski et al., "What does CLIP know about a red circle? Visual
    prompt engineering for vision-language models", ICCV 2023. Draws a red
    ellipse outline inscribed in the (~10%-expanded) mask bbox on a copy of
    the full image, then encodes it. This relies on a bias specific to
    OpenAI-CLIP's web-scraped training data (captioned images that draw
    attention to a region with a red circle/arrow); it is expected to
    transfer poorly to SigLIP2, which was not trained on such data.
    """
    canvas = _draw_red_circle(image, mask, width_frac, color)
    return model.encode_image(canvas)


def masked_pool(model, image: Image.Image, mask, threshold: float = 0.5) -> torch.Tensor:
    """RIS-analog masked attention pooling over patch tokens.

    MaskInversion paper baseline ("Mask Pooling"): a single full-image
    forward pass, then pool only the patch tokens whose footprint overlaps
    the mask above *threshold* (resized to the model's input grid) through
    the model's own region head (``encode_region``) — no re-cropping, no
    pixel manipulation.

    The mask→grid mapping goes through the processor's own input geometry
    (:class:`regions.patch_mapping.InputGeometry`): squash for SigLIP-family
    processors (unchanged historical behaviour), shortest-edge resize +
    center crop for CLIP-style processors — so the pooled patch bag lives in
    the coordinate frame of the pixels ``get_patch_tokens`` actually encodes.

    Raises:
        ValueError: If *mask* is empty, or if no patch survives thresholding
            (including a mask that falls entirely outside a center crop).
    """
    mask_arr = _nonempty_mask_array(mask)
    geometry = InputGeometry.from_image_processor(
        model.processor.image_processor, model.image_size
    )
    indices = mask_to_patch_indices(
        mask_arr, model.image_size, model.patch_size, threshold=threshold,
        geometry=geometry,
    )
    if not indices:
        raise ValueError(
            "no patch tokens survive mask thresholding "
            f"(threshold={threshold}); mask region too small or diffuse"
        )
    patch_tokens = model.get_patch_tokens(image)
    return model.encode_region(patch_tokens, indices)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BASELINES: dict[str, Callable[..., torch.Tensor]] = {
    "global": lambda model, image, mask: global_embedding(model, image),
    "crop": crop,
    "masked_crop": masked_crop,
    "fgvp_blur": fgvp_blur,
    "red_circle": red_circle,
    "masked_pool": masked_pool,
}
