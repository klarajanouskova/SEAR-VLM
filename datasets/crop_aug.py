"""Random-crop data augmentation for OWL-style detection batches.

"Use only a *part* of the full image, sometimes": with probability ``prob`` a
random sub-window of an image is cropped out and resized back to the model's
square frame; the image's GT boxes are mapped into the crop, clipped to it, and
any box left less than ``min_visibility`` visible is dropped. With probability
``1 - prob`` the image (and its boxes) pass through unchanged.

Why operate on the already-resized tensor
-----------------------------------------
The detection transform (``build_region_transform``) is a deterministic square
resize → ``(3, S, S)`` and the collator keeps boxes as image-normalised
``cxcywh``. Cropping a *normalised* window of that square tensor and resizing it
back to ``S×S`` is — up to interpolation — identical to cropping the source
image, and leaves boxes in the same normalised frame. So this augmentation slots
into the existing collator without disturbing the PIL pipeline or the box
bookkeeping: feed it a ``(3, S, S)`` tensor + ``(N, 4)`` cxcywh boxes, get back a
cropped tensor + the surviving boxes (+ the indices kept, so the caller can
filter parallel per-box lists like query ids / labels).

The geometry is split into pure functions (``sample_crop_window``,
``crop_boxes_cxcywh``, ``crop_resize_tensor``) so the box math is unit-testable
without a backbone. Randomness is drawn from a caller-supplied RNG (defaults to
the global :mod:`random`, which the DataLoader ``worker_init_fn`` re-seeds
per-worker), so augmentation is reproducible under the project's seeding.
"""
from __future__ import annotations

import math
import random as _random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from util.boxes import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh

# A box smaller than this normalised area is treated as degenerate (avoids a
# divide-by-zero when computing its visible fraction).
_MIN_BOX_AREA = 1e-8


def sample_crop_window(
    rng,
    *,
    min_scale: float,
    max_scale: float,
    min_aspect: float,
    max_aspect: float,
    max_tries: int = 10,
) -> tuple[float, float, float, float]:
    """Sample a normalised crop window ``(u0, v0, u1, v1)`` in ``[0, 1]``.

    RandomResizedCrop-style: pick a target area fraction in
    ``[min_scale, max_scale]`` and an aspect ratio (``w/h``) log-uniformly in
    ``[min_aspect, max_aspect]``, derive the window side lengths, and place the
    window at a uniformly random position. Retries up to ``max_tries`` if an
    extreme aspect ratio pushes a side past the image; the fallback is a
    centred square of the (clamped) target area, so a window is always returned.
    """
    for _ in range(max_tries):
        scale = rng.uniform(min_scale, max_scale)
        aspect = math.exp(rng.uniform(math.log(min_aspect), math.log(max_aspect)))
        cw = math.sqrt(scale * aspect)
        ch = math.sqrt(scale / aspect)
        if cw <= 1.0 and ch <= 1.0:
            u0 = rng.uniform(0.0, 1.0 - cw)
            v0 = rng.uniform(0.0, 1.0 - ch)
            return (u0, v0, u0 + cw, v0 + ch)
    # Fallback: centred square of the target area (clamped to the image).
    side = min(1.0, math.sqrt(min(max_scale, 1.0)))
    off = 0.5 * (1.0 - side)
    return (off, off, off + side, off + side)


def crop_boxes_cxcywh(
    boxes_cxcywh: torch.Tensor,
    window: tuple[float, float, float, float],
    min_visibility: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map ``cxcywh`` boxes into a crop window; clip and drop barely-visible ones.

    Args:
        boxes_cxcywh: ``(N, 4)`` image-normalised cxcywh boxes in ``[0, 1]``.
        window: ``(u0, v0, u1, v1)`` normalised crop window.
        min_visibility: keep a box only if at least this fraction of its
            *original* area lies inside the window.

    Returns:
        ``(new_boxes (M, 4), keep_idx (M,))`` — the surviving boxes re-normalised
        to the crop frame (cxcywh in ``[0, 1]``) and the long indices into the
        input that were kept (so the caller can filter parallel per-box lists).
    """
    n = int(boxes_cxcywh.shape[0])
    if n == 0:
        return boxes_cxcywh.reshape(0, 4), boxes_cxcywh.new_zeros(0, dtype=torch.long)

    u0, v0, u1, v1 = window
    cw = max(u1 - u0, _MIN_BOX_AREA)
    ch = max(v1 - v0, _MIN_BOX_AREA)

    x0, y0, x1, y1 = box_cxcywh_to_xyxy(boxes_cxcywh).unbind(dim=-1)

    # Intersection of each box with the window (original normalised coords).
    ix0 = x0.clamp(min=u0)
    iy0 = y0.clamp(min=v0)
    ix1 = x1.clamp(max=u1)
    iy1 = y1.clamp(max=v1)
    iw = (ix1 - ix0).clamp(min=0.0)
    ih = (iy1 - iy0).clamp(min=0.0)
    inter = iw * ih
    area = (boxes_cxcywh[:, 2] * boxes_cxcywh[:, 3]).clamp(min=_MIN_BOX_AREA)
    visible = inter / area
    keep = (visible >= min_visibility) & (iw > 0) & (ih > 0)

    # Re-normalise the clipped intersection into the crop frame.
    new = box_xyxy_to_cxcywh(torch.stack(
        [(ix0 - u0) / cw, (iy0 - v0) / ch, (ix1 - u0) / cw, (iy1 - v0) / ch],
        dim=-1,
    )).clamp(0.0, 1.0)

    keep_idx = keep.nonzero(as_tuple=False).squeeze(-1)
    return new[keep_idx], keep_idx


def sample_window_lsj(
    rng,
    *,
    min_scale: float,
    max_scale: float,
    min_aspect: float,
    max_aspect: float,
) -> tuple[float, float, float, float]:
    """Large-scale-jitter window — may extend beyond ``[0, 1]`` (zoom-out).

    Unlike :func:`sample_crop_window` (zoom-in only, ``scale <= 1``), the window
    side may exceed 1: a ``scale > 1`` window is larger than the image, so the
    image is placed into a smaller region with padding around it (the object
    shrinks). Per axis, a side ``>= 1`` is positioned so the window covers the
    full axis with padding (``u0 in [1-side, 0]``); a side ``< 1`` is placed
    inside the axis (``u0 in [0, 1-side]``), i.e. a crop. Returns the window in
    normalised coords (``u0``/``v0`` may be negative, ``u1``/``v1`` may exceed 1).
    """
    scale = rng.uniform(min_scale, max_scale)
    aspect = math.exp(rng.uniform(math.log(min_aspect), math.log(max_aspect)))
    cw = math.sqrt(scale * aspect)
    ch = math.sqrt(scale / aspect)

    def place(side: float) -> tuple[float, float]:
        lo, hi = (0.0, 1.0 - side) if side <= 1.0 else (1.0 - side, 0.0)
        u0 = rng.uniform(lo, hi)
        return u0, u0 + side

    u0, u1 = place(cw)
    v0, v1 = place(ch)
    return (u0, v0, u1, v1)


def crop_resize_tensor(
    pixel_values: torch.Tensor,
    window: tuple[float, float, float, float],
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Crop a normalised window of a ``(C, H, W)`` tensor and resize back to ``H×W``.

    Bilinear resampling is correct on an already-normalised tensor because both
    the resize and the per-channel ``Normalize`` are affine, so resample-then-
    normalise and normalise-then-resample agree.

    A window inside ``[0, 1]`` (the zoom-in / default case) is cropped directly.
    A window extending beyond the image (zoom-out / large-scale jitter) is laid
    onto a ``pad_value`` canvas the size of the window, with the overlapping
    image region pasted in, before the resize — so out-of-image area becomes
    padding (``pad_value=0`` is the per-channel mean in normalised space, i.e.
    neutral grey).
    """
    c, h, w = pixel_values.shape
    u0, v0, u1, v1 = window
    in_bounds = u0 >= 0.0 and v0 >= 0.0 and u1 <= 1.0 and v1 <= 1.0
    if in_bounds:
        x0 = int(round(u0 * w))
        y0 = int(round(v0 * h))
        x1 = max(int(round(u1 * w)), x0 + 1)
        y1 = max(int(round(v1 * h)), y0 + 1)
        x1, y1 = min(x1, w), min(y1, h)
        crop = pixel_values[:, y0:y1, x0:x1]
    else:
        # Zoom-out: build a padded canvas the size of the (possibly oversized)
        # window and paste the overlapping image region into it.
        x0 = int(round(u0 * w))
        y0 = int(round(v0 * h))
        x1 = max(int(round(u1 * w)), x0 + 1)
        y1 = max(int(round(v1 * h)), y0 + 1)
        win_w = max(x1 - x0, 1)
        win_h = max(y1 - y0, 1)
        crop = pixel_values.new_full((c, win_h, win_w), float(pad_value))
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            crop[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = pixel_values[:, sy0:sy1, sx0:sx1]
    resized = F.interpolate(
        crop.unsqueeze(0).float(), size=(h, w), mode="bilinear", align_corners=False
    ).squeeze(0)
    return resized.to(pixel_values.dtype)


@dataclass
class CropAugment:
    """Maybe-crop a detection sample (image tensor + cxcywh boxes).

    Args:
        prob: probability of cropping an image (else it passes through whole).
        min_scale / max_scale: crop-window area fraction range.
        min_aspect / max_aspect: crop-window aspect-ratio (``w/h``) range.
        min_visibility: keep a GT box only if at least this fraction of it stays
            inside the crop.
    """

    prob: float
    min_scale: float
    max_scale: float
    min_aspect: float
    max_aspect: float
    min_visibility: float
    pad_value: float = 0.0   # canvas fill for zoom-out (0 = mean/grey in norm space)

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"crop_aug.prob={self.prob} invalid; expected 0.0..1.0")
        # max_scale > 1 enables large-scale jitter (zoom-out with padding); a
        # sane upper bound guards against a typo'd window many times the image.
        if not 0.0 < self.min_scale <= self.max_scale <= 16.0:
            raise ValueError(
                f"crop_aug scale range invalid: 0 < min_scale ({self.min_scale}) "
                f"<= max_scale ({self.max_scale}) <= 16 required "
                "(max_scale > 1 = zoom-out / large-scale jitter)."
            )
        if not 0.0 < self.min_aspect <= self.max_aspect:
            raise ValueError(
                f"crop_aug aspect range invalid: 0 < min_aspect ({self.min_aspect}) "
                f"<= max_aspect ({self.max_aspect}) required."
            )
        if not 0.0 <= self.min_visibility <= 1.0:
            raise ValueError(
                f"crop_aug.min_visibility={self.min_visibility} invalid; expected 0.0..1.0"
            )

    @classmethod
    def from_config(cls, node) -> "CropAugment | None":
        """Build from an ``owl.crop_aug`` config node, or ``None`` when disabled.

        Returns ``None`` when ``node`` is absent or ``enabled`` is false. When
        ``enabled`` is true, every numeric knob is required (fail-fast — no
        silent defaults for an augmentation that changes the training data).
        """
        if node is None:
            return None
        if not bool(node.get("enabled", False)):
            return None
        required = ("prob", "min_scale", "max_scale", "min_aspect", "max_aspect", "min_visibility")
        missing = [k for k in required if node.get(k) is None]
        if missing:
            raise ValueError(
                f"owl.crop_aug.enabled=true requires {missing} to be set explicitly "
                "(no silent defaults)."
            )
        return cls(
            prob=float(node.prob),
            min_scale=float(node.min_scale),
            max_scale=float(node.max_scale),
            min_aspect=float(node.min_aspect),
            max_aspect=float(node.max_aspect),
            min_visibility=float(node.min_visibility),
            pad_value=float(node.get("pad_value", 0.0)),   # optional; 0 = neutral grey
        )

    def __call__(
        self,
        pixel_values: torch.Tensor,
        boxes_cxcywh: torch.Tensor,
        *,
        rng=_random,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(pixel_values, boxes, keep_idx)`` — possibly cropped.

        With probability ``1 - prob`` this is the identity (``keep_idx`` is the
        full ``arange``). Otherwise a window is sampled and applied to both the
        image and the boxes; ``keep_idx`` are the surviving boxes' input indices.
        """
        n = int(boxes_cxcywh.shape[0])
        if rng.random() >= self.prob:
            return pixel_values, boxes_cxcywh, torch.arange(n, dtype=torch.long)
        # max_scale <= 1 keeps the original zoom-in-only sampler (byte-identical
        # default behaviour); > 1 switches to the pad-capable LSJ sampler.
        if self.max_scale > 1.0:
            window = sample_window_lsj(
                rng,
                min_scale=self.min_scale,
                max_scale=self.max_scale,
                min_aspect=self.min_aspect,
                max_aspect=self.max_aspect,
            )
        else:
            window = sample_crop_window(
                rng,
                min_scale=self.min_scale,
                max_scale=self.max_scale,
                min_aspect=self.min_aspect,
                max_aspect=self.max_aspect,
            )
        new_px = crop_resize_tensor(pixel_values, window, self.pad_value)
        new_boxes, keep_idx = crop_boxes_cxcywh(boxes_cxcywh, window, self.min_visibility)
        return new_px, new_boxes, keep_idx
