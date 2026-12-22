"""Convert spatial region definitions to patch token indices."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch
from typing import Tuple, List


@dataclass(frozen=True)
class InputGeometry:
    """How a processor maps a raw image onto the model's square input frame.

    Two geometries cover the wrapped backbones:

    * ``mode="squash"`` — aspect-destroying resize straight to
      ``(input_size, input_size)`` (SigLIP/SigLIP2 processors). The full raw
      frame maps onto the full input frame.
    * ``mode="shortest_edge_crop"`` — aspect-preserving resize of the shortest
      edge to ``resize_size`` followed by a center crop to
      ``(input_size, input_size)`` (``CLIPProcessor`` with
      ``do_center_crop=True``). On non-square images part of the raw frame is
      NOT visible to the model, and raw coordinates must be shifted/scaled
      through the same resize+crop before any patch-grid mapping — a squash
      assumption misplaces patch bags by up to ~17% of the grid at 4:3.

    Mapping region definitions through the matching geometry keeps patch
    indices in the coordinate frame of the pixels the model actually saw.
    """

    mode: str
    input_size: int
    resize_size: int | None = None

    def __post_init__(self):
        if self.mode not in ("squash", "shortest_edge_crop"):
            raise ValueError(f"unknown InputGeometry mode {self.mode!r}")
        if self.mode == "shortest_edge_crop" and self.resize_size is None:
            raise ValueError("shortest_edge_crop geometry needs resize_size")

    @classmethod
    def from_image_processor(cls, image_processor, input_size: int) -> "InputGeometry":
        """Derive the geometry from a HF image processor's config surface.

        ``do_center_crop=True`` selects shortest-edge + center crop
        (CLIP-style); anything else is treated as squash (SigLIP-family
        processors have no center-crop stage). ``size`` / ``crop_size`` are
        accepted in both the modern dict form (``{"shortest_edge": 224}`` /
        ``{"height": 224, "width": 224}``) and the legacy int form. Fails fast
        on crop configurations this class cannot faithfully model (non-square
        crop, crop size != model input size, shortest edge < crop).
        """
        if not getattr(image_processor, "do_center_crop", False):
            return cls(mode="squash", input_size=int(input_size))
        crop = getattr(image_processor, "crop_size", None)
        if isinstance(crop, dict):
            crop_h, crop_w = int(crop["height"]), int(crop["width"])
        elif crop is not None:
            crop_h = crop_w = int(crop)
        else:
            raise ValueError(
                f"{type(image_processor).__name__}: do_center_crop=True but no crop_size"
            )
        if crop_h != crop_w:
            raise ValueError(f"non-square center crop {crop_w}x{crop_h} is not supported")
        if crop_h != int(input_size):
            raise ValueError(
                f"center-crop size {crop_h} != model input size {input_size}"
            )
        size = getattr(image_processor, "size", None)
        if isinstance(size, dict):
            if "shortest_edge" not in size:
                raise ValueError(
                    f"cannot derive a shortest-edge resize from size={size!r}"
                )
            resize_size = int(size["shortest_edge"])
        elif size is not None:
            resize_size = int(size)
        else:
            raise ValueError(
                f"{type(image_processor).__name__}: do_center_crop=True but no size"
            )
        if resize_size < crop_h:
            raise ValueError(
                f"shortest edge {resize_size} < crop {crop_h}: the padded "
                "center-crop path is not modelled"
            )
        return cls(
            mode="shortest_edge_crop", input_size=int(input_size), resize_size=resize_size
        )

    def resized_wh(self, image_wh: Tuple[int, int]) -> Tuple[int, int]:
        """Post-resize ``(W, H)`` — HF shortest-edge convention (long side
        ``int``-truncated, matching ``get_resize_output_image_size``)."""
        width, height = image_wh
        if height <= width:
            return int(self.resize_size * width / height), self.resize_size
        return self.resize_size, int(self.resize_size * height / width)

    def crop_window(self, image_wh: Tuple[int, int]) -> Tuple[float, float, int, int]:
        """``(scale_x, scale_y, left, top)`` of the raw→input affine.

        ``x_input = x_raw * scale_x - left`` (same for y); offsets follow HF's
        ``center_crop`` floor-division convention.
        """
        width, height = image_wh
        new_w, new_h = self.resized_wh(image_wh)
        left = (new_w - self.input_size) // 2
        top = (new_h - self.input_size) // 2
        return new_w / width, new_h / height, left, top

    def raw_crop_box(self, image_wh: Tuple[int, int]) -> Tuple[float, float, float, float]:
        """Raw-frame float ``(x1, y1, x2, y2)`` footprint of the model input
        (the part of the raw image that survives resize + center crop)."""
        sx, sy, left, top = self.crop_window(image_wh)
        return (
            left / sx,
            top / sy,
            (left + self.input_size) / sx,
            (top + self.input_size) / sy,
        )


def bbox_to_patch_indices(
    bbox: Tuple[int, int, int, int],
    image_size: int,
    patch_size: int,
) -> List[int]:
    """
    Return the flat patch indices that overlap with a bounding box.

    Args:
        bbox: (x1, y1, x2, y2) in pixel coordinates (inclusive start, exclusive end).
        image_size: Square image side length in pixels.
        patch_size: Patch side length in pixels.

    Returns:
        Sorted list of flat patch indices (row-major order).
    """
    x1, y1, x2, y2 = bbox
    grid = image_size // patch_size

    # Convert pixel coordinates to patch grid coordinates
    col_start = int(x1 // patch_size)
    col_end = min(int((x2 - 1) // patch_size) + 1, grid)
    row_start = int(y1 // patch_size)
    row_end = min(int((y2 - 1) // patch_size) + 1, grid)

    indices = []
    for r in range(row_start, row_end):
        for c in range(col_start, col_end):
            indices.append(r * grid + c)
    return sorted(indices)


def mask_to_patch_indices(
    mask: np.ndarray,
    image_size: int,
    patch_size: int,
    threshold: float = 0.25,
    geometry: "InputGeometry | None" = None,
) -> List[int]:
    """
    Return flat patch indices where the mask coverage exceeds a threshold.

    Args:
        mask: Boolean or float array of shape (H, W) in original image space.
              Values > threshold are treated as foreground.
        image_size: Square image side length in pixels (mask is resized to this).
        patch_size: Patch side length in pixels.
        threshold: Minimum fraction of foreground pixels in a patch to include it.
        geometry: Optional :class:`InputGeometry` describing the processor's
              raw→input preprocessing. ``None`` (or squash) keeps the
              historical aspect-destroying square resize — bit-identical to
              the pre-geometry behaviour. Center-crop geometry resamples only
              the visible raw footprint (one NEAREST resample via PIL's float
              ``box=``), so the coverage grid aligns with the pixels the model
              actually saw; the mask's own shape defines the raw frame.

    Returns:
        Sorted list of flat patch indices.
    """
    from PIL import Image as PILImage

    # Resize mask to model input resolution
    mask_img = PILImage.fromarray((mask > 0.5).astype(np.uint8) * 255, mode="L")
    if geometry is not None and geometry.mode != "squash":
        if geometry.input_size != image_size:
            raise ValueError(
                f"geometry.input_size {geometry.input_size} != image_size {image_size}"
            )
        mask_h, mask_w = np.asarray(mask).shape
        resized_img = mask_img.resize(
            (image_size, image_size),
            PILImage.NEAREST,
            box=geometry.raw_crop_box((mask_w, mask_h)),
        )
    else:
        resized_img = mask_img.resize((image_size, image_size), PILImage.NEAREST)
    mask_resized = np.array(resized_img).astype(float) / 255.0

    grid = image_size // patch_size
    # Vectorized per-cell coverage: crop to the patch-aligned extent (the loop
    # this replaces never read past grid*patch_size), fold to
    # (grid, ps, grid, ps) and average each cell. Cell values are exactly
    # {0.0, 1.0} in float64, so each cell mean — and the strict `>` cut — is
    # bit-identical to the per-slice loop it replaces.
    span = grid * patch_size
    cell_mean = (
        mask_resized[:span, :span]
        .reshape(grid, patch_size, grid, patch_size)
        .mean(axis=(1, 3))
    )
    rows, cols = np.nonzero(cell_mean > threshold)
    return sorted((rows * grid + cols).tolist())


def bbox_to_patch_indices_fractional(
    bbox_pix: Tuple[float, float, float, float],
    image_size: int,
    patch_size: int,
    min_overlap: float = 0.25,
) -> Tuple[List[int], List[float]]:
    """Return patches whose fractional area inside *bbox_pix* is >= *min_overlap*.

    Computed analytically (no rasterisation): for each candidate patch the
    intersection rectangle with the bbox is divided by patch_size**2.

    Args:
        bbox_pix: (x1, y1, x2, y2) in pixel coordinates of the *resized* image
                  (i.e. the model's input frame). Floats accepted.
        image_size: Square image side length in pixels.
        patch_size: Patch side length in pixels.
        min_overlap: Minimum fractional area of the patch that must lie inside
                     the bbox for the patch to be kept. Default 0.25.

    Returns:
        (indices, fractions) — both sorted by index. ``fractions[k]`` is the
        fractional area of patch ``indices[k]`` inside the bbox, in [0, 1].
    """
    x1, y1, x2, y2 = bbox_pix
    # Clamp to image extent — bboxes from normalised coordinates can sit
    # slightly outside [0, image_size] after rounding.
    x1 = max(0.0, min(float(x1), float(image_size)))
    y1 = max(0.0, min(float(y1), float(image_size)))
    x2 = max(0.0, min(float(x2), float(image_size)))
    y2 = max(0.0, min(float(y2), float(image_size)))
    if x2 <= x1 or y2 <= y1:
        return [], []

    grid = image_size // patch_size
    p = float(patch_size)
    area_patch = p * p

    # Candidate patch range — only patches that *might* overlap.
    col_start = max(0, int(x1 // patch_size))
    col_end = min(grid, int((x2 - 1e-9) // patch_size) + 1)
    row_start = max(0, int(y1 // patch_size))
    row_end = min(grid, int((y2 - 1e-9) // patch_size) + 1)

    indices: List[int] = []
    fractions: List[float] = []
    for r in range(row_start, row_end):
        py0 = r * p
        py1 = py0 + p
        ih = max(0.0, min(y2, py1) - max(y1, py0))
        if ih <= 0.0:
            continue
        for c in range(col_start, col_end):
            px0 = c * p
            px1 = px0 + p
            iw = max(0.0, min(x2, px1) - max(x1, px0))
            if iw <= 0.0:
                continue
            frac = (iw * ih) / area_patch
            if frac >= min_overlap:
                indices.append(r * grid + c)
                fractions.append(frac)
    return indices, fractions


def raw_bbox_to_patch_indices(
    bbox_xyxy: Tuple[float, float, float, float],
    image_wh: Tuple[int, int],
    *,
    geometry: InputGeometry,
    patch_size: int,
) -> List[int]:
    """Flat patch indices for a bbox given in RAW-image pixel coordinates.

    Maps the box through *geometry* into the model's input frame, then keeps
    every patch the mapped box overlaps (ANY overlap — deliberately more
    inclusive than the coverage-thresholded mappings; sub-pixel boxes are
    expanded to >= 1 input pixel). Under ``mode="squash"`` this reproduces the
    historical squash mapping bit-identically. Under center-crop geometry a
    box wholly outside the visible crop returns ``[]``.
    """
    width, height = image_wh
    x1, y1, x2, y2 = bbox_xyxy
    s = geometry.input_size
    if geometry.mode == "squash":
        xi1 = int(x1 / width * s)
        yi1 = int(y1 / height * s)
        xi2 = max(xi1 + 1, int(round(x2 / width * s)))
        yi2 = max(yi1 + 1, int(round(y2 / height * s)))
    else:
        sx, sy, left, top = geometry.crop_window(image_wh)
        fx1, fx2 = x1 * sx - left, x2 * sx - left
        fy1, fy2 = y1 * sy - top, y2 * sy - top
        if fx2 <= 0 or fy2 <= 0 or fx1 >= s or fy1 >= s:
            return []
        fx1, fy1 = max(fx1, 0.0), max(fy1, 0.0)
        fx2, fy2 = min(fx2, float(s)), min(fy2, float(s))
        xi1, yi1 = int(fx1), int(fy1)
        xi2 = max(xi1 + 1, int(round(fx2)))
        yi2 = max(yi1 + 1, int(round(fy2)))
    return bbox_to_patch_indices((xi1, yi1, xi2, yi2), s, patch_size)


def raw_mask_to_patch_indices_nearest(
    mask: np.ndarray,
    image_wh: Tuple[int, int] | None,
    *,
    geometry: InputGeometry,
    patch_size: int,
) -> List[int]:
    """Flat patch indices for a mask, one NEAREST sample per grid cell.

    ``mask`` may be at any resolution spanning the FULL raw frame (pixel
    masks, or coarse patch-grid stores). One NEAREST resample straight to the
    model's ``grid x grid`` takes a single sample pixel per cell —
    deliberately more permissive than the coverage thresholding of
    :func:`mask_to_patch_indices` (thin regions keep a patch). Under
    ``mode="squash"`` bit-identical to the historical direct grid resize;
    under center-crop geometry only the raw footprint of the visible crop is
    resampled (PIL's float ``box=`` argument — one resample, no compounding).

    ``image_wh`` is the RAW image ``(W, H)``; required in crop mode to place
    the crop window when the mask resolution differs from the raw resolution
    (may be ``None`` for squash geometry, which never uses it).
    """
    from PIL import Image as PILImage

    grid = geometry.input_size // patch_size
    mask_arr = np.asarray(mask)
    img = PILImage.fromarray(mask_arr.astype(np.uint8) * 255)
    if geometry.mode == "squash":
        resized = np.array(img.resize((grid, grid), PILImage.NEAREST)) > 127
    else:
        if image_wh is None:
            raise ValueError(
                "center-crop geometry needs image_wh to place the crop window"
            )
        rx1, ry1, rx2, ry2 = geometry.raw_crop_box(image_wh)
        mask_h, mask_w = mask_arr.shape
        width, height = image_wh
        kx, ky = mask_w / width, mask_h / height  # raw -> mask-resolution scale
        resized = np.array(
            img.resize(
                (grid, grid),
                PILImage.NEAREST,
                box=(rx1 * kx, ry1 * ky, rx2 * kx, ry2 * ky),
            )
        ) > 127
    return [int(i) for i in np.flatnonzero(resized.reshape(-1))]


def patch_index_to_grid(idx: int, grid_size: int) -> Tuple[int, int]:
    """Convert flat patch index to (row, col) grid coordinates."""
    return divmod(idx, grid_size)


def patch_indices_to_mask_tensor(
    indices: List[int], num_patches: int
) -> torch.Tensor:
    """
    Build a boolean mask tensor of shape (num_patches,).
    True at positions in *indices*.
    """
    mask = torch.zeros(num_patches, dtype=torch.bool)
    if indices:
        mask[torch.tensor(indices, dtype=torch.long)] = True
    return mask
