"""Sliding-window dense feature extraction for ViT backbones.

Given a high-resolution image, extract patch tokens at the model's native
resolution using overlapping sliding windows, then aggregate into a single
dense feature map covering the full image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class WindowSpec:
    """One sliding-window position."""
    x: int          # left pixel in the high-res image
    y: int          # top pixel in the high-res image
    crop_size: int  # square crop side (== model input size)


def compute_window_positions(
    img_w: int,
    img_h: int,
    crop_size: int,
    stride: int,
) -> list[WindowSpec]:
    """Return sliding window positions covering the image.

    Windows that would extend past the image edge are shifted back so every
    window is exactly ``crop_size x crop_size``.
    """
    positions: list[WindowSpec] = []
    for y in range(0, img_h - crop_size + stride, stride):
        y = min(y, img_h - crop_size)
        for x in range(0, img_w - crop_size + stride, stride):
            x = min(x, img_w - crop_size)
            positions.append(WindowSpec(x=x, y=y, crop_size=crop_size))
    # Deduplicate (can happen at edges)
    seen = set()
    unique: list[WindowSpec] = []
    for w in positions:
        key = (w.x, w.y)
        if key not in seen:
            seen.add(key)
            unique.append(w)
    return unique


def extract_window_features(
    model,
    image: Image.Image,
    crop_size: int | None = None,
    stride: int | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Extract dense features using sliding windows.

    Args:
        model: A BaseVLM instance (must have get_patch_tokens, image_size,
               grid_size, patch_size).
        image: High-resolution PIL image (any size).
        crop_size: Window size in pixels.  Defaults to ``model.image_size``.
        stride: Stride in pixels.  Defaults to ``crop_size // 2``.

    Returns:
        features: (H_patches, W_patches, hidden_dim) aggregated feature map.
        H_patches: Number of patch rows in the output.
        W_patches: Number of patch columns in the output.
    """
    if crop_size is None:
        crop_size = model.image_size
    if stride is None:
        stride = crop_size // 2

    img_w, img_h = image.size
    grid = model.grid_size       # patches per window side
    ps = model.patch_size        # pixels per patch

    # Output grid dimensions (in patches)
    # Each pixel maps to a patch position; stride determines spacing
    H_patches = math.ceil(img_h / ps)
    W_patches = math.ceil(img_w / ps)

    device = model.device
    hidden_dim = model.get_patch_tokens(
        image.resize((crop_size, crop_size), Image.LANCZOS)
    ).shape[-1]

    # Accumulators
    feat_sum = torch.zeros(H_patches, W_patches, hidden_dim, device=device)
    count = torch.zeros(H_patches, W_patches, 1, device=device)

    windows = compute_window_positions(img_w, img_h, crop_size, stride)

    for win in windows:
        # Crop window from image
        crop = image.crop((win.x, win.y, win.x + crop_size, win.y + crop_size))
        # Resize to model input size if needed
        if crop.size[0] != model.image_size:
            crop = crop.resize((model.image_size, model.image_size), Image.LANCZOS)

        tokens = model.get_patch_tokens(crop)  # (grid*grid, hidden_dim)
        tokens = tokens.reshape(grid, grid, -1)

        # Map window patches back to output grid positions
        patch_y_start = round(win.y / ps)
        patch_x_start = round(win.x / ps)

        for py in range(grid):
            for px in range(grid):
                oy = patch_y_start + py
                ox = patch_x_start + px
                if 0 <= oy < H_patches and 0 <= ox < W_patches:
                    feat_sum[oy, ox] += tokens[py, px]
                    count[oy, ox] += 1

    # Average overlapping regions
    count = count.clamp(min=1)
    features = feat_sum / count

    return features, H_patches, W_patches


def extract_window_features_weighted(
    model,
    image: Image.Image,
    crop_size: int | None = None,
    stride: int | None = None,
    sigma: float = 0.5,
) -> tuple[torch.Tensor, int, int]:
    """Sliding windows with Gaussian center-weighting.

    Patches near the center of each window contribute more than edge patches
    when windows overlap.  This reduces stitching artefacts without any
    self-correlation computation.

    Args:
        sigma: Gaussian sigma as fraction of grid size (0.5 = half the grid).
    """
    if crop_size is None:
        crop_size = model.image_size
    if stride is None:
        stride = crop_size // 2

    img_w, img_h = image.size
    grid = model.grid_size
    ps = model.patch_size

    H_patches = math.ceil(img_h / ps)
    W_patches = math.ceil(img_w / ps)

    device = model.device
    hidden_dim = model.get_patch_tokens(
        image.resize((crop_size, crop_size), Image.LANCZOS)
    ).shape[-1]

    # 2D Gaussian weights over the patch grid
    sigma_px = sigma * grid
    cy, cx = (grid - 1) / 2, (grid - 1) / 2
    gy = torch.arange(grid, device=device).float()
    gx = torch.arange(grid, device=device).float()
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    gauss = torch.exp(-((yy - cy)**2 + (xx - cx)**2) / (2 * sigma_px**2))  # (grid, grid)

    feat_sum = torch.zeros(H_patches, W_patches, hidden_dim, device=device)
    weight_sum = torch.zeros(H_patches, W_patches, 1, device=device)

    windows = compute_window_positions(img_w, img_h, crop_size, stride)

    for win in windows:
        crop = image.crop((win.x, win.y, win.x + crop_size, win.y + crop_size))
        if crop.size[0] != model.image_size:
            crop = crop.resize((model.image_size, model.image_size), Image.LANCZOS)

        tokens = model.get_patch_tokens(crop).reshape(grid, grid, -1)

        patch_y_start = round(win.y / ps)
        patch_x_start = round(win.x / ps)

        for py in range(grid):
            for px in range(grid):
                oy = patch_y_start + py
                ox = patch_x_start + px
                if 0 <= oy < H_patches and 0 <= ox < W_patches:
                    w = gauss[py, px]
                    feat_sum[oy, ox] += w * tokens[py, px]
                    weight_sum[oy, ox] += w

    weight_sum = weight_sum.clamp(min=1e-8)
    return feat_sum / weight_sum, H_patches, W_patches


def extract_attn_window_features(
    model,
    dense_features: torch.Tensor,
    window_size: int = 5,
    stride: int = 1,
    batch_size: int = 64,
    head=None,
) -> torch.Tensor:
    """Second-stage sliding window: apply the attention head to local neighborhoods.

    Given a dense feature map (H, W, D) of raw patch tokens, slide a window
    of ``window_size x window_size`` patches over it and apply the model's
    full attention pooling head to each window.  This produces a text-aligned
    embedding at each output position.

    Positions where the window would extend outside the feature map are handled
    by padding (replicating edge tokens).

    Args:
        model: A SigLIP2 instance with ``pool_with_attention_head``.
        dense_features: (H, W, D) raw patch tokens (NOT projected).
        window_size: Side length of the attention window in patches.
        stride: Stride of the second-stage window (1 = dense output).
        batch_size: Number of windows to process in one forward pass.
        head: attention-pooling head to pool each window through; ``None``
            (default) uses the model's global ``vision_model.head``. Pass a
            region head (dual-pool-head recipe) so windows pool through the head
            actually trained on region pooling.

    Returns:
        (H_out, W_out, D) tensor of text-aligned embeddings.
    """
    H, W, D = dense_features.shape
    pad = window_size // 2

    # Pad the feature map (replicate edges)
    # (D, H, W) for F.pad, then back
    feat_chw = dense_features.permute(2, 0, 1).unsqueeze(0)  # (1, D, H, W)
    feat_padded = F.pad(feat_chw, (pad, pad, pad, pad), mode="replicate")
    feat_padded = feat_padded.squeeze(0).permute(1, 2, 0)  # (H+2*pad, W+2*pad, D)

    H_out = math.ceil(H / stride)
    W_out = math.ceil(W / stride)

    # Collect all windows
    windows = []
    positions = []
    for oy in range(0, H, stride):
        for ox in range(0, W, stride):
            patch = feat_padded[oy:oy + window_size, ox:ox + window_size]  # (ws, ws, D)
            windows.append(patch.reshape(-1, D))  # (ws*ws, D)
            positions.append((oy // stride, ox // stride))

    # Process in batches
    all_pooled = []
    for i in range(0, len(windows), batch_size):
        batch = torch.stack(windows[i:i + batch_size])  # (B, K, D)
        pooled = model.pool_with_attention_head(batch, head=head)    # (B, D)
        all_pooled.append(pooled)
    all_pooled = torch.cat(all_pooled, dim=0)  # (N, D)

    # Place into output grid
    out = torch.zeros(H_out, W_out, D, device=dense_features.device)
    for idx, (r, c) in enumerate(positions):
        if r < H_out and c < W_out:
            out[r, c] = all_pooled[idx]

    return out


def extract_single_pass_features(
    model,
    image: Image.Image,
    text_aligned: bool = False,
) -> tuple[torch.Tensor, int, int]:
    """Baseline: resize image to model size, single forward pass.

    Args:
        text_aligned: If True, project tokens into the text-comparable
            embedding space via ``model.project_patch_tokens``.

    Returns:
        features: (grid_size, grid_size, hidden_dim).
        H_patches, W_patches: both equal to grid_size.
    """
    grid = model.grid_size
    tokens = model.get_patch_tokens(image)  # (num_patches, hidden_dim)
    if text_aligned:
        tokens = model.project_patch_tokens(tokens)
    features = tokens.reshape(grid, grid, -1)
    return features, grid, grid
