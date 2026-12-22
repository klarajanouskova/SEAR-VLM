"""Dense open-vocabulary segmentation from patch-level features.

Computes per-patch cosine similarity to a set of text queries and produces
segmentation maps (argmax over queries) and continuous heatmaps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def dense_text_similarity(
    features: torch.Tensor,
    text_embeds: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Per-patch similarity to each text query.

    Args:
        features: (H, W, D) dense feature map.
        text_embeds: {label: (D,)} L2-normalised text embeddings.

    Returns:
        {label: (H, W)} cosine similarity maps.
    """
    H, W, D = features.shape
    flat = F.normalize(features.reshape(-1, D), dim=-1)  # (H*W, D)
    sims = {}
    for label, emb in text_embeds.items():
        emb = F.normalize(emb.unsqueeze(0), dim=-1)  # (1, D)
        s = (flat @ emb.T).squeeze(-1)  # (H*W,)
        sims[label] = s.reshape(H, W)
    return sims


def argmax_segmentation(
    sim_maps: dict[str, torch.Tensor],
    temperature: float = 1.0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Argmax segmentation from per-class similarity maps.

    Args:
        sim_maps: {label: (H, W)} similarity maps.
        temperature: Softmax temperature for sharpening.  Lower values
            make the segmentation more decisive.  1.0 = no sharpening.

    Returns:
        seg: (H, W) integer label map.
        labels: ordered list of class names.
        probs: (C, H, W) softmax probabilities.
    """
    labels = list(sim_maps.keys())
    stacked = torch.stack([sim_maps[l] for l in labels], dim=0)  # (C, H, W)
    probs = torch.softmax(stacked / temperature, dim=0)
    seg = probs.argmax(dim=0).cpu().numpy()
    return seg, labels, probs.cpu().numpy()


def upsample_map(
    feature_map: torch.Tensor | np.ndarray,
    target_size: tuple[int, int],
    mode: str = "bilinear",
) -> np.ndarray:
    """Upsample a (H, W) or (H, W, C) map to target pixel size.

    Args:
        feature_map: Input map.
        target_size: (height, width) in pixels.
        mode: Interpolation mode ("bilinear" for continuous maps,
              "nearest" for label maps).

    Returns:
        Upsampled numpy array.
    """
    if isinstance(feature_map, np.ndarray):
        feature_map = torch.from_numpy(feature_map).float()

    kwargs = {} if mode == "nearest" else {"align_corners": False}

    if feature_map.ndim == 2:
        inp = feature_map.unsqueeze(0).unsqueeze(0)
        out = F.interpolate(inp, size=target_size, mode=mode, **kwargs)
        return out.squeeze().cpu().numpy()
    else:
        inp = feature_map.permute(2, 0, 1).unsqueeze(0)
        out = F.interpolate(inp, size=target_size, mode=mode, **kwargs)
        return out.squeeze(0).permute(1, 2, 0).cpu().numpy()


def seg_to_rgb(
    seg: np.ndarray,
    num_classes: int,
    palette: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Convert integer segmentation map to RGB image.

    Args:
        seg: (H, W) integer labels.
        num_classes: Number of classes.
        palette: Optional list of RGB tuples.  Falls back to a default.

    Returns:
        (H, W, 3) uint8 RGB array.
    """
    if palette is None:
        # Distinct colours (tab10-inspired)
        _base = [
            (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
            (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
            (188, 189, 34), (23, 190, 207),
        ]
        palette = (_base * ((num_classes // len(_base)) + 1))[:num_classes]

    rgb = np.zeros((*seg.shape, 3), dtype=np.uint8)
    for i, colour in enumerate(palette):
        rgb[seg == i] = colour
    return rgb
