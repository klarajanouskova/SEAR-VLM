"""Crop pooling: re-encode a cropped sub-image through the full model."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Tuple

from regions.bbox import crop_to_bbox


def crop_embed(
    model,
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    normalise: bool = True,
) -> torch.Tensor:
    """
    Crop the image to *bbox*, resize to model input size, and encode.

    This gives the model's full-context embedding for the cropped region —
    unlike mask/bbox pooling, which extracts sub-embeddings from the full-image
    forward pass.

    Args:
        model: A BaseVLM instance with encode_image().
        image: Original PIL image.
        bbox: (x1, y1, x2, y2) bounding box in pixels.
        normalise: L2-normalise output.

    Returns:
        Embedding of shape (hidden_dim,).
    """
    crop = crop_to_bbox(image, bbox)
    crop_resized = crop.resize((model.image_size, model.image_size), Image.BILINEAR)

    embedding = model.encode_image(crop_resized)  # already normalised inside

    if normalise:
        embedding = F.normalize(embedding, dim=-1)

    return embedding


def crop_patch_tokens(
    model,
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
) -> torch.Tensor:
    """
    Return patch tokens from re-encoding the cropped region.

    Useful for comparing patch-level representations in the crop vs. full image.

    Returns:
        Patch tokens of shape (num_patches, hidden_dim).
    """
    crop = crop_to_bbox(image, bbox)
    crop_resized = crop.resize((model.image_size, model.image_size), Image.BILINEAR)
    return model.get_patch_tokens(crop_resized)
