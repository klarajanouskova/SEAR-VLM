"""Use a released SEAR model: encode an image once, then embed any box or mask.

    from PIL import Image
    from sear_vlm import SEAR

    model = SEAR.from_pretrained("hf://Klarka/SEAR-SigLIP2", device="cuda")
    image = model.encode_image(Image.open("photo.jpg"))
    regions = model.encode_boxes(image, [(40, 60, 320, 410)])     # pixels, x1 y1 x2 y2
    texts = model.encode_texts(["a photo of a dog", "a photo of a cat"])
    print((regions @ texts.T).argmax(dim=-1))

Region and text embeddings are L2-normalised, so their product is the cosine
similarity. :meth:`SEAR.logits` applies the trained scale and bias. The geometry is
the paper's: the image is resized to the model's square input, and a region covers
the patches it overlaps by at least 25% of their area.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets.transforms import build_region_transform_for_vlm
from evaluation.dense.encoders import Encoder
from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    mask_to_patch_indices_safe,
)
from finetune.release import load_release


@dataclass(frozen=True)
class EncodedImage:
    """One image's cached patch tokens and its original ``(width, height)``."""

    tokens: torch.Tensor
    size: tuple[int, int]


class SEAR:
    """A released SEAR model. Build it with :meth:`from_pretrained`."""

    def __init__(self, encoder: Encoder, metadata: dict):
        self.encoder = encoder
        #: Contents of ``sear_release.json`` (recipe, step, backbone, license).
        self.metadata = metadata
        self._transform = build_region_transform_for_vlm(
            encoder.vlm, image_size=encoder.image_size
        )

    @classmethod
    def from_pretrained(
        cls, source: str | Path, device: str = "cpu", cache_dir: str | Path | None = None
    ) -> "SEAR":
        """Load a release folder or ``hf://<org>/<repo>``.

        The pretrained backbone is downloaded from its own repository and checked
        against the one the release was trained on.
        """
        task, metadata = load_release(source, device=device, cache_dir=cache_dir)
        encoder = Encoder(
            name=metadata["recipe"], vlm=task.adapter.vlm, adapter=task.adapter,
            scaler=task.scaler, device=torch.device(device),
        )
        return cls(encoder, metadata)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> EncodedImage:
        """Run the image encoder once. Every region of the image reuses the result."""
        pixels = self._transform(image.convert("RGB")).unsqueeze(0).to(self.encoder.device)
        return EncodedImage(self.encoder.patch_tokens(pixels), image.size)

    def encode_boxes(
        self, image: EncodedImage, boxes: Sequence[Sequence[float]]
    ) -> torch.Tensor:
        """``(N, D)`` embeddings of ``(x1, y1, x2, y2)`` boxes in original-image pixels."""
        return self._pool(image, [self._box_patches(b, image.size) for b in boxes])

    def encode_masks(self, image: EncodedImage, masks: Sequence[np.ndarray]) -> torch.Tensor:
        """``(N, D)`` embeddings of boolean ``(height, width)`` masks of the original image."""
        return self._pool(image, [self._mask_patches(m, image.size) for m in masks])

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """``(N, D)`` text embeddings. The paper's class prompt is ``a photo of a {}``."""
        return F.normalize(self.encoder.text_features(list(texts)), dim=-1)

    @torch.no_grad()
    def logits(self, regions: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
        """``(N, M)`` calibrated logits: trained scale times cosine similarity, plus bias."""
        return self.encoder.score(regions, texts)

    @torch.no_grad()
    def _pool(self, image: EncodedImage, patches: list[list[int]]) -> torch.Tensor:
        if not patches:
            return torch.empty(0, self.encoder.embed_dim, device=self.encoder.device)
        bags = indices_to_bags(patches, [0] * len(patches), self.encoder.device)
        return F.normalize(self.encoder.region_pool(image.tokens, *bags), dim=-1)

    def _grid(self) -> dict:
        e = self.encoder
        return {"image_size": e.image_size, "patch_size": e.patch_size, "grid_size": e.grid_size}

    def _box_patches(self, box: Sequence[float], size: tuple[int, int]) -> list[int]:
        width, height = size
        x1, y1, x2, y2 = (float(v) for v in box)
        # A box is clipped to the image. One with nothing left inside is an error.
        x1, x2 = max(x1, 0.0), min(x2, float(width))
        y1, y2 = max(y1, 0.0), min(y2, float(height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Box {tuple(box)} is empty in a {width}x{height} image; "
                "use (x1, y1, x2, y2) pixels."
            )
        cxcywh = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                  (x2 - x1) / width, (y2 - y1) / height)
        return box_cxcywh_to_patch_indices(cxcywh, **self._grid())

    def _mask_patches(self, mask: np.ndarray, size: tuple[int, int]) -> list[int]:
        width, height = size
        mask = np.asarray(mask)
        if mask.shape != (height, width):
            raise ValueError(f"Mask shape {mask.shape} does not match the image {(height, width)}.")
        mask = mask > 0
        if not mask.any():
            raise ValueError("Mask is empty.")
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        x1, x2 = cols[0], cols[-1] + 1
        y1, y2 = rows[0], rows[-1] + 1
        box = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
               (x2 - x1) / width, (y2 - y1) / height)
        return mask_to_patch_indices_safe(mask, fallback_box_cxcywh=box, **self._grid())
