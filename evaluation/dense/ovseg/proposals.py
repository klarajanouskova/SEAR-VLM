"""SAM2 automatic-mask generation, persistent caching, and post-filtering."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SamAmgConfig:
    """Parameters that affect generated masks and therefore the cache key."""

    model_id: str
    points_per_side: int
    points_per_batch: int
    pred_iou_thresh: float
    stability_score_thresh: float
    stability_score_offset: float
    mask_threshold: float
    box_nms_thresh: float
    fuse_mask: bool
    fuse_mask_threshold: float
    multimask_output: bool

    def validate(self) -> None:
        if self.points_per_side <= 0 or self.points_per_batch <= 0:
            raise ValueError("SAM point counts must be positive")
        for name in ("pred_iou_thresh", "stability_score_thresh", "box_nms_thresh"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.fuse_mask:
            raise ValueError(
                "fuse_mask=true is not part of the joint OVSeg protocol; use false"
            )
        if not 0.0 <= self.fuse_mask_threshold <= 1.0:
            raise ValueError("fuse_mask_threshold must be in [0, 1]")

    def cache_key(self) -> str:
        self.validate()
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        digest = hashlib.sha1(blob).hexdigest()[:10]
        return f"{self.model_id.split('/')[-1]}-{digest}"


@dataclass(frozen=True)
class Proposal:
    mask: np.ndarray
    pred_iou: float
    stability: float


def coco_proposal_key(image_id: str) -> str:
    """Canonical cache identity shared by precompute and every checkpoint run."""
    return f"coco_val2017/{image_id}"


def filter_proposals(
    proposals: list[Proposal], *, min_mask_region_area: int, max_proposals: int
) -> list[Proposal]:
    """Keep sufficiently large proposals and cap the SAM-quality-ranked tail."""
    if min_mask_region_area < 0:
        raise ValueError("min_mask_region_area must be non-negative")
    if max_proposals <= 0:
        raise ValueError("max_proposals must be positive")
    kept = [proposal for proposal in proposals if int(proposal.mask.sum()) >= min_mask_region_area]
    kept.sort(key=lambda proposal: (proposal.pred_iou, proposal.stability), reverse=True)
    return kept[:max_proposals]


class SamProposalStore:
    """Lazy SAM2 generator backed by one cache directory per AMG configuration."""

    def __init__(self, config: SamAmgConfig, device: torch.device, cache_root: Path):
        config.validate()
        self.config = config
        self.device = device
        self.cache_dir = Path(cache_root) / config.cache_key()
        self._model = None
        self._processor = None

    def cache_path(self, image_id: str) -> Path:
        if not image_id or "\\" in image_id or ".." in image_id:
            raise ValueError(f"Invalid proposal cache key: {image_id!r}")
        return self.cache_dir / f"{image_id.replace('/', '__')}.npz"

    def is_cached(self, image_id: str) -> bool:
        return self.cache_path(image_id).is_file()

    def proposals(
        self, image_id: str, image: Image.Image | None, *, generate_if_missing: bool
    ) -> list[Proposal]:
        path = self.cache_path(image_id)
        if path.is_file():
            return load_proposals(path)
        if not generate_if_missing:
            raise FileNotFoundError(
                f"SAM proposals are not cached for image {image_id}: {path}. "
                "Run scripts/eval/precompute_ovseg_sam.py first."
            )
        if image is None:
            raise ValueError("image is required when generating uncached SAM proposals")
        proposals = self._generate(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_proposals(path, proposals)
        return proposals

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        logger.info("Loading SAM2 %s on %s", self.config.model_id, self.device)
        self._model = Sam2Model.from_pretrained(self.config.model_id).to(self.device).eval()
        self._processor = Sam2Processor.from_pretrained(self.config.model_id)

    @torch.no_grad()
    def _generate(self, image: Image.Image) -> list[Proposal]:
        self._ensure_model()
        config = self.config
        width, height = image.size
        side = config.points_per_side
        xs = (np.arange(side) + 0.5) / side * width
        ys = (np.arange(side) + 0.5) / side * height
        grid = [[float(x), float(y)] for y in ys for x in xs]
        encoded = self._processor(
            images=image,
            input_points=[[[point] for point in grid]],
            input_labels=[[[1]] * len(grid)],
        ).convert_to_tensors("pt")
        pixel_values = encoded["pixel_values"].to(self.device)
        points = encoded["input_points"].to(self.device)
        labels = encoded["input_labels"].to(self.device)
        embeddings = self._model.get_image_embeddings(pixel_values)

        logits_chunks = []
        iou_chunks = []
        for start in range(0, points.shape[1], config.points_per_batch):
            output = self._model(
                image_embeddings=embeddings,
                input_points=points[:, start : start + config.points_per_batch],
                input_labels=labels[:, start : start + config.points_per_batch],
                multimask_output=config.multimask_output,
            )
            logits_chunks.append(output.pred_masks[0].flatten(0, 1).cpu())
            iou_chunks.append(output.iou_scores[0].flatten().cpu())
        logits = torch.cat(logits_chunks)
        predicted_iou = torch.cat(iou_chunks)

        threshold = config.mask_threshold
        offset = config.stability_score_offset
        high_area = (logits > threshold + offset).flatten(1).sum(dim=1).float()
        low_area = (logits > threshold - offset).flatten(1).sum(dim=1).float()
        stability = high_area / low_area.clamp(min=1)
        keep = (
            (predicted_iou > config.pred_iou_thresh)
            & (stability > config.stability_score_thresh)
            & (logits > threshold).flatten(1).any(dim=1)
        )
        logits = logits[keep]
        predicted_iou = predicted_iou[keep]
        stability = stability[keep]
        if len(logits) == 0:
            return []

        masks = F.interpolate(
            logits[:, None], size=(height, width), mode="bilinear", align_corners=False
        )[:, 0] > threshold
        nonempty = masks.flatten(1).any(dim=1)
        masks = masks[nonempty]
        predicted_iou = predicted_iou[nonempty]
        stability = stability[nonempty]
        if len(masks) == 0:
            return []

        from torchvision.ops import masks_to_boxes, nms

        keep_indices = nms(
            masks_to_boxes(masks).float(), predicted_iou.float(), config.box_nms_thresh
        )
        return [
            Proposal(mask=mask.numpy().astype(bool), pred_iou=float(iou), stability=float(stab))
            for mask, iou, stab in zip(
                masks[keep_indices], predicted_iou[keep_indices], stability[keep_indices]
            )
        ]


def save_proposals(path: Path, proposals: list[Proposal]) -> None:
    """Atomically write compressed-RLE masks and SAM quality values."""
    rles = [
        coco_mask.encode(np.asfortranarray(proposal.mask.astype(np.uint8)))
        for proposal in proposals
    ]
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.npz")
    np.savez_compressed(
        temporary,
        counts=np.asarray([rle["counts"] for rle in rles], dtype=object),
        height=np.asarray([rle["size"][0] for rle in rles], dtype=np.int64),
        width=np.asarray([rle["size"][1] for rle in rles], dtype=np.int64),
        pred_iou=np.asarray([proposal.pred_iou for proposal in proposals], dtype=np.float32),
        stability=np.asarray([proposal.stability for proposal in proposals], dtype=np.float32),
    )
    if path.is_file():
        temporary.unlink()
    else:
        temporary.replace(path)


def load_proposals(path: Path) -> list[Proposal]:
    """Read proposals written by :func:`save_proposals`."""
    with np.load(path, allow_pickle=True) as payload:
        return [
            Proposal(
                mask=coco_mask.decode(
                    {"size": [int(height), int(width)], "counts": counts}
                ).astype(bool),
                pred_iou=float(predicted_iou),
                stability=float(stability),
            )
            for counts, height, width, predicted_iou, stability in zip(
                payload["counts"],
                payload["height"],
                payload["width"],
                payload["pred_iou"],
                payload["stability"],
            )
        ]
