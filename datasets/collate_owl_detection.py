"""Collator for OWL-style open-vocabulary detection finetuning.

Turns a list of ``(image_tensor, _label, meta)`` samples — where ``meta`` carries
an ``objects_parts_structured`` annotation (``meta["annotation"]``) and,
optionally, SAM-refined boxes (``meta["refinement"]``, a
:class:`localization.schema.RefinedImage`) — into a **detection batch**: per
image, a set of ground-truth boxes (image-normalised ``cxcywh`` in ``[0, 1]``)
each labelled with a text query, plus a batch-level **query bank** (the union of
the labels appearing in the batch, deduplicated). The query bank is what gives
the OWL classification loss its negatives: a label present in one image is an
in-batch negative for every other image (the "in-image + in-batch" scheme).

Box source, per object (configurable via ``box_source``):
    * ``refined`` (default) — the SAM-refined box (``RefinedObject.box``, pixel
      coords in the *original* image size), normalised by that size; falls back
      to the annotation's normalised box when no refinement exists for the
      object.
    * ``annotation`` — always the annotation's normalised bounding box.

Because boxes are kept in normalised coordinates and the detection transform is
a plain square resize (no crop), they map directly into the model input frame.

Output dict
-----------
``pixel_values``   ``(B, 3, H, W)`` — every image in the batch (zero-GT images
                   included: they contribute background tokens + negatives).
``gt_boxes``       list[B] of ``(G_i, 4)`` float cxcywh in ``[0, 1]``.
``gt_query_idx``   list[B] of ``(G_i,)`` long — column into ``query_strings``.
``gt_labels``      list[B] of list[str] — per-box label text (for metrics).
``query_strings``  list[Q] — the batch query bank (dedup, lower-cased).
``diag``           dict with batch-level counts.

Stateless and safe across DataLoader workers.
"""
from __future__ import annotations

import random as _random
from dataclasses import dataclass

import torch

from datasets.api_schema.objects_parts_structured.types import (
    ImageAnnotation,
    ObjectAnnotation,
)
from datasets.collate_region import _global_caption, _object_passes_filter
from datasets.crop_aug import CropAugment
from datasets.det_mosaic import copy_paste, mosaic_tile
from datasets.hierarchy_crops.collate import is_skipped
from util.boxes import box_xyxy_to_cxcywh, letterbox_remap_cxcywh, object_norm_box

_BOX_SOURCES = ("refined", "annotation")


@dataclass
class OwlDetectionCollator:
    """Collate per-image samples into an OWL detection batch.

    Args:
        box_source: ``"refined"`` (SAM-refined boxes, fall back to annotation) or
            ``"annotation"``.
        label_source: object attribute used as the text query — ``"basic_label"``
            (default) or ``"brief_description"`` (falls back to basic_label).
        min_salience / min_bbox_norm_area / drop_fully_occluded / include_parts:
            object filters, mirroring :class:`~datasets.collate_region.RegionCollator`.
        max_boxes_per_image: cap on GT boxes per image (top by salience).
        crop_aug: optional :class:`~datasets.crop_aug.CropAugment` applied per
            image (train only) — sometimes crops a random sub-window and maps the
            GT boxes into it, dropping boxes left barely visible. ``None`` (the
            default, used for validation) means deterministic whole-image resize.
        mosaic_prob: probability of tiling each full group of 4 batch images into
            one mosaic frame (train only; 0 = off). See :mod:`datasets.det_mosaic`.
        mosaic_center_jitter: ± jitter of the 2×2 split centre for mosaic.
        copy_paste_prob: per-image probability of pasting a few objects from
            another batch image onto it (train only; 0 = off).
        copy_paste_max: max objects pasted per copy-paste application.
    """

    box_source: str = "refined"
    label_source: str = "basic_label"
    min_salience: float = 0.0
    min_bbox_norm_area: float = 0.005
    drop_fully_occluded: bool = True
    include_parts: bool = True
    max_boxes_per_image: int = 50
    letterbox: bool = False   # boxes re-mapped to match an aspect-preserving (pad) resize
    crop_aug: CropAugment | None = None
    mosaic_prob: float = 0.0
    mosaic_center_jitter: float = 0.0
    copy_paste_prob: float = 0.0
    copy_paste_max: int = 3
    # Global-caption auxiliary (train only): when True, also emit each captioned
    # image paired with its image-level caption (API ``image_summary`` → DataComp
    # ``caption`` fallback) for a whole-image ↔ caption term. The UN-augmented full
    # image is stashed (detection crop/mosaic aug would break the caption match).
    include_global: bool = False
    global_caption_max_chars: int = 200

    def __post_init__(self) -> None:
        if self.box_source not in _BOX_SOURCES:
            raise ValueError(
                f"box_source={self.box_source!r} invalid; choose {_BOX_SOURCES}."
            )
        if self.label_source not in ("basic_label", "brief_description"):
            raise ValueError(
                f"label_source={self.label_source!r} invalid; "
                "choose 'basic_label' or 'brief_description'."
            )

    def _label_of(self, obj: ObjectAnnotation) -> str:
        if self.label_source == "brief_description":
            text = (obj.brief_description or "").strip()
            if text:
                return text
        return (obj.basic_label or "object").strip()

    def _cross_image_aug(self, px, boxes, qidx, labels, *, rng=_random):
        """Apply copy-paste then mosaic over the assembled per-image lists.

        Mutates nothing in place that the caller still needs; returns possibly
        shorter, recombined lists (mosaic merges groups of 4 → 1). All off by
        default (probabilities 0.0).

        Randomness comes from the process-global ``random`` module (injectable
        via ``rng`` for tests). Run-level reproducibility is real, not
        aspirational: ``finetune.repro.seed_everything`` seeds ``random``
        in-process, and its ``worker_init_fn`` (threaded through every task's
        ``make_dataloader``) reseeds it deterministically per (rank, worker).
        A collator-owned ``random.Random(seed)`` would be WORSE — the instance
        pickles identically into every worker, correlating augmentation across
        shards and epochs.
        """
        if self.copy_paste_prob > 0.0 and len(px) >= 2:
            for i in range(len(px)):
                if rng.random() >= self.copy_paste_prob:
                    continue
                j = rng.randrange(len(px))
                if j == i:
                    j = (j + 1) % len(px)
                new_px, pasted, src_idx = copy_paste(
                    px[i], px[j], boxes[j], rng=rng, max_paste=self.copy_paste_max,
                )
                if src_idx:
                    px[i] = new_px
                    boxes[i] = torch.cat([boxes[i], pasted], dim=0)
                    qidx[i] = torch.cat([qidx[i], qidx[j][src_idx]], dim=0)
                    labels[i] = labels[i] + [labels[j][k] for k in src_idx]

        if self.mosaic_prob > 0.0 and len(px) >= 4:
            out_px, out_boxes, out_qidx, out_labels = [], [], [], []
            n_full = len(px) // 4
            for g in range(n_full):
                grp = range(g * 4, g * 4 + 4)
                if rng.random() < self.mosaic_prob:
                    m_px, m_boxes = mosaic_tile(
                        [(px[k], boxes[k]) for k in grp],
                        rng=rng, center_jitter=self.mosaic_center_jitter,
                    )
                    out_px.append(m_px)
                    out_boxes.append(torch.cat(m_boxes, dim=0))
                    out_qidx.append(torch.cat([qidx[k] for k in grp], dim=0))
                    out_labels.append([lab for k in grp for lab in labels[k]])
                else:
                    for k in grp:
                        out_px.append(px[k]); out_boxes.append(boxes[k])
                        out_qidx.append(qidx[k]); out_labels.append(labels[k])
            for k in range(n_full * 4, len(px)):   # leftover (< 4) images pass through
                out_px.append(px[k]); out_boxes.append(boxes[k])
                out_qidx.append(qidx[k]); out_labels.append(labels[k])
            px, boxes, qidx, labels = out_px, out_boxes, out_qidx, out_labels

        return px, boxes, qidx, labels

    def __call__(self, batch: list[tuple]) -> dict:
        pixel_values: list[torch.Tensor] = []
        gt_boxes_per_image: list[torch.Tensor] = []
        gt_query_idx_per_image: list[torch.Tensor] = []
        gt_labels_per_image: list[list[str]] = []

        # Global-caption auxiliary (whole image ↔ its caption); empty unless
        # include_global. Captured from the clean resize before any crop/mosaic aug.
        global_pixel_list: list[torch.Tensor] = []
        global_texts: list[str] = []

        query_to_idx: dict[str, int] = {}
        query_strings: list[str] = []
        n_objects_total = 0
        n_dropped_filter = 0
        n_dropped_degenerate = 0
        n_dropped_crop_aug = 0
        n_skipped = 0

        def query_index(label: str) -> int:
            key = label.lower()
            idx = query_to_idx.get(key)
            if idx is None:
                idx = len(query_strings)
                query_to_idx[key] = idx
                query_strings.append(key)
            return idx

        for img_tensor, _label, meta in batch:
            # Unreadable source images collapse to a `_skipped` sentinel
            # (`make_skipped_sample`: a raw 1x1 PIL placeholder that never went
            # through the resize→tensor transform). The crop collate drops these;
            # the detection batch must too, otherwise the placeholder PIL reaches
            # `torch.stack(pixel_values)` below and raises "expected Tensor ...
            # but got Image". Dropping just shrinks the batch — losses are
            # per-image, so a smaller batch is harmless.
            if is_skipped(meta):
                n_skipped += 1
                continue
            ann = meta.get("annotation") if isinstance(meta, dict) else None
            refinement = meta.get("refinement") if isinstance(meta, dict) else None

            # Global term: pair the clean (pre-aug) full image with its caption.
            # Done here, before crop_aug/mosaic mutate img_tensor below, so the
            # caption always describes the image it is aligned to. Independent of
            # the box set — even zero-GT images contribute a global pair.
            if self.include_global and isinstance(ann, ImageAnnotation):
                cap = _global_caption(ann, meta, self.global_caption_max_chars)
                if cap:
                    global_pixel_list.append(img_tensor)
                    global_texts.append(cap)

            boxes_xyxy: list[tuple[float, float, float, float]] = []
            qidx: list[int] = []
            labels: list[str] = []

            if isinstance(ann, ImageAnnotation):
                # Filter + rank objects (top-K by salience, id tie-break).
                kept: list[ObjectAnnotation] = []
                for obj in ann.objects:
                    n_objects_total += 1
                    if not _object_passes_filter(
                        obj,
                        min_salience=self.min_salience,
                        min_bbox_norm_area=self.min_bbox_norm_area,
                        drop_fully_occluded=self.drop_fully_occluded,
                        include_parts=self.include_parts,
                    ):
                        n_dropped_filter += 1
                        continue
                    kept.append(obj)
                kept.sort(key=lambda o: (-o.salience, o.id))
                if len(kept) > self.max_boxes_per_image:
                    kept = kept[: self.max_boxes_per_image]

                for obj in kept:
                    box = object_norm_box(obj, refinement, self.box_source,
                                          clamp=True, reject_degenerate=True)
                    if box is None:
                        n_dropped_degenerate += 1
                        continue
                    boxes_xyxy.append(box)
                    label = self._label_of(obj)
                    qidx.append(query_index(label))
                    labels.append(label)

            boxes_t = box_xyxy_to_cxcywh(
                torch.tensor(boxes_xyxy, dtype=torch.float32).reshape(-1, 4)
            )
            # Aspect-preserving (letterbox) resize re-maps boxes from the original
            # frame into the padded square frame, matching LetterboxSquare on the
            # image side. The original size comes from the dataset meta (the
            # actual loaded image — the same size LetterboxSquare saw), falling
            # back to the refinement's recorded size. Without either the GT
            # would silently stay in the un-padded frame (misaligned), so
            # fail fast instead.
            if self.letterbox and boxes_t.numel():
                src_size = (meta.get("image_size") if isinstance(meta, dict) else None) \
                    or (refinement.image_size if refinement is not None else None)
                if src_size is None:
                    raise ValueError(
                        "OwlDetectionCollator(letterbox=True): original image "
                        "size unavailable (no meta['image_size'] and no "
                        "refinement) — boxes cannot be remapped into the "
                        "letterboxed frame."
                    )
                boxes_t = letterbox_remap_cxcywh(boxes_t, src_size)
            # Crop augmentation (train only): maybe replace the image with a random
            # sub-window and re-map / re-filter the GT boxes into it. The dropped
            # boxes' labels stay in the query bank (harmless extra negatives); the
            # surviving boxes keep their query ids via ``keep_idx``.
            if self.crop_aug is not None:
                img_tensor, boxes_t, keep_idx = self.crop_aug(img_tensor, boxes_t)
                keep = keep_idx.tolist()
                if len(keep) != len(qidx):
                    n_dropped_crop_aug += len(qidx) - len(keep)
                    qidx = [qidx[k] for k in keep]
                    labels = [labels[k] for k in keep]

            pixel_values.append(img_tensor)
            gt_boxes_per_image.append(boxes_t)
            gt_query_idx_per_image.append(torch.tensor(qidx, dtype=torch.long))
            gt_labels_per_image.append(labels)

        if not pixel_values:
            # Every image in the batch was an unreadable/skipped sentinel — there
            # is nothing to stack. Astronomically unlikely (needs a whole batch of
            # corrupt files), but fail loudly rather than emit a cryptic
            # torch.stack error.
            raise ValueError(
                f"OwlDetectionCollator: all {len(batch)} images in this batch "
                "were unreadable/skipped sentinels; cannot build a detection "
                "batch. Check the dataset image files."
            )

        # Cross-image augmentation (train only — off via default 0.0 probs, so
        # the val collator is untouched). Query ids index the shared batch bank,
        # so combining boxes across images needs no re-indexing.
        pixel_values, gt_boxes_per_image, gt_query_idx_per_image, gt_labels_per_image = (
            self._cross_image_aug(
                pixel_values, gt_boxes_per_image,
                gt_query_idx_per_image, gt_labels_per_image,
            )
        )

        n_images = len(pixel_values)
        n_boxes = sum(b.shape[0] for b in gt_boxes_per_image)
        return {
            "pixel_values": torch.stack(pixel_values, dim=0),
            "gt_boxes": gt_boxes_per_image,
            "gt_query_idx": gt_query_idx_per_image,
            "gt_labels": gt_labels_per_image,
            "query_strings": query_strings,
            # Whole-image ↔ caption pairs for the optional global term (None/[] when
            # include_global is off, which the task reads as "skip the global loss").
            "global_pixel_values": (
                torch.stack(global_pixel_list, dim=0) if global_pixel_list else None
            ),
            "global_texts": global_texts,
            "diag": {
                "images": n_images,
                "boxes": n_boxes,
                "queries": len(query_strings),
                "objects_total": n_objects_total,
                "dropped_filter": n_dropped_filter,
                "dropped_degenerate": n_dropped_degenerate,
                "dropped_crop_aug": n_dropped_crop_aug,
                "skipped": n_skipped,
                "avg_boxes_per_image": n_boxes / max(1, n_images),
            },
        }
