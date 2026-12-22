"""Collate ``HierarchyCrops`` samples into a crop-level batch for SigLIP.

A DataLoader hands this collator a list of ``(global_img, label, meta)`` items
(see :class:`~datasets.hierarchy_crops.hierarchy_crops.HierarchyCrops`). Each
image contributes a variable number of crops, so — like
:class:`~datasets.collate_region.RegionCollator` — we flatten crops across the
batch into a single region axis ``R`` and keep an index back to each image.
Unlike ``RegionCollator`` (which pools patch tokens of the full image), here
each crop is its own pixel image, ready to encode as a SigLIP image-tower input
paired with its local caption(s).

The collator makes **no** caption decision: it carries through whatever captions
the dataset put on each crop. Caption selection belongs to the dataset
(``augment_mode``: ``sample`` → one per crop, ``all`` → the full ladder) and/or
to the training step. ``crop_captions[i]`` is therefore a *list* (length 1 for
``sample``/``basic``).

Output dict
-----------
``crop_pixel_values``  ``(R, 3, H, W)`` — stacked crop tensors.
``crop_captions``      list[list[str]] of length R — the caption(s) for each crop.
``crop_image_idx``     ``(R,)`` long — which batch image each crop came from.
``crop_meta``          list[dict] of length R — passthrough (object_id,
                       basic_label, salience, bbox, hard_negatives).
``global_pixel_values``/``global_texts`` — included when ``include_global=True``.
``diag``               ``{"images", "crops", "images_without_crops"}``.

Stateless and safe across DataLoader workers.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image

#: Size of the 1×1 placeholder image a load failure collapses to. Skip detection
#: should use :func:`is_skipped` on the meta flag, not this size — the constant
#: is kept only to build the sentinel image.
_SKIP_SENTINEL_SIZE = (1, 1)


def make_skipped_sample() -> tuple:
    """The ``(img, label, meta)`` an unreadable source item collapses to.

    A 1×1 placeholder image, no label, and ``meta`` flagged ``_skipped`` with no
    crops. The training collators drop it (no crops, and :func:`is_skipped`
    excludes it from the global pairs); ``__len__`` is preserved by the caller so
    the deterministic val carve over image indices is unaffected.
    """
    return Image.new("RGB", _SKIP_SENTINEL_SIZE), None, {"crops": [], "_skipped": True}


def is_skipped(meta) -> bool:
    """True if ``meta`` is a load-failure sentinel (see :func:`make_skipped_sample`)."""
    return bool(isinstance(meta, dict) and meta.get("_skipped"))


def iter_crop_global_pairs(img, meta, *, include_global: bool):
    """Yield ``(kind, image, text)`` selection pairs for one HierarchyCrops item.

    Single source of truth for what a crop fine-tune batch draws from each item
    (shared by ``collate_hierarchy_crops``, ``collate_shuffled`` via
    ``group_crop_global_pairs``, and ``ShuffledCropStream``):

    * one ``("crop", crop_image, captions[0])`` per crop that has a caption;
    * when ``include_global`` and the item is not a skipped sentinel and has a
      non-empty ``global_caption``, one ``("global", whole_image, caption)``.

    ``image`` is whatever the dataset stored (a PIL image when built
    ``transform=None``); the caller applies any transform.
    """
    for crop in (meta.get("crops") or []):
        caps = crop.get("captions") or []
        if caps:
            yield "crop", crop["image"], caps[0]
    if include_global and not is_skipped(meta):
        cap = (meta.get("global_caption") or "").strip()
        if cap:
            yield "global", img, cap


def group_crop_global_pairs(pairs, transform) -> dict:
    """Group ``(kind, image, text)`` pairs into the ``{"crop", "global"}`` batch.

    Applies ``transform`` to each image and stacks per group; each group is
    ``{"pixel_values": (M,3,H,W), "text_labels": [M]}`` or ``None`` when empty.
    Raises ``ValueError`` when no pair survives (no crops and no globals).
    """
    crop_px, crop_txt, glob_px, glob_txt = [], [], [], []
    for kind, image, text in pairs:
        tensor = transform(image)
        if kind == "crop":
            crop_px.append(tensor)
            crop_txt.append(text)
        else:
            glob_px.append(tensor)
            glob_txt.append(text)
    crop = {"pixel_values": torch.stack(crop_px), "text_labels": crop_txt} if crop_px else None
    glob = {"pixel_values": torch.stack(glob_px), "text_labels": glob_txt} if glob_px else None
    if crop is None and glob is None:
        raise ValueError(
            "crop batch produced no crop or global pairs; increase batch_size "
            "or check annotation coverage / min_salience."
        )
    return {"crop": crop, "global": glob}


def _stack_pixels(tensors: list, what: str):
    """Stack pre-transformed crop/global tensors into ``(N, 3, H, W)``.

    Fails fast with an actionable message instead of letting ``torch.stack``
    raise a cryptic error: stacking requires every item to be a tensor of the
    *same* shape, so the dataset must apply a fixed-size transform (e.g.
    ``Resize((H, W))`` + ``ToTensor``). PIL crops (``transform=None``) or an
    aspect-preserving resize (varying H/W) cannot be stacked.
    """
    if not tensors:
        return None
    bad = next((t for t in tensors if not isinstance(t, torch.Tensor)), None)
    if bad is not None:
        raise TypeError(
            f"{what}: expected pre-transformed torch.Tensor crops, got "
            f"{type(bad).__name__}. Give the dataset a fixed-size transform "
            f"(e.g. Resize((H, W)) + ToTensor) so crops stack into (N, 3, H, W)."
        )
    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) != 1:
        raise ValueError(
            f"{what}: crop tensors have mismatched shapes {sorted(shapes)}; use a "
            f"fixed-size transform (e.g. Resize((H, W))) so all crops share one shape."
        )
    return torch.stack(tensors)


@dataclass
class HierarchyCropsCollator:
    """Flatten per-image hierarchy samples into a crop-level batch.

    Args:
        include_global: Also emit ``global_pixel_values`` / ``global_texts``
                        for the image-level pairs.
    """

    include_global: bool = False

    def __call__(self, batch: list[tuple]) -> dict:
        crop_tensors, crop_captions, crop_image_idx, crop_meta = [], [], [], []
        global_tensors, global_texts = [], []
        images_without_crops = 0

        for image_slot, (global_img, _label, meta) in enumerate(batch):
            crops = meta.get("crops", []) if isinstance(meta, dict) else []
            if self.include_global:
                global_tensors.append(global_img)
                global_texts.append(meta.get("global_caption") or "")
            if not crops:
                images_without_crops += 1
                continue
            for crop in crops:
                crop_tensors.append(crop["image"])
                crop_captions.append(list(crop.get("captions") or []))
                crop_image_idx.append(image_slot)
                crop_meta.append({
                    "object_id": crop.get("object_id"),
                    "basic_label": crop.get("basic_label"),
                    "salience": crop.get("salience"),
                    "bbox_xyxy": crop.get("bbox_xyxy"),
                    "hard_negatives": crop.get("hard_negatives", []),
                })

        out = {
            "crop_pixel_values": _stack_pixels(crop_tensors, "crop_pixel_values"),
            "crop_captions": crop_captions,
            "crop_image_idx": torch.tensor(crop_image_idx, dtype=torch.long),
            "crop_meta": crop_meta,
            "diag": {
                "images": len(batch),
                "crops": len(crop_tensors),
                "images_without_crops": images_without_crops,
            },
        }
        if self.include_global:
            out["global_pixel_values"] = _stack_pixels(global_tensors, "global_pixel_values")
            out["global_texts"] = global_texts
        return out
