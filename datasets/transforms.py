"""Image transform pipelines for finetuning.

Two-stage design:

  1. **Augmentation pipeline** (resize, crop, flip, color jitter, ...) ends with
     ``ToTensor()`` so the output is a float ``[0, 1]`` tensor of shape
     ``(3, H, W)``. This stage is *backbone-agnostic*.
  2. **Backbone normalize** (per-channel mean/std subtraction) is appended at
     construction time, using the values reported by the backbone's HuggingFace
     processor (``model.processor.image_processor``).

This way one transform module works for every VLM in ``models/`` — only the
final ``Normalize`` differs.

Use ``build_transform(processor, train=...)`` to get a ready-to-use callable.
"""

from __future__ import annotations

from torchvision import transforms


def _imagesize_to_int(image_size) -> int:
    """HuggingFace processors expose image_size as int, dict, or SizeDict.

    Three shapes in the wild:
      * ``{"height": H, "width": W}``   — SigLIP2
      * ``{"shortest_edge": S}``        — CLIP (it resizes the short side, then
        centre-crops to ``crop_size``); the square side we want is S, because
        every recipe here squashes to a square anyway.
      * a bare int, or a SizeDict object with ``.height`` / ``.width``.
    """
    if isinstance(image_size, dict):
        if "shortest_edge" in image_size:
            return int(image_size["shortest_edge"])
        h, w = image_size["height"], image_size["width"]
        if h != w:
            raise ValueError(f"Non-square image_size {image_size!r} not supported.")
        return h
    if hasattr(image_size, "height") and getattr(image_size, "height", None) is not None:
        h, w = image_size.height, image_size.width
        if h != w:
            raise ValueError(f"Non-square image_size {image_size!r} not supported.")
        return h
    if hasattr(image_size, "shortest_edge"):
        return int(image_size.shortest_edge)
    return int(image_size)


def _read_processor_stats(processor):
    """Pull (image_size, mean, std) out of an HF image processor."""
    img_proc = processor.image_processor if hasattr(processor, "image_processor") else processor
    return (
        _imagesize_to_int(img_proc.size),
        list(img_proc.image_mean),
        list(img_proc.image_std),
    )


def vlm_norm_stats(vlm) -> tuple[list[float], list[float]]:
    """``(mean, std)`` for a backbone, HF processor or not.

    Not every backbone ships an HF image processor: DINOv3.txt loads through
    ``torch.hub`` and carries torchvision transforms instead, so
    ``adapter.vlm.processor`` raises ``AttributeError`` on it. Backbones in that
    position expose :meth:`image_normalization` instead. Everything that needs
    pixel statistics should come through here rather than reaching for
    ``.processor`` directly.
    """
    processor = getattr(vlm, "processor", None)
    if processor is not None:
        img_proc = getattr(processor, "image_processor", processor)
        return list(img_proc.image_mean), list(img_proc.image_std)
    if hasattr(vlm, "image_normalization"):
        return vlm.image_normalization()
    raise AttributeError(
        f"{type(vlm).__name__} exposes neither an HF `processor` nor "
        "`image_normalization()`; cannot determine pixel normalisation. "
        "Add image_normalization() to the backbone wrapper."
    )


def build_region_transform_stats(
    image_size: int, mean, std, *, letterbox: bool = False
) -> transforms.Compose:
    """Deterministic resize + normalize from explicit stats (no processor needed).

    The processor-free core of :func:`build_region_transform`, so backbones
    without an HF processor (DINOv3.txt) can use the same region pipeline.
    """
    size = int(image_size)
    resize = (
        LetterboxSquare(size, mean) if letterbox
        else transforms.Resize((size, size), antialias=True)
    )
    return transforms.Compose([
        resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def build_region_transform_for_vlm(vlm, *, image_size, letterbox: bool = False):
    """Region transform for ANY backbone. Uses the HF processor when the backbone
    ships one, else falls back to :func:`build_region_transform_stats` from
    :func:`vlm_norm_stats` — DINOv3.txt has no HF processor, so the eval paths must
    not reach for ``vlm.processor`` directly."""
    processor = getattr(vlm, "processor", None)
    if processor is not None:
        return build_region_transform(processor, image_size=image_size, letterbox=letterbox)
    mean, std = vlm_norm_stats(vlm)
    return build_region_transform_stats(int(image_size), mean, std, letterbox=letterbox)


def build_eval_transform_for_vlm(vlm, *, image_size: int, resize_mode: str = "squash"):
    """Eval transform for any backbone, HF processor or not.

    ``image_size`` should come from ``adapter.image_size`` so that a
    ``models.input_resolution`` override is honoured (it equals the backbone's
    native size when no override is set).
    """
    mean, std = vlm_norm_stats(vlm)
    if resize_mode == "resize_crop":
        resize_ops = [
            transforms.Resize(int(image_size * 256 / 224), antialias=True),
            transforms.CenterCrop(image_size),
        ]
    elif resize_mode == "squash":
        resize_ops = [transforms.Resize((image_size, image_size), antialias=True)]
    else:
        raise ValueError(f"Unknown resize_mode {resize_mode!r}; use squash|resize_crop.")
    return transforms.Compose([
        *resize_ops,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def build_train_transform(
    processor,
    *,
    random_resized_crop: bool = True,
    horizontal_flip: bool = True,
    color_jitter: float | None = 0.4,
):
    """Standard ImageNet training augmentation, normalized for ``processor``.

    Args:
        processor: HuggingFace image/video processor exposing ``image_processor``.
        random_resized_crop: If True, ``RandomResizedCrop``; otherwise
            ``Resize`` + ``RandomCrop``.
        horizontal_flip: Adds ``RandomHorizontalFlip(0.5)``.
        color_jitter: Strength for brightness/contrast/saturation jitter; pass
            ``None`` to disable.
    """
    image_size, mean, std = _read_processor_stats(processor)

    ops: list = []
    if random_resized_crop:
        ops.append(transforms.RandomResizedCrop(image_size, antialias=True))
    else:
        ops.append(transforms.Resize(int(image_size * 256 / 224), antialias=True))
        ops.append(transforms.RandomCrop(image_size))
    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if color_jitter is not None and color_jitter > 0:
        ops.append(transforms.ColorJitter(
            brightness=color_jitter,
            contrast=color_jitter,
            saturation=color_jitter,
        ))
    ops.append(transforms.ToTensor())  # → float [0, 1]
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def build_eval_transform(processor, *, resize_mode: str = "squash"):
    """Deterministic eval pipeline, then normalize.

    ``resize_mode``:
      - ``"squash"`` (default): resize the whole image to
        ``image_size × image_size`` (no crop). This keeps the full frame and
        matches SigLIP's native square preprocessing — the previous CLIP-style
        ``Resize(256/224)`` + ``CenterCrop`` cropped ~12.5% of the frame and
        lowered SigLIP zero-shot accuracy relative to the released checkpoints.
        Default because the project is SigLIP-centric.
      - ``"center_crop"``: resize the short side to ``256/224 * image_size``
        then center-crop — the standard ImageNet/CLIP eval pipeline, which
        discards the image borders.
    """
    image_size, mean, std = _read_processor_stats(processor)
    if resize_mode == "center_crop":
        resize_ops = [
            transforms.Resize(int(image_size * 256 / 224), antialias=True),
            transforms.CenterCrop(image_size),
        ]
    elif resize_mode == "squash":
        resize_ops = [transforms.Resize((image_size, image_size), antialias=True)]
    else:
        raise ValueError(f"resize_mode must be 'center_crop' or 'squash', got {resize_mode!r}")
    return transforms.Compose([
        *resize_ops,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def build_transform(processor, *, train: bool, resize_mode: str = "squash", **train_kwargs):
    """Convenience: dispatch to train or eval transform.

    ``resize_mode`` applies only to the eval transform (default ``"squash"`` —
    SigLIP's native square geometry; pass ``"center_crop"`` for CLIP-style eval).
    """
    if train:
        return build_train_transform(processor, **train_kwargs)
    return build_eval_transform(processor, resize_mode=resize_mode)


class LetterboxSquare:
    """Resize the longest side to ``size`` preserving aspect ratio, then pad to a
    ``size×size`` square (centred). The pad colour is the per-channel mean, so
    after ``Normalize`` the padding is ~0 (neutral). Operates on a PIL image.

    The geometry comes from :func:`util.boxes.letterbox_params` — the same
    floats the box re-map (``util.boxes.letterbox_remap_cxcywh``, applied by
    ``OwlDetectionCollator`` with ``letterbox``) uses, rounded to pixels only
    here at the last step, so image and boxes agree to sub-pixel.
    """

    def __init__(self, size: int, mean):
        self.size = int(size)
        self.fill = tuple(int(round(m * 255)) for m in mean)

    def __call__(self, img):
        from PIL import Image

        from util.boxes import letterbox_params

        w, h = img.size
        sx, sy, ox, oy = letterbox_params(w, h)
        nw, nh = max(1, round(sx * self.size)), max(1, round(sy * self.size))
        img = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new(img.mode, (self.size, self.size), self.fill)
        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def build_region_transform(
    processor, *, image_size: int | None = None, letterbox: bool = False
) -> transforms.Compose:
    """Deterministic resize + normalize for region/detection finetuning.

    ``image_size`` overrides the processor's native size (for high-res runs).
    ``letterbox=False`` (default) square-resizes (warps aspect, but normalised
    bboxes map straight through). ``letterbox=True`` preserves aspect ratio by
    padding to square — the box re-map lives in ``OwlDetectionCollator``.
    """
    native, mean, std = _read_processor_stats(processor)
    size = int(image_size) if image_size is not None else native
    resize = (
        LetterboxSquare(size, mean) if letterbox
        else transforms.Resize((size, size), antialias=True)
    )
    return transforms.Compose([
        resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
