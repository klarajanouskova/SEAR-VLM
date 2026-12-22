"""Mask-native Alpha-CLIP GT-region recognition runner.

Per GT instance, deliver the region to Alpha-CLIP through its **alpha channel**
(a soft foreground mask, or a box rectangle when no mask exists) and re-encode
the ViT, then score the region embedding against the dataset's candidate class
bank with :class:`RegionRecognitionMeter`.

Each row is a ``(kind, model)`` pair, so the same conditioning can be compared
across backbones:

- kind ``alpha``      — region as a soft alpha mask (Alpha-CLIP's native path;
  requires an alpha-capable model).
- kind ``masked_crop_alpha`` — the region as BOTH: a square 1.5x box crop whose
  alpha channel carries the mask restricted to that crop. This is the readout
  Alpha-CLIP actually publishes region recognition with (see
  :data:`~evaluation.dense.region_embedders.MASKED_CROP_ALPHA`), so it is the
  only kind here whose cells are comparable to that paper's tables.
- kind ``crop``       — tight-box crop of the region, whole-image alpha.
- kind ``full_image`` — whole image, whole-image alpha (region-agnostic floor).
- kind ``mask_inversion`` — MaskInversion (arXiv:2407.20034): per-region
  test-time optimisation of a localized embedding against the region mask, on a
  frozen backbone. Unlike the three above it needs GRADIENTS and runs per IMAGE
  (one trunk capture shared by that image's regions), so it has its own encode
  path rather than the batched no-grad one.

``crop``/``full_image`` run on ANY backbone through its
:class:`~models.finetune_adapter.FinetuneAdapter` (plain CLIP included), which is
what makes "does Alpha-CLIP's mask beat vanilla CLIP's crop?" a controlled
question.

Region geometry is the GT instance's by default; with a
:class:`~evaluation.dense.region_source.RegionSourceOptions` it comes from
:func:`resolve_region` instead (e.g. precomputed SAM3 text-prompted masks), and
is resolved ONCE per instance and shared by every row.

Because the alpha channel changes the patch embedding, every region needs its own
ViT forward. Region jobs are streamed through a bounded rolling buffer and run in
fixed-size batches (across image boundaries) for GPU efficiency; per row we
report wall time + throughput.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from datasets.instances import EvalSample
from datasets.transforms import build_eval_transform
from evaluation.dense.region_embedders import (
    KEY_BIAS_READOUT,
    MASK_INVERSION_VARIANTS,
    MASKED_CROP_ALPHA,
)
from evaluation.dense.region_recognition.metrics import RegionRecognitionMeter
from evaluation.predictions import topk_record
from evaluation.scoring import contrastive_scores, format_prompts
from models.alphaclip import ALPHA_FOREGROUND, ALPHA_MEAN, ALPHA_STD

logger = logging.getLogger(__name__)

#: Conditioning kinds (how the region reaches the encoder).
#:
#: The MaskInversion family and ``key_bias_pool`` are taken from
#: :mod:`evaluation.dense.region_embedders` rather than respelled here: that
#: module owns the ladder for the readout-axis surface (refexp / LVIS / FG-OVD)
#: and this runner serves the SAME rungs on the core region + SACo benchmarks,
#: so a variant that means one thing there and another here — or exists there and
#: not here — is exactly the drift the shared table prevents.
KINDS: tuple[str, ...] = (
    "alpha", MASKED_CROP_ALPHA, "crop", "full_image",
    *MASK_INVERSION_VARIANTS, KEY_BIAS_READOUT,
)

#: The kinds served by the MaskInversion optimiser rather than by a plain
#: batched forward (:func:`_encode_mask_inversion`).
_MI_KINDS: frozenset[str] = frozenset(MASK_INVERSION_VARIANTS) | {KEY_BIAS_READOUT}


@dataclass
class MaskInversionOptions:
    """Knobs for the ``mask_inversion`` kind (see :mod:`maskinversion.inversion`).

    ``mask_size`` resizes every region mask to a fixed square before the
    optimisation. Two reasons, both load-bearing: MaskInversion resizes its
    explainability map to the MASK resolution, so a per-image native resolution
    would make cost scale with image area (measured up to ~590 ms/region on
    large ObjectNet frames); and a batch of regions must share one ``(H, W)``,
    which native GT masks do not guarantee. The square matches the engine's own
    SQUASH preprocessing (:func:`maskinversion.legrad.preprocess_image` resizes
    to a square), so mask and map stay aligned.

    ``max_regions`` caps how many regions are optimised in one call. MaskInversion
    holds per-region activations: 19.1 GB peak at R=30 and OOM at R=100 on 32 GB
    in the authors' own measurements, and crowded splits reach ~62 regions/image
    — so images are chunked rather than trusted to fit.
    """

    iterations: int = 10
    lr: float = 0.1
    alpha: float = 0.0
    layer_index: int = -1
    image_size: int = 336
    robust_norm_quantile: float | None = None
    mask_size: int = 448
    max_regions: int = 16
    #: Opt in to the paper's §3.3 gradient decomposition
    #: (:meth:`~maskinversion.legrad.ClipLeGrad.build_fast_decomposition`).
    #: Mathematically exact — verified against the vanilla double backward to
    #: 1.3e-15 relative in float64 — so this is a pure cost knob and does NOT
    #: change the numbers. Pays only above ~5 regions/image and scales with
    #: region count, which is why it matters most on the crowded SACo union
    #: splits (metaclip 71 regions/image, crowded 113). CLIP only; SigLIP raises.
    fast_decomposition: bool = False
    #: Map-normalisation quantile of the ``*_denoised`` / ``*_adapted`` kinds,
    #: kept SEPARATE from ``robust_norm_quantile`` on purpose: the two are
    #: different ROWS of one table, so a config has to be able to say "the
    #: vanilla row uses the official min-max AND the denoised row clips at 0.99".
    #: Required only when a denoised kind is actually requested.
    denoise_quantile: float | None = None


@dataclass
class KeyBiasOptions:
    """Knobs for the ``key_bias_pool`` kind (:func:`maskinversion.inversion.run_key_bias_pooling`).

    ONLY the optimisation knobs, mirroring the readout-axis surface
    (:class:`evaluation.dense.region_embedders.KeyBiasOptions`): the engine
    (``layer_index`` / ``image_size``) and the target geometry (``mask_size`` /
    ``max_regions``) come from :class:`MaskInversionOptions` instead, so the rung
    below MaskInversion sees the same pixels and matches the same masks — or the
    two rows stop being comparable.
    """

    iterations: int = 100
    lr: float = 0.1
    bias_l2: float = 0.0


@dataclass
class RegionModel:
    """A backbone behind a uniform ``(pixels, alpha) -> features`` surface.

    ``supports_alpha`` marks an Alpha-CLIP-style model whose visual tower ingests
    an alpha channel; only it can serve the ``alpha`` kind. Everything else runs
    the adapter's ordinary image path (for Alpha-CLIP that path injects a
    whole-image alpha internally, so ``crop``/``full_image`` stay comparable).
    """

    key: str
    vlm: object
    adapter: object
    supports_alpha: bool
    transform: Callable

    @property
    def image_size(self) -> int:
        # The ADAPTER's size, not the backbone's: a `models_eval` entry may set
        # `input_resolution` to run the tower off-native (position embeddings
        # interpolated), and the transform / warmup / whole-image alpha must all
        # follow it or they silently disagree with the pixels the model sees.
        size = getattr(self.adapter, "image_size", None)
        return int(size) if size is not None else int(self.vlm.image_size)

    def encode_images(self, pix: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
        if alpha is None:
            return self.adapter.image_features(pix)
        if not self.supports_alpha:
            raise ValueError(
                f"model {self.key!r} has no alpha channel; kind='alpha' needs an "
                "Alpha-CLIP-style backbone."
            )
        return self.vlm.model.encode_image(pix, alpha)

    def encode_texts(self, prompts: list[str]) -> torch.Tensor:
        return self.adapter.encode_class_prompts(prompts)


@dataclass
class MethodSpec:
    """One reported row: a conditioning ``kind`` evaluated with ``model``."""

    name: str
    kind: str
    model: str


@dataclass
class MethodResult:
    metrics: dict[str, float]
    timing: dict[str, float]
    records: list = field(default_factory=list)   # PredictionRecord per region


@dataclass
class _Timing:
    forward_s: float = 0.0
    n_forward_items: int = 0
    wall_s: float = 0.0
    text_s: float = 0.0
    n_regions: int = 0
    n_images: int = 0

    def as_dict(self) -> dict[str, float]:
        fwd = self.forward_s or 1e-9
        return {
            "wall_s": round(self.wall_s, 3),
            "forward_s": round(self.forward_s, 3),
            "text_encode_s": round(self.text_s, 3),
            "n_images": self.n_images,
            "n_regions": self.n_regions,
            "n_forward_items": self.n_forward_items,
            "regions_per_s": round(self.n_regions / self.wall_s, 2) if self.wall_s else 0.0,
            "forward_items_per_s": round(self.n_forward_items / fwd, 2),
            "ms_per_forward_item": round(1000.0 * fwd / max(1, self.n_forward_items), 3),
        }


def _pixel_box(box_xywh_norm, width: int, height: int) -> tuple[int, int, int, int]:
    """Normalised xywh → integer pixel (x0, y0, x1, y1), at least 1×1."""
    x, y, w, h = box_xywh_norm
    x0 = max(0, int(np.floor(x * width)))
    y0 = max(0, int(np.floor(y * height)))
    x1 = min(width, int(np.ceil((x + w) * width)))
    y1 = min(height, int(np.ceil((y + h) * height)))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _standardize(mask01: torch.Tensor) -> torch.Tensor:
    """Alpha-CLIP alpha standardisation of a [0,1] map."""
    return (mask01 - ALPHA_MEAN) / ALPHA_STD


def _alpha_from_geometry(mask, box_xywh_norm, size: int) -> torch.Tensor:
    """Soft alpha ``(1, size, size)`` under SQUASH geometry.

    Uses the segmentation mask when present (resized to the square input, the
    same way the image is squashed), else a filled box rectangle. Both are then
    standardised the way Alpha-CLIP trained its alpha channel.
    """
    if mask is not None:
        m = torch.from_numpy(np.ascontiguousarray(mask)).float()[None, None]  # (1,1,H,W)
        m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0]
        return _standardize(m)
    x, y, w, h = box_xywh_norm
    x0, y0 = int(round(x * size)), int(round(y * size))
    x1, y1 = int(round((x + w) * size)), int(round((y + h) * size))
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    m = torch.zeros(1, size, size)
    m[:, y0:y1, x0:x1] = 1.0
    return _standardize(m)


#: Alpha-CLIP's box enlargement for region classification: the GT box
#: is grown to a SQUARE of side ``scale * max(w, h)`` before cropping.
MASKED_CROP_SCALE: float = 1.5

#: Upstream pads the frame by 600px of WHITE before cropping, so a crop that
#: leaves the image is filled rather than clipped, and clamps the crop to that
#: padded frame (``eval/COCO/mask_image_test.py::masked_crop``). Reproduced
#: exactly — including the clamp — rather than approximated by "fill outside",
#: because the two differ once a box sits within 600px of needing more margin.
_MASKED_CROP_PAD: int = 600

#: Upstream's white fill for the padded region (``constant_values=255``), and the
#: mask's fill (``0``: padding is background).
_MASKED_CROP_FILL: tuple[int, int, int] = (255, 255, 255)


def _masked_crop_rect(
    box_xywh_norm, width: int, height: int, scale: float
) -> tuple[int, int, int, int]:
    """Upstream's square crop rect in ORIGINAL-image pixel coords (may go negative).

    Line-for-line ``mask_image_test.py::crop`` composed with ``masked_crop``'s
    600px pad — including its ``int()`` truncations and its asymmetric ``-1`` on
    the right/bottom clamp — so a region cropped here is the region the published
    Instance-COCO number was measured on. Coordinates are returned relative to
    the unpadded image, hence possibly negative or past the border; the caller
    fills the overhang.
    """
    # Upstream truncates the ORIGINAL float pixel bbox with int(); our rows carry
    # the normalised box, and `norm * size` lands a few ulp below the integer it
    # came from (575/848*848 == 574.9999999999999), so a bare int() would shrink
    # r by a pixel and desync the whole rect. Snap the round trip first, THEN
    # truncate — that reproduces int() on the pixel bbox for both float and
    # integer-valued boxes.
    x, y, w, h = box_xywh_norm
    tl_x = int(round(x * width, 6)) + _MASKED_CROP_PAD
    tl_y = int(round(y * height, 6)) + _MASKED_CROP_PAD
    bw = max(1, int(round(w * width, 6)))
    bh = max(1, int(round(h * height, 6)))
    pad_w, pad_h = width + 2 * _MASKED_CROP_PAD, height + 2 * _MASKED_CROP_PAD

    r = max(bh, bw)
    tl_x -= (r - bw) / 2
    tl_y -= (r - bh) / 2
    half = (scale - 1.0) / 2
    w_l = int(tl_x - half * r) if (tl_x - half * r) > 0 else 0
    w_r = int(tl_x + (1 + half) * r) if (tl_x + (1 + half) * r) < pad_w else pad_w - 1
    h_t = int(tl_y - half * r) if (tl_y - half * r) > 0 else 0
    h_b = int(tl_y + (1 + half) * r) if (tl_y + (1 + half) * r) < pad_h else pad_h - 1
    return (
        w_l - _MASKED_CROP_PAD, h_t - _MASKED_CROP_PAD,
        max(w_r, w_l + 1) - _MASKED_CROP_PAD, max(h_b, h_t + 1) - _MASKED_CROP_PAD,
    )


#: (mask frame, image frame) pairs already reported — one WARNING per distinct
#: disagreement rather than one per region, so a systematic frame mismatch across
#: a whole split is still impossible to miss while a single bad annotation does
#: not bury the run's log.
_SEEN_MASK_FRAMES: set[tuple[tuple[int, int], tuple[int, int]]] = set()


def _warn_mask_frame(mask_shape, image_shape) -> None:
    key = (tuple(mask_shape), tuple(image_shape))
    if key in _SEEN_MASK_FRAMES:
        return
    _SEEN_MASK_FRAMES.add(key)
    logger.warning(
        "mask frame %s does not match the image frame %s — the annotation's "
        "declared size disagrees with the file on disk. Falling back to the BOX "
        "rectangle for these regions (a mask in a foreign frame is not this "
        "image's GT, and stretching it onto the frame would fabricate one).",
        tuple(mask_shape), tuple(image_shape),
    )


def _masked_crop_alpha_pair(
    image, mask, box_xywh_norm, *, size: int, transform, scale: float = MASKED_CROP_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(pixels (3,S,S), alpha (1,S,S))`` under the PUBLISHED region protocol.

    The region reaches the encoder as BOTH a crop and an alpha channel: a square
    ``scale``x box crop of the pixels, and the region's mask *restricted to that
    crop* in the alpha. That is what Alpha-CLIP's region-recognition
    tables measure (:data:`MASKED_CROP_SCALE`), and it is a strictly different
    conditioning from either the ``alpha`` kind (full frame, mask channel) or the
    ``crop`` kind (tight box, no mask channel) — on a 224px/patch-16 grid a small
    object covers under one patch in the former and loses its figure/ground cue
    in the latter.

    ``mask`` is the region's boolean mask at native resolution, or ``None`` for a
    box rectangle. ``transform`` is the model's PIL→tensor transform.
    """
    from PIL import Image as _Image

    width, height = image.size
    x0, y0, x1, y1 = _masked_crop_rect(box_xywh_norm, width, height, scale)
    cw, ch = x1 - x0, y1 - y0

    # The overhang is upstream's padding, so paste rather than clamp: a clamped
    # crop would silently change the region's scale inside the frame.
    canvas = _Image.new("RGB", (cw, ch), _MASKED_CROP_FILL)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, width), min(y1, height)
    if sx1 > sx0 and sy1 > sy0:
        canvas.paste(image.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    pixels = transform(canvas)

    m = torch.zeros(1, 1, ch, cw)
    if mask is not None and mask.shape != (height, width):
        # The mask is in a DIFFERENT frame from the image it is being pasted onto,
        # so its pixel coordinates are not this image's. `_conform_mask`
        # (datasets/instances.py) cannot catch this: it compares the decoded mask
        # against the frame the annotation DECLARES, and both sides are wrong
        # together when the declaration itself is. This readout is the first that
        # opens the image and indexes the mask in the SAME pixel space, so it is
        # the first place the two can be compared at all — hence the check here
        # rather than at decode time, which never opens the file.
        #
        # Known case (2026-07-30): SACo-Gold crowded_a carries one image whose
        # entry declares 1200x600 while the JPEG is 600x1200 (no EXIF, no
        # orientation tag) and whose RLE is encoded in that same transposed frame
        # — 1 region of 50,417. Resampling the mask onto the image frame would be
        # exactly the anisotropic stretch `_conform_mask` refuses to perform on
        # GT, so fall back to the box rectangle: the same path a maskless dataset
        # takes, and no fabricated segmentation.
        _warn_mask_frame(mask.shape, (height, width))
        mask = None
    if mask is not None:
        arr = torch.from_numpy(np.ascontiguousarray(mask)).float()
        if sx1 > sx0 and sy1 > sy0:
            m[0, 0, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    else:
        bx0, by0, bx1, by1 = _pixel_box(box_xywh_norm, width, height)
        ix0, iy0 = max(bx0, x0), max(by0, y0)
        ix1, iy1 = min(bx1, x1), min(by1, y1)
        if ix1 > ix0 and iy1 > iy0:
            m[0, 0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = 1.0
    m = F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0]
    return pixels, _standardize(m)


@dataclass
class _RegionJob:
    key: tuple[int, int]           # (image_index, region_index); -1 = image-level
    pixels: torch.Tensor           # (3, S, S) cpu
    alpha: torch.Tensor | None     # (1, S, S) cpu, or None for non-alpha kinds


def _iter_jobs(
    kind: str, samples: list[EvalSample], geom: Sequence[list[tuple]], model: RegionModel,
    whole_alpha: torch.Tensor,
) -> Iterator[_RegionJob]:
    """Lazily yield the region jobs for ``kind`` (streamed → bounded memory)."""
    tf, size = model.transform, model.image_size
    alpha_kind = kind == "alpha"
    for img_idx, s in enumerate(samples):
        if kind in ("alpha", "full_image"):
            pixels = tf(s.load_image())
            if kind == "full_image":
                yield _RegionJob((img_idx, -1), pixels, whole_alpha if alpha_kind else None)
                continue
            for r, (box, mask, _miss) in enumerate(geom[img_idx]):
                yield _RegionJob((img_idx, r), pixels, _alpha_from_geometry(mask, box, size))
        elif kind == "crop":
            image = s.load_image()
            for r, (box, _mask, _miss) in enumerate(geom[img_idx]):
                x0, y0, x1, y1 = _pixel_box(box, s.width, s.height)
                yield _RegionJob((img_idx, r), tf(image.crop((x0, y0, x1, y1))), None)
        elif kind == "masked_crop_alpha":
            # Both pixels AND alpha vary per region here (the crop moves with the
            # box), so unlike `alpha` there is nothing to broadcast.
            image = s.load_image()
            for r, (box, mask, _miss) in enumerate(geom[img_idx]):
                pix, alpha = _masked_crop_alpha_pair(
                    image, mask, box, size=size, transform=tf,
                )
                yield _RegionJob((img_idx, r), pix, alpha)
        else:  # pragma: no cover
            raise ValueError(f"unknown kind {kind!r}; known: {KINDS}")


@torch.no_grad()
def _encode_jobs(
    model: RegionModel, jobs: Iterator[_RegionJob], *, batch_size: int, device, autocast_dtype,
) -> tuple[dict[tuple[int, int], torch.Tensor], _Timing]:
    """Run streamed jobs through ``model`` in fixed-size batches.

    Batches fill ACROSS image boundaries (a region's pixels are repeated with its
    own alpha), so the GPU stays saturated even on images with few regions. Only
    ``batch_size`` jobs are resident at once.
    """
    out: dict[tuple[int, int], torch.Tensor] = {}
    t = _Timing()
    buf: list[_RegionJob] = []

    def flush() -> None:
        if not buf:
            return
        pix = torch.stack([b.pixels for b in buf]).to(device, non_blocking=True)
        alpha = (
            torch.stack([b.alpha for b in buf]).to(device, non_blocking=True)
            if buf[0].alpha is not None else None
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                            enabled=autocast_dtype is not None):
            emb = model.encode_images(pix, alpha).float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t.forward_s += time.perf_counter() - t0
        t.n_forward_items += len(buf)
        emb = emb.cpu()
        for i, b in enumerate(buf):
            out[b.key] = emb[i]
        buf.clear()

    for job in jobs:
        buf.append(job)
        if len(buf) >= batch_size:
            flush()
    flush()
    return out, t


def _mask_batch(geom_row: list[tuple], size: int) -> torch.Tensor:
    """``(R, size, size)`` binary masks for one image's regions, squashed.

    Uses the segmentation mask when present, else the box rectangle — and falls
    back to the rectangle if a mask survives resizing as ALL ZERO (a region only
    a few pixels wide can vanish). That guard is not cosmetic:
    :func:`~maskinversion.inversion.run_mask_inversion` RAISES on an all-zero
    mask, so one degenerate region out of ~235k would otherwise kill a
    multi-hour run.
    """
    out = torch.empty(len(geom_row), size, size)
    for r, (box, mask, _miss) in enumerate(geom_row):
        m = None
        if mask is not None:
            arr = np.ascontiguousarray(mask)
            if arr.ndim == 3:            # (1, H, W) from some mask sources
                arr = arr[0]
            t = torch.from_numpy(arr.astype(np.float32))[None, None]
            # 'area' (not bilinear): downsampling a thin region with bilinear can
            # average it below any threshold, area keeps its fractional coverage.
            t = F.interpolate(t, size=(size, size), mode="area")[0, 0]
            m = (t > 0.5).float()
            if float(m.sum()) == 0.0:
                m = None                 # vanished — fall through to the box
        if m is None:
            x, y, w, h = box
            x0, y0 = int(np.floor(x * size)), int(np.floor(y * size))
            x1 = min(size, max(x0 + 1, int(np.ceil((x + w) * size))))
            y1 = min(size, max(y0 + 1, int(np.ceil((y + h) * size))))
            x0, y0 = min(x0, x1 - 1), min(y0, y1 - 1)   # keep >= 1 pixel in frame
            m = torch.zeros(size, size)
            m[max(0, y0):y1, max(0, x0):x1] = 1.0
        out[r] = m
    return out


def _masked_crop_seeds(vlm, image, geom_row: list[tuple]) -> torch.Tensor:
    """``(R, D)`` masked-crop embeddings for one image — the crop-init seeds.

    The seed of the ``mask_inversion_cropinit`` / ``_adapted`` rungs (the
    SigLIP2 adaptations of MaskInversion): a masked crop is a
    better region vector than the global embedding, and at ``K = 10`` steps the
    init basin dominates, so seeding there is what the adaptation *is*.

    Deliberately delegates to :func:`maskinversion.baselines.masked_crop` — the
    exact callable the standalone bench seeds with — rather than reimplementing
    mean-fill + bbox cropping. A second copy of that math is how this row would
    silently stop being the row the standalone bench measured.

    Masks arrive at NATIVE image resolution (``masked_crop`` fills background
    pixels in place and so requires the shapes to agree exactly); a row with no
    mask — box conditioning, or a localisation miss — falls back to its box
    rectangle, matching :func:`_mask_batch`'s own fallback so the seed and the
    optimisation target describe the same region.

    Cost: one backbone forward per REGION, unbatched, because ``masked_crop``
    encodes one crop at a time. That roughly doubles a cropinit row against
    plain ``mask_inversion`` (the crop forward is the same order as the 10-step
    optimisation it seeds); :class:`~evaluation.dense.region_embedders._MiSession`
    computes it once per image and shares it between ``_cropinit`` and
    ``_adapted``.

    Returned unnormalised and unscaled: :func:`~maskinversion.inversion.run_mask_inversion`
    rescales the seed to the per-mask global-embedding norm itself.
    """
    from maskinversion.baselines import masked_crop

    width, height = image.size
    out: list[torch.Tensor] = []
    for box, mask, _miss in geom_row:
        if mask is not None:
            arr = np.ascontiguousarray(mask)
            if arr.ndim == 3:                     # (1, H, W) from some mask sources
                arr = arr[0]
            m = arr.astype(bool)
            if m.shape != (height, width) or not m.any():
                m = None                          # wrong-shaped or empty — use the box
        else:
            m = None
        if m is None:
            # Clamped EXACTLY as _mask_batch clamps its own box fallback, and for
            # the same reason: a normalised box can sit partly or wholly outside
            # the frame (a localisation miss on the SAM3-box datasets), and an
            # unclamped slice then yields an all-zero mask. `masked_crop` raises
            # on one, which would kill a multi-hour run over a single region —
            # the exact failure this guard exists to prevent (it killed the
            # Visual Genome shard at ~09:52 before the clamp was added).
            x, y, w, h = box
            x0, y0 = int(np.floor(x * width)), int(np.floor(y * height))
            x1 = min(width, max(x0 + 1, int(np.ceil((x + w) * width))))
            y1 = min(height, max(y0 + 1, int(np.ceil((y + h) * height))))
            x0, y0 = min(x0, x1 - 1), min(y0, y1 - 1)   # keep >= 1 pixel in frame
            m = np.zeros((height, width), dtype=bool)
            m[max(0, y0):y1, max(0, x0):x1] = True
        if not m.any():
            # Unreachable via the clamp above, but a seed is an OPTIMISATION
            # HINT, not a measurement: degrading to the whole image costs this
            # region its crop-init advantage, where raising costs every region
            # in the run. Loud, because a systematic hit would mean the geometry
            # is wrong rather than merely degenerate.
            logger.warning("empty region geometry (box=%s) — seeding the crop-init "
                           "LET from the whole image for this region", box)
            m = np.ones((height, width), dtype=bool)
        emb = masked_crop(vlm, image, m)
        out.append(emb.detach().float().reshape(-1))
    return torch.stack(out, dim=0)                # (R, D)


def _encode_mask_inversion(
    model: RegionModel, samples: list[EvalSample], geom: Sequence[list[tuple]],
    *, opts: MaskInversionOptions, device, kind: str = "mask_inversion",
    kb_options: "KeyBiasOptions | None" = None,
) -> tuple[dict[tuple[int, int], torch.Tensor], _Timing]:
    """Optimise one region embedding per region, for any rung of the ladder.

    ``kind`` selects the row: a member of
    :data:`~evaluation.dense.region_embedders.MASK_INVERSION_VARIANTS` (which
    picks the map normalisation and whether the LET is seeded from the masked
    crop) or ``key_bias_pool``, which optimises a per-key bias in the MAP
    attention instead of the query-side embedding and therefore needs
    ``kb_options`` and no LeGrad capture.

    Deliberately NOT under ``torch.no_grad`` (the whole method is a gradient
    optimisation) and NOT under autocast: the per-region objective is a 10-step
    optimisation whose Dice loss is sensitive to bf16 rounding, and the trunk
    forward — the expensive part — is already run once per image by
    ``engine.capture``.
    """
    from maskinversion.inversion import (
        KeyBiasConfig,
        MaskInversionConfig,
        run_key_bias_pooling,
        run_mask_inversion,
    )
    from maskinversion.legrad import build_legrad

    key_bias = kind == KEY_BIAS_READOUT
    denoised, cropinit = (False, False) if key_bias else MASK_INVERSION_VARIANTS[kind]
    engine = build_legrad(
        model.vlm, layer_index=int(opts.layer_index), image_size=int(opts.image_size),
    )
    mi_cfg = MaskInversionConfig(
        iterations=int(opts.iterations), lr=float(opts.lr), alpha=float(opts.alpha),
        # The ONLY difference between the plain and the denoised rows: which
        # quantile normalises the explainability map (None = official min-max).
        robust_norm_quantile=(opts.denoise_quantile if denoised
                              else opts.robust_norm_quantile),
        fast_decomposition=bool(opts.fast_decomposition),
    )
    kb_cfg = None if not key_bias else KeyBiasConfig(
        iterations=int(kb_options.iterations), lr=float(kb_options.lr),
        bias_l2=float(kb_options.bias_l2),
    )
    out: dict[tuple[int, int], torch.Tensor] = {}
    t = _Timing()
    for img_idx, s in enumerate(samples):
        rows = geom[img_idx]
        if not rows:
            continue
        image = s.load_image()
        masks = _mask_batch(rows, int(opts.mask_size))
        # Seeded from the masked crop for the crop-init rungs — one backbone
        # forward per region, so it is computed only for the rows that use it.
        seeds = _masked_crop_seeds(model.vlm, image, rows) if cropinit else None
        pixel_values = None if key_bias else engine.preprocess(image)
        for start in range(0, len(rows), int(opts.max_regions)):
            chunk = masks[start:start + int(opts.max_regions)].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if key_bias:
                # No capture: this method needs only the post-LN trunk tokens,
                # which it forwards itself — building a full LeGrad capture just
                # to hand it one tensor would cost more than it saves.
                capture = None
                res = run_key_bias_pooling(engine, image, chunk, kb_cfg)
            else:
                capture = engine.capture(pixel_values, num_masks=int(chunk.shape[0]))
                res = run_mask_inversion(
                    engine, image, chunk, mi_cfg, capture=capture,
                    init_embeddings=None if seeds is None
                    else seeds[start:start + int(opts.max_regions)],
                )
            emb = res.embeddings.detach().float().cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t.forward_s += time.perf_counter() - t0
            t.n_forward_items += int(chunk.shape[0])
            for j in range(int(chunk.shape[0])):
                out[(img_idx, start + j)] = emb[j]
            # The capture holds the image's trunk activations and the result its
            # explainability maps; drop both before the next chunk allocates.
            del capture, res, chunk
    return out, t


@torch.no_grad()
def _encode_text_bank(
    model: RegionModel, names: list[str], template: str, *, device, autocast_dtype,
) -> tuple[dict[str, torch.Tensor], float]:
    """Encode every distinct candidate name once, with ``model``'s text tower."""
    prompts = format_prompts(names, template)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                        enabled=autocast_dtype is not None):
        bank = model.encode_texts(prompts).float().cpu()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {n: bank[i] for i, n in enumerate(names)}, time.perf_counter() - t0


def _warmup(model: RegionModel, device, autocast_dtype, batch_size: int) -> None:
    """Throwaway forwards so kernel autotune stays out of the timings.

    Warms at the REAL batch size — cuDNN/cuBLAS retune per input shape, so a
    small warmup leaves the first timed row paying the autotune cost (measured:
    171 ms/item vs 29 ms/item for identical work).
    """
    size = model.image_size
    for n in {batch_size, 1}:
        pix = torch.zeros(n, 3, size, size, device=device)
        alpha = (
            torch.full((n, 1, size, size), ALPHA_FOREGROUND, device=device)
            if model.supports_alpha else None
        )
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=autocast_dtype,
                                             enabled=autocast_dtype is not None):
            model.encode_images(pix, alpha)
    if device.type == "cuda":
        torch.cuda.synchronize()


class _LazyRegionGeometry:
    """Per-image ``(box, mask, miss)`` rows, decoded ON ACCESS and NOT retained.

    ``geom[img_idx]`` builds one image's rows on demand; the decoded masks live
    only as long as the caller holds the returned list. The encode loops touch
    each image once per row (``rows = geom[img_idx]``, then reassign on the next
    image), so the resident mask cost is O(one image) instead of O(all images).

    WHY THIS EXISTS. The GT masks are already
    :class:`~datasets.instances.LazyMaskGTInstance`-backed precisely so a split's
    masks need not all be resident — but building ``geom`` as a fully-materialised
    ``list[list[tuple]]`` up front read every ``instance.mask`` and pinned the
    lot. SACo ``sa1b`` (~30k masks over high-res images) reached ~97 GB and the
    scheduler killed the 64 GB shard. Decoding per access restores the bound.

    COST: the rows are re-decoded once per method spec (7 rungs for the MI
    ladder). An RLE decode of one split is seconds against a multi-hour
    optimisation, so bounded memory is the right side of the trade.
    """

    def __init__(self, samples: list[EvalSample], region_opts) -> None:
        self._samples = samples
        self._region_opts = region_opts
        # Predicted-geometry localisation misses, cached per image so re-access
        # by later rows costs nothing and never double-counts (GT is always 0).
        self._miss_by_img: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, img_idx: int) -> list[tuple]:
        s = self._samples[img_idx]
        if self._region_opts is None:
            return [(i.box_xywh_norm, i.mask, False) for i in s.instances]
        from evaluation.dense.region_source import resolve_region
        rows = [resolve_region(s, ii, ins, self._region_opts)
                for ii, ins in enumerate(s.instances)]
        self._miss_by_img[img_idx] = sum(int(bool(miss)) for _, _, miss in rows)
        return rows

    @property
    def localization_misses(self) -> int:
        return sum(self._miss_by_img.values())


def _resolve_geometry(
    samples: list[EvalSample], region_opts,
) -> tuple[_LazyRegionGeometry, int, float]:
    """Per-instance ``(box, mask, miss)`` as a LAZY per-image view (bounded RAM).

    ``region_opts=None`` uses the GT geometry; otherwise
    :func:`~evaluation.dense.region_source.resolve_region` supplies it (e.g. a
    precomputed SAM3 text-prompted mask). Returns ``(geom, misses, resolve_s)``;
    ``geom`` decodes each image's masks on access and drops them after (see
    :class:`_LazyRegionGeometry`) — the old eager list held a whole split's masks
    at once and got the SACo ``sa1b`` shard killed at 64 GB.
    """
    geom = _LazyRegionGeometry(samples, region_opts)
    if region_opts is None:
        return geom, 0, 0.0
    # Predicted geometry: count localisation misses in ONE bounded-memory pass so
    # the startup log and provenance are unchanged. Each image's row is decoded,
    # its misses summed and cached, then discarded (the masks never accumulate);
    # the cache makes the encode loop's re-access of these counts free.
    t0 = time.perf_counter()
    for i in range(len(geom)):
        geom[i]
    return geom, geom.localization_misses, time.perf_counter() - t0


def _macro_metrics(per_class: dict[str, list[int]]) -> dict[str, float]:
    """Mean of per-class accuracies (MACRO), alongside the meter's micro top-1.

    Alpha-CLIP's own ImageNet-S protocol (``eval/imagenet_s_zs_test``) averages
    per-class accuracy rather than per-region, and the two differ whenever class
    frequencies are uneven — so report both instead of silently picking one.
    """
    if not per_class:
        return {}
    n = len(per_class)
    return {
        "region_top1_macro": sum(c1 / tot for c1, _, tot in per_class.values()) / n,
        "region_top5_macro": sum(c5 / tot for _, c5, tot in per_class.values()) / n,
        "n_classes_seen": n,
    }


#: Candidates kept per region in the record dump — enough for top-1/5/10.
RECORD_TOPK = 10


def _score_and_meter(
    kind: str, samples: list[EvalSample], vocab: list[str],
    embs: dict[tuple[int, int], torch.Tensor], text_bank: dict[str, torch.Tensor],
    *, row_name: str | None = None, emit=None,
) -> tuple[RegionRecognitionMeter, dict[str, list[int]]]:
    meter = RegionRecognitionMeter()
    per_class: dict[str, list[int]] = {}  # gt label -> [top1_correct, top5_correct, total]
    for img_idx, s in enumerate(samples):
        cand = s.candidate_labels(vocab)
        cidx = {c: i for i, c in enumerate(cand)}
        txt = torch.stack([text_bank[c] for c in cand])  # (C, D)
        meter.note_candidates(len(cand))
        if kind == "full_image":
            base = embs[(img_idx, -1)]
            region_embs = base.unsqueeze(0).repeat(len(s.instances), 1)
        else:
            region_embs = torch.stack([embs[(img_idx, r)] for r in range(len(s.instances))])
        # Raw cosine (NOT calibrated): sigmoid(logit_scale*cos) saturates to ~1
        # for every candidate and destroys the argmax. Ranking is scale-invariant.
        logits, _ = contrastive_scores(region_embs, txt, logit_scale=None, logit_bias=None)
        for r, ins in enumerate(s.instances):
            excl = ins.masked_candidate_cols(cidx)
            if excl:
                logits[r, excl] = float("-inf")
        gt_idx = [
            [cidx[l] for l in (ins.label, *ins.extra_labels) if l in cidx]
            for ins in s.instances
        ]
        neg_cols = [cidx[nl] for nl in s.negative_labels if nl in cidx]
        meter.update(logits, gt_idx, neg_cols=neg_cols, localized=None)
        # Per-class tallies for the macro metric (see _macro_metrics), and the
        # per-region record dump that makes every metric recomputable off-GPU.
        k = min(RECORD_TOPK, logits.shape[1])
        top = logits.topk(k, dim=-1)
        topk, topv = top.indices, top.values
        for r, ins in enumerate(s.instances):
            gt = set(gt_idx[r])
            if not gt:
                continue
            e = per_class.setdefault(ins.label, [0, 0, 0])
            e[0] += int(int(topk[r, 0]) in gt)
            e[1] += int(any(int(c) in gt for c in topk[r][:5]))
            e[2] += 1
            if emit is not None:
                # The repo's per-image prediction store (evaluation/predictions.py),
                # one record per REGION (id = "<uid>#r<idx>"). `candidates` carries
                # the per-image vocab (VG/SACo differ per image) and `target` is the
                # admissible column set, so every metric here is recomputable
                # off-GPU from the store alone.
                emit(topk_record(
                    f"{s.uid}#r{r}", logits[r], sorted(gt),
                    topk=RECORD_TOPK, candidates=cand,
                    extra={"row": row_name, "label": ins.label},
                ))
    return meter, per_class


def run_alphaclip_region(
    models: dict[str, RegionModel],
    samples: list[EvalSample],
    vocab: list[str],
    *,
    method_specs: list[MethodSpec],
    prompt_template: str,
    batch_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    region_opts=None,
    collect_records: bool = True,
    mi_options: MaskInversionOptions | None = None,
    kb_options: KeyBiasOptions | None = None,
) -> tuple[dict[str, MethodResult], dict]:
    """Evaluate region recognition; one :class:`MethodResult` per method spec.

    Returns ``(results, info)`` where ``info`` carries the shared region-geometry
    provenance (localization misses, resolve time).
    """
    unknown = [m.kind for m in method_specs if m.kind not in KINDS]
    if unknown:
        raise ValueError(f"unknown kind(s) {unknown}; known: {list(KINDS)}")
    missing = sorted({m.model for m in method_specs} - set(models))
    if missing:
        raise ValueError(f"method specs reference unloaded model(s) {missing}.")
    mi_kinds = sorted({m.kind for m in method_specs} & _MI_KINDS)
    if mi_kinds and mi_options is None:
        # key_bias_pool lands here too: it reads the engine + geometry half of
        # the block, so the ladder's rungs see the same pixels and masks.
        raise ValueError(
            f"row kind(s) {mi_kinds} need mi_options (iterations/lr/...); refusing "
            "to invent hyperparameters for a method whose numbers get published."
        )
    if any(MASK_INVERSION_VARIANTS.get(k, (False, False))[0] for k in mi_kinds) \
            and mi_options.denoise_quantile is None:
        raise ValueError(
            "a '*_denoised' / '*_adapted' row is configured but "
            "mask_inversion.denoise_quantile is null — that variant IS the "
            "quantile clip (0.99 in the measured setting); a null would "
            "silently make it a duplicate of plain 'mask_inversion'."
        )
    if KEY_BIAS_READOUT in mi_kinds and kb_options is None:
        raise ValueError(
            f"a {KEY_BIAS_READOUT!r} row needs kb_options (iterations/lr/bias_l2); "
            "refusing to invent hyperparameters for a published method."
        )

    geom, misses, resolve_s = _resolve_geometry(samples, region_opts)
    n_regions_total = sum(len(s.instances) for s in samples)
    distinct: list[str] = sorted({c for s in samples for c in s.candidate_labels(vocab)})
    logger.info(
        "region eval: %d images, %d regions, %d distinct candidates (%d localization misses)",
        len(samples), n_regions_total, len(distinct), misses,
    )

    text_banks: dict[str, tuple[dict, float]] = {}
    for key, model in models.items():
        _warmup(model, device, autocast_dtype, batch_size)
        text_banks[key] = _encode_text_bank(
            model, distinct, prompt_template, device=device, autocast_dtype=autocast_dtype
        )

    results: dict[str, MethodResult] = {}
    for spec in method_specs:
        model = models[spec.model]
        bank, text_s = text_banks[spec.model]
        wall0 = time.perf_counter()
        whole_alpha = torch.full((1, model.image_size, model.image_size), ALPHA_FOREGROUND)
        if spec.kind in _MI_KINDS:
            embs, timing = _encode_mask_inversion(
                model, samples, geom, opts=mi_options, device=device,
                kind=spec.kind, kb_options=kb_options,
            )
        else:
            embs, timing = _encode_jobs(
                model, _iter_jobs(spec.kind, samples, geom, model, whole_alpha),
                batch_size=batch_size, device=device, autocast_dtype=autocast_dtype,
            )
        records: list = []
        meter, per_class = _score_and_meter(
            spec.kind, samples, vocab, embs, bank,
            row_name=spec.name, emit=(records.append if collect_records else None),
        )
        timing.wall_s = time.perf_counter() - wall0
        timing.text_s = text_s
        timing.n_regions = n_regions_total
        timing.n_images = len(samples)
        metrics = {**meter.compute(), **_macro_metrics(per_class)}
        results[spec.name] = MethodResult(metrics=metrics, timing=timing.as_dict(), records=records)
        logger.info(
            "  [%s] kind=%s model=%s region_top1=%.4f (%.1f regions/s, %.2f ms/fwd)",
            spec.name, spec.kind, spec.model, metrics.get("region_top1", float("nan")),
            results[spec.name].timing["regions_per_s"],
            results[spec.name].timing["ms_per_forward_item"],
        )
    info = {
        "localization_misses": misses,
        "region_resolve_s": round(resolve_s, 3),
        "n_regions": n_regions_total,
        "n_distinct_candidates": len(distinct),
    }
    return results, info
