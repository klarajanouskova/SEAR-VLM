"""Region readouts shared by the two refexp task runners.

Given one image's candidate regions, produce one embedding per candidate under
a named *readout* — the internal baseline rows:

- ``region_pool`` — the MAP/attention-pool head over the region's patch bag
  (``Encoder.region_pool``). For finetuned dual-head models this is the trained
  region head; for base SigLIP2 it is exactly the "unconditioned MAP head over
  box-restricted tokens" baseline (the head sees only the bag's keys).
- ``gap`` — mean of the *text-comparable* per-patch features over the bag
  (``Encoder.dense_patch_features``; trained per-token head when the model has
  one, else the pool-head projection).
- ``value_pool`` — MaskCLIP-zhou / CLIPSelf ``forward_without_attn``: the last
  block's attention MIXING is discarded so each token passes the value+output
  projections alone, L2-normalised per token, then plain-meaned over the bag
  (``Encoder.value_region_pool``). Same bag as ``region_pool``, so the pair is a
  clean head-vs-value-pathway comparison on identical geometry.
- ``crop`` — crop+resize the region from the original image and run the
  encoder's global path (``Encoder.global_image_features``) — the vanilla
  "crop through the backbone" baseline. One extra backbone forward per
  candidate (the other two readouts reuse the single cached image forward).

and the two *model-native* readouts served by
:mod:`evaluation.dense.region_embedders` — these bypass the patch bag entirely
(they consume the raw image + the region geometry) and so are the head-to-head
rows against published region-conditioning methods:

- ``alpha`` — Alpha-CLIP's alpha channel (needs an Alpha-CLIP column).
- ``mask_inversion`` — MaskInversion's test-time optimised embedding.

Box→patch rule (documented once, reused everywhere — "region-to-
conditioning conversion"): the normalised box is scaled to the model's square
input frame (images are warp-resized, no letterbox), coordinates clamped to
``[0, image_size]``, and every patch whose fractional area inside the box is
``>= min_overlap`` joins the bag (``min_overlap=0.0`` keeps any patch with
positive overlap; patches merely touching the border at zero area do not
count). A box too small to clear the threshold falls back to the single patch
under the box centre — no candidate ever has an empty bag (small testB objects
exercise this). Masks use patch *coverage* ``> mask_threshold`` after
nearest-neighbour resize to the input frame, with the box rule (then the
centre patch) as fallback for thin masks.
"""

from __future__ import annotations

import logging

import torch

from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    mask_to_patch_indices_safe,
    xywh_norm_to_cxcywh,
)
from evaluation.dense.refexp.samples_refexp import CandidateRegion, RefExpSample
from evaluation.dense.region_embedders import (
    REGION_EMBEDDERS,
    RegionEmbedOptions,
    build_region_embedder,
)
from evaluation.dense.region_embedders import supports as readout_supported

logger = logging.getLogger(__name__)

READOUTS = ("region_pool", "gap", "crop", "value_pool", *REGION_EMBEDDERS)

_CROP_BATCH = 16  # crop-forward micro-batch (bounds activation memory)


def validate_readouts(readouts) -> list[str]:
    """Fail fast on an unknown readout name (config is explicit, no defaults)."""
    names = [str(r) for r in readouts]
    unknown = [r for r in names if r not in READOUTS]
    if not names or unknown:
        raise ValueError(
            f"refexp readouts {names!r}: unknown {unknown!r}; allowed: {list(READOUTS)}."
        )
    return names


def resolve_columns(encoders, readouts) -> list[tuple]:
    """The ``(encoder, readout)`` pairs that will actually be scored.

    A column that cannot serve a readout is dropped from THAT readout with a log
    line — the same capability idiom :func:`evaluation.dense.runner.run_benchmarks`
    applies per task, and what lets an Alpha-CLIP column (alpha channel only) sit
    in the same table as a SigLIP2 one (patch-bag readouts) without either
    crashing on the other's. A readout NO column can serve raises: a requested
    readout is a promise of a result column.

    Encoder-outer, readout-inner — the order the runners' ``metrics`` dict is
    built in, so existing tables keep their exact column order.
    """
    for readout in readouts:
        capable = [e for e in encoders if readout_supported(e, readout)]
        if not capable:
            raise ValueError(
                f"refexp readout {readout!r} was requested but none of the loaded "
                f"encoders can serve it ({[e.name for e in encoders]})."
            )
        if len(capable) < len(encoders):
            logger.info("readout %s: %d/%d capable encoder(s) (%s)", readout,
                        len(capable), len(encoders), ", ".join(e.name for e in capable))
    return [(e, r) for e in encoders for r in readouts if readout_supported(e, r)]


def readout_embedders(columns, readout_options, cache) -> dict:
    """``{(encoder.name, readout): embedder}`` for the model-native readouts.

    Built ONCE per task run, before the sample loop: MaskInversion's LeGrad
    engine costs a text-tower forward to construct, so building it per image
    would dominate. Empty (and free) when no such readout was requested, i.e. for
    every pre-existing config.

    ``columns`` are :func:`resolve_columns`' capable pairs; ``readout_options`` is
    the task's optional ``readout_options`` block (the MaskInversion
    hyperparameters), ``None`` when the config declared none.
    """
    wanted = [(e, r) for e, r in columns if r in REGION_EMBEDDERS]
    if not wanted:
        return {}
    options = RegionEmbedOptions.from_config(
        readout_options, [r for _e, r in wanted],
    )
    return {
        (enc.name, readout): build_region_embedder(
            enc, readout, options=options, transform=cache.transform(enc),
        )
        for enc, readout in wanted
    }


def region_bag_indices(
    encoder,
    candidates: list[CandidateRegion],
    *,
    min_overlap: float,
    mask_threshold: float,
    use_masks: bool,
) -> list[list[int]]:
    """Patch bag per candidate (mask-derived when available and requested)."""
    bags: list[list[int]] = []
    for cand in candidates:
        cxcywh = xywh_norm_to_cxcywh(cand.box_xywh_norm)
        if use_masks and cand.mask is not None:
            bags.append(
                mask_to_patch_indices_safe(
                    cand.mask,
                    image_size=encoder.image_size,
                    patch_size=encoder.patch_size,
                    grid_size=encoder.grid_size,
                    threshold=mask_threshold,
                    fallback_box_cxcywh=cxcywh,
                )
            )
        else:
            bags.append(
                box_cxcywh_to_patch_indices(
                    cxcywh,
                    image_size=encoder.image_size,
                    patch_size=encoder.patch_size,
                    grid_size=encoder.grid_size,
                    min_overlap=min_overlap,
                )
            )
    return bags


@torch.no_grad()
def candidate_embeddings(
    encoder,
    cache,
    sample: RefExpSample,
    candidates: list[CandidateRegion],
    readout: str,
    *,
    min_overlap: float,
    mask_threshold: float,
    use_masks: bool,
    embedder=None,
) -> torch.Tensor:
    """Embed every candidate region of one image under ``readout`` → ``(R, D)``.

    ``embedder`` is the prebuilt :mod:`evaluation.dense.region_embedders` handle
    for the model-native readouts (see :func:`readout_embedders`); the patch-bag
    readouts ignore it. MaskInversion re-enables gradients inside its own
    embedder and detaches at the boundary, so this stays a no-grad function.
    """
    if readout in REGION_EMBEDDERS:
        if embedder is None:
            raise ValueError(
                f"readout {readout!r} needs a prebuilt region embedder; call "
                "readout_embedders(...) once per task run and pass the handle."
            )
        # From the raw image + geometry: neither method can work from a patch bag
        # (Alpha-CLIP's mask enters the patch embedding, MaskInversion optimises
        # against the mask itself), so the cached tokens are never touched.
        return embedder(cache.image(sample), candidates, use_masks=use_masks)
    if readout == "crop":
        return _crop_embeddings(encoder, cache, sample, candidates)

    tokens = cache.tokens(encoder, sample)  # (1, P, D_hidden)
    bags = region_bag_indices(
        encoder, candidates,
        min_overlap=min_overlap, mask_threshold=mask_threshold, use_masks=use_masks,
    )
    if readout in ("region_pool", "value_pool"):
        pad, mask, img_idx = indices_to_bags(bags, [0] * len(bags), encoder.device)
        # Same bag contract, different pooling: `region_pool` runs the MAP /
        # attention head over the bag, `value_pool` discards the last block's
        # attention mixing and plain-means the unit-normalised value-pathway
        # tokens (MaskCLIP-zhou / CLIPSelf `forward_without_attn`).
        pool = encoder.value_region_pool if readout == "value_pool" else encoder.region_pool
        return pool(tokens, pad, mask, img_idx)  # (R, D)
    if readout == "gap":
        dense = encoder.dense_patch_features(tokens)  # (P, D) text-comparable
        return torch.stack([dense[idx].mean(dim=0) for idx in bags])  # (R, D)
    raise ValueError(f"unknown readout {readout!r}; allowed: {list(READOUTS)}")


@torch.no_grad()
def _crop_embeddings(encoder, cache, sample: RefExpSample, candidates) -> torch.Tensor:
    """Crop+resize each candidate box through the encoder's global path."""
    image = cache.image(sample)
    w, h = image.size
    tf = cache.transform(encoder)
    pixel_batches: list[torch.Tensor] = []
    crops: list[torch.Tensor] = []
    for cand in candidates:
        x, y, bw, bh = cand.box_xywh_norm
        # Pixel box, clamped; degenerate boxes expanded to >= 1 px so PIL crops
        # never come back empty (tiny testB objects).
        x0 = min(max(x * w, 0.0), w - 1.0)
        y0 = min(max(y * h, 0.0), h - 1.0)
        x1 = min(max((x + bw) * w, x0 + 1.0), float(w))
        y1 = min(max((y + bh) * h, y0 + 1.0), float(h))
        crops.append(tf(image.crop((x0, y0, x1, y1))))
        if len(crops) == _CROP_BATCH:
            pixel_batches.append(torch.stack(crops))
            crops = []
    if crops:
        pixel_batches.append(torch.stack(crops))
    feats = [
        encoder.global_image_features(batch.to(encoder.device)) for batch in pixel_batches
    ]
    return torch.cat(feats, dim=0)  # (R, D)
