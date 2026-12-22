"""Model-native region readouts: Alpha-CLIP's alpha channel and MaskInversion.

The dense-benchmark region tasks read a region out of ONE cached image forward:
a box/mask becomes a bag of patch indices, and the bag is pooled
(``region_pool`` / ``gap`` / ``value_pool``) or the box is cut out and re-encoded
(``crop``). Two published region-conditioning methods do not fit that shape at
all, and this module is where they join the readout axis:

- ``alpha`` — Alpha-CLIP (Sun et al., CVPR 2024) delivers the region through an
  **alpha channel that enters the patch embedding**, so it must be applied
  BEFORE the ViT runs and cannot consume cached patch tokens. One ViT forward
  per (image, region), batched per image here.
- ``mask_inversion`` — MaskInversion (Bousselham et al., arXiv:2407.20034)
  optimises a localized embedding per region at test time against the region
  mask, on a frozen backbone. It needs **gradients**, which the task-facing
  ``DenseEncoder`` surface deliberately does not have, and it runs per IMAGE:
  one trunk capture is shared by that image's regions and the AdamW optimises
  one ``(R, D)`` matrix jointly (see :func:`maskinversion.inversion.run_mask_inversion`).
- ``mask_inversion_cropinit`` / ``_denoised`` / ``_adapted`` — this repo's
  SigLIP2 adaptations of MaskInversion, composed from the SAME optimisation: ``_cropinit`` seeds the
  LET from the masked-crop embedding instead of the global one (and re-anchors
  the ``alpha`` regulariser to that seed), ``_denoised`` replaces the official
  min-max map normalisation with a quantile clip so residual background-sink
  mass cannot pin it, ``_adapted`` is both. See :data:`MASK_INVERSION_VARIANTS`.
- ``key_bias_pool`` — the key-side rung of the same ladder
  (:func:`maskinversion.inversion.run_key_bias_pooling`): optimise a per-key
  logit bias inside the MAP attention and read out the MAP pool under the biased
  attention. SigLIP/SigLIP2 ONLY — CLIP has no pooling attention to bias, which
  is why it gets its own capability probe rather than MaskInversion's.
- ``textregion`` / ``textregion_plain`` — TextRegion (Xiao et al., TMLR 2025,
  arXiv:2505.23769): the backbone's own pooling machinery re-run with the
  region mask in place of the pooling attention (:mod:`textregion.engine`).
  ``textregion`` is the faithful recipe WITH the paper's two tricks
  (multi-resolution tiling + global-patch filter — hyperparameters required,
  see :class:`TextRegionOptions`); ``textregion_plain`` strips both and runs
  ONE forward at the backbone's native input resolution, so it is
  protocol-matched to the learnt readout columns. The multi-resolution trick
  re-encodes image TILES, so neither variant can consume cached patch tokens.

All of these are therefore driven from the raw PIL image plus the region
GEOMETRY (box AND mask), never from a patch-index bag.

**Reference semantics.** The alpha map and the MaskInversion target masks are
built by the *same* functions the standalone driver
(:mod:`evaluation.dense.alphaclip_region.runner`) uses — imported, not copied —
so a region embedded here is bit-identical to one embedded there. That driver is
the published reference for both methods; forking its geometry would silently
create a second protocol with the same name.

**Capability.** This module also owns the ONE answer to "can encoder E serve
readout R" for the whole readout axis — the model-native pair above *and* the
patch-bag/global readouts served by the ordinary dense surface (see
:data:`REGION_READOUTS` and :func:`supports`). It lives here because the axis
does: a table row is a promise that some column can produce that embedding, and
one predicate has to decide it for every row. :func:`require_support` turns a
"no" into a message naming the encoder, the readout and the missing surface;
:func:`evaluation.dense.config.check_encoder_readout_support` applies it to a
whole config the moment the encoders exist, so an unservable combination costs
seconds instead of a GPU allocation.

**Cost.** Building an embedder is the expensive part for MaskInversion (the
LeGrad engine runs a text-tower forward for the background-sink correction), so
callers build ONE per (encoder, readout) with :func:`build_region_embedder` and
call it per image. :func:`embed_regions` is the one-shot convenience form and
rebuilds the engine every call — fine for a test, wrong for a loop. The whole
MaskInversion FAMILY of one column shares a :class:`_MiSession`
(:func:`build_region_embedders` makes one per encoder): the engine is built once
for all five readouts, and a masked-crop seed is computed once per image and
reused by ``_cropinit`` and ``_adapted`` instead of re-encoding the same crops.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import ClassVar

import torch

from datasets.transforms import build_region_transform_for_vlm

logger = logging.getLogger(__name__)

#: The MaskInversion ladder: readout name -> ``(denoised, cropinit)``, the two
#: SigLIP2 adaptations of MaskInversion it composes. One table, because
#: BOTH paper_eval surfaces read it — this module for the refexp / LVIS / FG-OVD
#: readout axis and :mod:`evaluation.dense.alphaclip_region.runner` for the core
#: region + SACo benchmarks — so the two drivers cannot disagree about what
#: ``mask_inversion_adapted`` means. ``mask_inversion`` first: it is the official
#: recipe and the row the others are read against.
MASK_INVERSION_VARIANTS: dict[str, tuple[bool, bool]] = {
    "mask_inversion": (False, False),
    "mask_inversion_cropinit": (False, True),
    "mask_inversion_denoised": (True, False),
    "mask_inversion_adapted": (True, True),
}

#: The key-side rung of the ladder (:func:`maskinversion.inversion.run_key_bias_pooling`).
#: Not a MaskInversion variant: it optimises a different parameter (a per-key
#: logit bias in the MAP attention, not the query-side LET), needs no backbone
#: graph, and requires a MAP head — hence its own name, options block and
#: capability probe.
KEY_BIAS_READOUT: str = "key_bias_pool"

# TextRegion with and without its multi-resolution and global-patch-filter options.
TEXTREGION_VARIANTS: dict[str, tuple[bool, bool]] = {
    "textregion": (True, True),
    "textregion_plain": (False, False),
}

#: The region readout Alpha-CLIP actually PUBLISHES its region
#: recognition with: a square 1.5x box crop whose alpha channel carries the mask
#: restricted to that crop (Alpha-CLIP's ``mask_image_test.py``). It is neither of
#: this repo's two existing rungs — ``alpha`` puts the region in a FULL frame
#: (under one patch for a small LVIS object at 224px/patch-16) and ``crop`` cuts
#: a tight box with NO mask channel — so without it an alpha-backbone column
#: cannot be read against that paper's table. Geometry lives with the other
#: reference builders in :mod:`evaluation.dense.alphaclip_region.runner`.
MASKED_CROP_ALPHA: str = "masked_crop_alpha"

#: The readouts this module *embeds*. Every OTHER readout name in the region
#: tasks (``region_pool`` / ``gap`` / ``crop`` / ``map_global`` / ``value_pool``)
#: is served by the encoder's ordinary dense surface and never reaches the
#: embedders below — but its CAPABILITY question is still answered here, by
#: :func:`supports` (see :data:`REGION_READOUTS`).
REGION_EMBEDDERS: tuple[str, ...] = (
    "alpha", MASKED_CROP_ALPHA, *MASK_INVERSION_VARIANTS, KEY_BIAS_READOUT, *TEXTREGION_VARIANTS,
)

#: The two rungs served by a plain alpha-channel forward — no LeGrad engine, no
#: MaskInversion options, no per-column session. Kept as a set so the "does this
#: readout need a _MiSession?" test cannot drift from the dispatch below.
_ALPHA_READOUTS: frozenset[str] = frozenset({"alpha", MASKED_CROP_ALPHA})

#: Every readout name the four readout-axis tasks (refexp_rec / refexp_mask_cls /
#: lvis_region_recognition / fg_ovd_ranking) can put in a table. Each task takes a
#: SUBSET (a refexp table has no ``map_global`` row; an FG-OVD one has only
#: ``region_pool`` plus the model-native pair) — that per-task subset lives with
#: the task in :data:`evaluation.dense.config.READOUT_AXIS`; what lives here is
#: the union, and the per-readout capability probe for each of them.
#: ``region_pool`` first so :func:`serves_any_region_readout` short-circuits on
#: the common column without importing the heavier probes.
REGION_READOUTS: tuple[str, ...] = (
    "region_pool", "gap", "crop", "map_global", "value_pool", *REGION_EMBEDDERS,
)


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MaskInversionOptions:
    """MaskInversion hyperparameters (see :mod:`maskinversion.inversion`).

    No defaults for the knobs that move the numbers: these end up in published
    tables, and inventing an ``iterations`` or an ``lr`` behind the config's back
    is exactly the silent default the repo forbids. ``fast_decomposition`` is the
    one exception — the paper's §3.3 gradient decomposition is mathematically
    exact (verified to 1.3e-15 relative in float64 by the standalone driver), so
    it is a pure cost knob and defaults off.

    ``mask_size`` resizes every region mask to a fixed square before the
    optimisation: MaskInversion resizes its explainability map to the MASK
    resolution, so native per-image resolutions would make cost scale with image
    area, and a batch of regions has to share one ``(H, W)`` anyway.
    ``max_regions`` caps how many regions are optimised in one call — the method
    holds per-region activations (19.1 GB peak at R=30 in the authors' own
    measurements), so crowded images are chunked rather than trusted to fit.

    ``denoise_quantile`` is the map-normalisation quantile of the ``_denoised`` /
    ``_adapted`` variants (see :data:`MASK_INVERSION_VARIANTS`), kept SEPARATE
    from ``robust_norm_quantile`` on purpose: the two are different rows of the
    same table, so one config has to be able to say "vanilla uses the official
    min-max AND the denoised variant clips at 0.99". It is required only when a
    denoised variant is actually requested.
    """

    iterations: int
    lr: float
    alpha: float
    layer_index: int
    image_size: int
    mask_size: int
    max_regions: int
    robust_norm_quantile: float | None
    denoise_quantile: float | None = None
    fast_decomposition: bool = False

    #: Keys every ``mask_inversion*`` row needs (``key_bias_pool`` reads the
    #: engine/geometry half of them — see :class:`KeyBiasOptions`).
    REQUIRED: ClassVar[tuple[str, ...]] = (
        "iterations", "lr", "alpha", "layer_index", "image_size",
        "mask_size", "max_regions", "robust_norm_quantile",
    )

    @classmethod
    def from_config(cls, opts, *, need_denoise: bool = False) -> "MaskInversionOptions":
        """Parse the ``readout_options.mask_inversion`` block (fail-fast).

        ``need_denoise`` additionally requires ``denoise_quantile`` — set by
        :meth:`RegionEmbedOptions.from_config` when a ``_denoised``/``_adapted``
        row is in the readout list, so a config that never asks for one is not
        forced to invent a number it will not use.
        """
        required = list(cls.REQUIRED) + (["denoise_quantile"] if need_denoise else [])
        missing = [k for k in required if k not in opts]
        if missing:
            raise ValueError(
                f"readout_options.mask_inversion is missing {sorted(missing)} — "
                "MaskInversion hyperparameters are explicit (they change the "
                "published numbers; `robust_norm_quantile: null` selects the "
                "official min-max normalisation, and `denoise_quantile` is the "
                "clip the *_denoised / *_adapted variants normalise by)."
            )
        q = opts["robust_norm_quantile"]
        dq = opts["denoise_quantile"] if need_denoise else opts.get("denoise_quantile")
        if need_denoise and dq is None:
            raise ValueError(
                "readout_options.mask_inversion.denoise_quantile is null but a "
                "'*_denoised' / '*_adapted' readout was requested — that variant "
                "IS the quantile clip (0.99 in the measured setting); a null "
                "would silently make it a duplicate of plain 'mask_inversion'."
            )
        return cls(
            iterations=int(opts["iterations"]), lr=float(opts["lr"]),
            alpha=float(opts["alpha"]), layer_index=int(opts["layer_index"]),
            image_size=int(opts["image_size"]), mask_size=int(opts["mask_size"]),
            max_regions=int(opts["max_regions"]),
            robust_norm_quantile=None if q is None else float(q),
            denoise_quantile=None if dq is None else float(dq),
            fast_decomposition=bool(opts.get("fast_decomposition", False)),
        )


@dataclass(frozen=True)
class KeyBiasOptions:
    """``key_bias_pool`` hyperparameters (see :func:`maskinversion.inversion.run_key_bias_pooling`).

    ONLY the optimisation knobs live here. The engine (``layer_index`` /
    ``image_size``) and the target geometry (``mask_size`` / ``max_regions``) are
    read from the ``mask_inversion`` block instead, deliberately: ``key_bias_pool``
    is the ablation rung directly BELOW MaskInversion, so it has to see the same
    pixels and match the same target masks or the two rows stop being comparable.
    Same split as the standalone driver (``bench.mask_inversion`` supplies the
    resolution, ``bench.key_bias`` the three knobs below).
    """

    iterations: int
    lr: float
    bias_l2: float

    REQUIRED: ClassVar[tuple[str, ...]] = ("iterations", "lr", "bias_l2")

    @classmethod
    def from_config(cls, opts) -> "KeyBiasOptions":
        """Parse the ``readout_options.key_bias_pool`` block (fail-fast)."""
        missing = [k for k in cls.REQUIRED if k not in opts]
        if missing:
            raise ValueError(
                f"readout_options.key_bias_pool is missing {sorted(missing)} — "
                "key-bias hyperparameters are explicit (they change the published "
                "numbers; `bias_l2: 0.0` selects pure mask matching)."
            )
        return cls(iterations=int(opts["iterations"]), lr=float(opts["lr"]),
                   bias_l2=float(opts["bias_l2"]))


@dataclass(frozen=True)
class TextRegionOptions:
    """TextRegion hyperparameters (see :mod:`textregion.engine`).

    Required only when the FAITHFUL row (``textregion``) is requested: its two
    tricks are the knobs that move the published numbers (``scale`` sets the
    multi-resolution working resolution, ``global_patch_threshold`` the filter
    cut), and the parser refuses to invent them. ``textregion_plain`` has no
    knobs at all — no tricks, one native-resolution forward — so a config that
    only asks for that row needs no options block. ``tile_batch_size`` is a
    pure memory knob (it chunks the tile forwards) and defaults accordingly.
    """

    scale: tuple[int, int] | None
    global_patch_threshold: float | None
    tile_batch_size: int = 32

    REQUIRED: ClassVar[tuple[str, ...]] = ("scale", "global_patch_threshold")

    @classmethod
    def from_config(cls, opts) -> "TextRegionOptions":
        """Parse the ``readout_options.textregion`` block (fail-fast)."""
        block = dict(opts)
        unknown = set(block) - set(cls.REQUIRED) - {"tile_batch_size"}
        if unknown:
            raise ValueError(
                f"readout_options.textregion: unknown key(s) {sorted(unknown)}; "
                "expected ['scale', 'global_patch_threshold', 'tile_batch_size']."
            )
        missing = [k for k in cls.REQUIRED if k not in block]
        if missing:
            raise ValueError(
                f"readout_options.textregion is missing {sorted(missing)} — "
                "TextRegion's trick hyperparameters are explicit (they change "
                "the published numbers; the official defaults are scale: "
                "[2016, 672] and global_patch_threshold: 0.07)."
            )
        scale = block["scale"]
        if scale is None or len(scale) != 2:
            raise ValueError(
                f"readout_options.textregion.scale must be [max_long, max_short]; "
                f"got {scale!r}."
            )
        return cls(
            scale=(int(scale[0]), int(scale[1])),
            global_patch_threshold=float(block["global_patch_threshold"]),
            tile_batch_size=int(block.get("tile_batch_size", 32)),
        )


#: Regions per Alpha-CLIP forward. Pure memory/throughput knob — the alpha path
#: is one independent ViT forward per region, so the batch size cannot move a
#: number. Matches the refexp crop baseline's ``_CROP_BATCH``.
_ALPHA_BATCH = 16


@dataclass(frozen=True)
class RegionEmbedOptions:
    """Knobs for the readouts of this module, as parsed from a task's config."""

    mask_inversion: MaskInversionOptions | None = None
    key_bias_pool: KeyBiasOptions | None = None
    textregion: TextRegionOptions | None = None
    alpha_batch_size: int = _ALPHA_BATCH

    @classmethod
    def from_config(cls, opts, readouts) -> "RegionEmbedOptions":
        """Parse a task's optional ``readout_options`` block against ``readouts``.

        ``opts`` may be ``None`` (no block declared), which is only valid when no
        readout of this module was requested — a ``mask_inversion*`` /
        ``key_bias_pool`` row without its hyperparameters raises rather than
        running on invented ones. Which keys are REQUIRED depends on which rows
        the config asked for: ``denoise_quantile`` only for a ``_denoised`` /
        ``_adapted`` row, the ``key_bias_pool`` block only for that row, the
        ``textregion`` block only for the faithful ``textregion`` row
        (``textregion_plain`` has no knobs — see :class:`TextRegionOptions`).
        """
        block = dict(opts) if opts is not None else {}
        unknown = set(block) - {
            "mask_inversion", "key_bias_pool", "textregion", "alpha_batch_size",
        }
        if unknown:
            raise ValueError(
                f"readout_options: unknown key(s) {sorted(unknown)}; expected "
                "['alpha_batch_size', 'key_bias_pool', 'mask_inversion', "
                "'textregion']."
            )
        names = [str(r) for r in readouts]
        mi_names = [r for r in names if r in MASK_INVERSION_VARIANTS]
        wants_key_bias = KEY_BIAS_READOUT in names
        mi = None
        if mi_names or wants_key_bias:
            if block.get("mask_inversion") is None:
                # key_bias_pool lands here too: it reads the engine + geometry
                # half of the block (see KeyBiasOptions), so the ladder's rungs
                # are guaranteed to see the same pixels and the same masks.
                asked = mi_names + ([KEY_BIAS_READOUT] if wants_key_bias else [])
                raise ValueError(
                    f"readout(s) {asked} were requested but "
                    "`readout_options.mask_inversion` is missing — refusing to "
                    "invent hyperparameters for a method whose numbers get "
                    "published (see conf/eval/maskinversion_region.yaml)."
                )
            mi = MaskInversionOptions.from_config(
                block["mask_inversion"],
                need_denoise=any(MASK_INVERSION_VARIANTS[r][0] for r in mi_names),
            )
        kb = None
        if wants_key_bias:
            if block.get("key_bias_pool") is None:
                raise ValueError(
                    f"readout {KEY_BIAS_READOUT!r} was requested but "
                    "`readout_options.key_bias_pool` is missing — refusing to "
                    "invent iterations/lr/bias_l2 for a method whose numbers get "
                    "published (see conf/eval/maskinversion_region.yaml)."
                )
            kb = KeyBiasOptions.from_config(block["key_bias_pool"])
        tr = None
        wants_faithful_textregion = any(
            TEXTREGION_VARIANTS.get(r, (False, False))[0] for r in names
        )
        if wants_faithful_textregion:
            if block.get("textregion") is None:
                raise ValueError(
                    "readout 'textregion' was requested but "
                    "`readout_options.textregion` is missing — refusing to "
                    "invent the trick hyperparameters (scale, "
                    "global_patch_threshold) for a method whose numbers get "
                    "published (see conf/eval/fg_ovd_textregion.yaml)."
                )
            tr = TextRegionOptions.from_config(block["textregion"])
        elif block.get("textregion") is not None:
            tr = TextRegionOptions.from_config(block["textregion"])
        return cls(
            mask_inversion=mi, key_bias_pool=kb, textregion=tr,
            alpha_batch_size=int(block.get("alpha_batch_size", _ALPHA_BATCH)),
        )


# --------------------------------------------------------------------------- #
# Capability
# --------------------------------------------------------------------------- #

def _reference_geometry():
    """The driver's ``(alpha_from_geometry, mask_batch, masked_crop_seeds)`` builders.

    Imported rather than reimplemented — see "Reference semantics" above; the
    leading underscores are the driver's own, and a second copy of this math is
    exactly the failure mode this import prevents. ``masked_crop_seeds`` is the
    crop-init seed builder (it wraps ``maskinversion.baselines.BASELINES[
    "masked_crop"]``, the callable the standalone bench seeds with). Deferred to
    embedder-build time so the four readout-axis tasks take no import-time
    dependency on the standalone driver (nor on its Alpha-CLIP backbone chain)
    unless a model-native readout is actually requested.
    """
    from evaluation.dense.alphaclip_region.runner import (
        _alpha_from_geometry,
        _mask_batch,
        _masked_crop_seeds,
    )

    return _alpha_from_geometry, _mask_batch, _masked_crop_seeds


def _reference_masked_crop_pair():
    """The driver's ``(pixels, alpha)`` builder for :data:`MASKED_CROP_ALPHA`.

    Its own accessor rather than a fourth slot on :func:`_reference_geometry`:
    that tuple is consumed by the MaskInversion family, which must not grow an
    import it does not use. Same deferral rationale.
    """
    from evaluation.dense.alphaclip_region.runner import _masked_crop_alpha_pair

    return _masked_crop_alpha_pair


def _has_alpha_channel(encoder) -> bool:
    """True for an Alpha-CLIP-style backbone (a visual tower with an alpha input).

    Probed on the wrapper's alpha API rather than by ``isinstance`` so this
    module imports without pulling every backbone in; ``alpha_from_mask`` +
    ``whole_image_alpha`` are implemented only by the backbones that take a
    region mask *before* the ViT runs, here :class:`~models.alphaclip.AlphaCLIP`.
    """
    vlm = getattr(encoder, "vlm", None)
    return (vlm is not None
            and callable(getattr(vlm, "alpha_from_mask", None))
            and callable(getattr(vlm, "whole_image_alpha", None)))


def _has_legrad_recipe(encoder) -> bool:
    """True when :func:`maskinversion.legrad.build_legrad` has a recipe for the
    backbone (HF-backed CLIP / SigLIP2 — Alpha-CLIP's vendored tower is not one).

    ``build_legrad`` stays the single source of truth: it raises on an unknown
    wrapper and :func:`build_region_embedder` turns that into the same fail-fast
    message this predicate would have produced.
    """
    vlm = getattr(encoder, "vlm", None)
    if vlm is None:
        return False
    from models.clip import CLIP          # deferred: keeps the import graph light
    from models.siglip2 import SigLIP2

    return isinstance(vlm, (CLIP, SigLIP2))


def _has_textregion_recipe(encoder) -> bool:
    """True when :func:`textregion.build_textregion` has a recipe for the
    backbone (HF-backed CLIP / SigLIP2 — Alpha-CLIP's vendored tower is not one).

    ``build_textregion`` stays the single source of truth: it raises on an
    unknown wrapper and :class:`_TextRegionEmbedder` turns that into the same
    fail-fast message this predicate would have produced. The dispatch is the
    same pair as :func:`_has_legrad_recipe`, but the two probes are kept
    separate — each mirrors its OWN builder, and the pairs need not stay equal.
    """
    vlm = getattr(encoder, "vlm", None)
    if vlm is None:
        return False
    from models.clip import CLIP          # deferred: keeps the import graph light
    from models.siglip2 import SigLIP2

    return isinstance(vlm, (CLIP, SigLIP2))


def _has_map_head_legrad(encoder) -> bool:
    """True when the column can serve ``key_bias_pool``: a LeGrad recipe AND a
    MAP pooling head whose per-key logits the method biases.

    Strictly narrower than :func:`_has_legrad_recipe` — that admits CLIP, whose
    global embedding comes from a CLS token, so there is no pooling attention to
    add a bias to and :func:`maskinversion.inversion.run_key_bias_pooling` raises
    ``TypeError`` at the first region. The MAP-head half is the backbone's own
    ``has_attention_pool_head()`` self-report (the same authority ``map_global``
    uses), so a new backbone turns this row on by implementing the head, not by
    being added to a list here.
    """
    return _has_legrad_recipe(encoder) and _has_pool_head(encoder)


def _has_region_surface(encoder) -> bool:
    """True when the encoder can serve the ordinary token-bag/global readouts.

    ``Encoder.region_pool`` is a plain method, so a mere ``hasattr`` says yes for
    EVERY column and an incapable backbone only blows up at the first forward —
    which is how an Alpha-CLIP column used to crash mid-eval. The real question
    is whether the column's ADAPTER implements the region path at all, i.e.
    whether it overrides ``FinetuneAdapter.pool_regions_from_tokens`` (the base
    raises ``NotImplementedError``). Duck-typed columns carry no adapter and
    implement ``region_pool`` themselves, so they are taken at face value.
    """
    if not callable(getattr(encoder, "region_pool", None)):
        return False
    adapter = getattr(encoder, "adapter", None)
    if adapter is None:
        return True
    from models.finetune_adapter import FinetuneAdapter  # deferred (heavy)

    return (type(adapter).pool_regions_from_tokens
            is not FinetuneAdapter.pool_regions_from_tokens)


def _overrides_base(vlm, method: str) -> bool:
    """Does ``vlm``'s class provide its OWN ``method``, or just BaseVLM's fallback?

    The distinction matters because two of ``BaseVLM``'s defaults are *silent*:
    :meth:`~models.base_vlm.BaseVLM.project_patch_tokens` L2-normalises the raw
    hidden tokens instead of projecting them into the text-comparable space, so a
    backbone that never overrides it does not raise — it returns a tensor in the
    wrong space (and, when hidden_dim != embed_dim, only crashes later in the
    scorer's matmul). ``is not`` against the base implementation is therefore the
    honest probe; a duck-typed backbone stub that is no ``BaseVLM`` subclass at
    all trivially passes it, which is what "take a duck column at face value"
    means here.
    """
    fn = getattr(type(vlm), method, None)
    if fn is None:
        return False
    from models.base_vlm import BaseVLM  # deferred: keeps the import graph light

    return fn is not getattr(BaseVLM, method, None)


def _accepts_kwarg(fn, name: str) -> bool:
    """Can ``fn`` be called with keyword ``name``? (explicit param or ``**kw``)"""
    params = inspect.signature(fn).parameters
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _has_dense_patch_surface(encoder) -> bool:
    """True when the column can produce TEXT-COMPARABLE per-patch features —
    what ``gap`` (mean of the region's patch features) means.

    ``gap`` goes through ``Encoder.dense_patch_features``, which prefers a trained
    per-token head and otherwise falls back to
    ``vlm.project_patch_tokens(tokens, head=...)``. Three cases, in that order:

    - a trained per-token class projection (OWL ``per_token``) IS the dense
      readout, so the backbone's own projection is never consulted;
    - a duck-typed column with no ``vlm`` implements ``dense_patch_features``
      itself and is taken at face value — the same stance
      :func:`_has_region_surface` takes for a column with no adapter;
    - otherwise the backbone must OVERRIDE ``project_patch_tokens`` (BaseVLM's
      fallback only L2-normalises raw hidden tokens — not text-comparable, and
      LVIS's variant of this row scored below chance on every column because of
      it) **and** accept the ``head`` keyword the dual-head recipe threads. A
      backbone whose override lacks that keyword raises ``TypeError:
      project_patch_tokens() got an unexpected keyword argument 'head'`` at the
      first region — the exact mid-run crash of the refexp CLIP-L shard.
    """
    if not callable(getattr(encoder, "dense_patch_features", None)):
        return False
    if getattr(getattr(encoder, "head", None), "class_proj", None) is not None:
        return True
    vlm = getattr(encoder, "vlm", None)
    if vlm is None:
        return True
    return (_overrides_base(vlm, "project_patch_tokens")
            and _accepts_kwarg(vlm.project_patch_tokens, "head"))


def _has_value_projection(encoder) -> bool:
    """True when the backbone provides the per-token value projection
    ``value_pool`` (TextRegion-style pooling) needs.

    Unlike ``gap`` this row calls ``encoder.vlm.project_patch_tokens(tokens)``
    DIRECTLY, so there is no encoder-level surface to take at face value: no
    ``vlm``, no row. And BaseVLM's inherited fallback does not count — it returns
    the normalised raw hidden tokens, which is not the value space this row
    claims to pool (and, when hidden_dim != embed_dim, does not even survive the
    scorer's matmul).
    """
    vlm = getattr(encoder, "vlm", None)
    return vlm is not None and _overrides_base(vlm, "project_patch_tokens")


def _has_pool_head(encoder) -> bool:
    """True when the backbone has the gradable, mask-aware attention pool head
    ``map_global`` pools the region's token bag through.

    ``BaseVLM.has_attention_pool_head`` exists for exactly this question and is
    the authority when the backbone answers it (CLIP says False and raises
    ``NotImplementedError("CLIP does not provide a gradable pool head")`` from
    ``pool_with_attention_head_grad`` — the mid-run crash of the LVIS CLIP-L
    shard). A duck-typed backbone stub that does not self-report is probed on the
    method itself.
    """
    vlm = getattr(encoder, "vlm", None)
    if vlm is None:
        return False
    reports = getattr(vlm, "has_attention_pool_head", None)
    if callable(reports):
        return bool(reports())
    return _overrides_base(vlm, "pool_with_attention_head_grad")


def _can_global_encode(encoder) -> bool:
    """True when the column can encode whole pixels globally — what ``crop``
    (cut the box out, resize, run the ordinary image path) needs and all it needs.

    ``Encoder.global_image_features`` already routes CLS-token backbones around
    the pool head they do not have, and ``FinetuneAdapter.image_features`` is
    abstract (every concrete adapter implements it), so this is satisfied by every
    real column — including one whose ONLY region path is model-native, e.g. an
    Alpha-CLIP column, which can legitimately host a crop row. Partial duck-typed
    columns that expose no global path (the OWLv2 seg encoder) fail it.
    """
    return callable(getattr(encoder, "global_image_features", None))


#: The single source of truth for "can encoder E serve readout R": one probe per
#: readout, plus the phrase :func:`require_support` uses to say what is missing.
#: Every probe interrogates the column's actual SURFACE (an adapter override, a
#: backbone self-report, a signature) — never a model-name list — so a new
#: backbone is classified by what it implements, with no edit here.
_REQUIREMENTS: dict[str, tuple] = {
    "region_pool": (
        _has_region_surface,
        "the dense region surface (patch tokens + a pooling head); this "
        "backbone's adapter implements no region path",
    ),
    "gap": (
        _has_dense_patch_surface,
        "a per-patch projection into the text-comparable space "
        "(`project_patch_tokens(tokens, head=...)`, or a trained per-token head); "
        "this backbone provides neither, and BaseVLM's fallback only normalises "
        "the raw hidden tokens",
    ),
    "crop": (
        _can_global_encode,
        "a global image path (`global_image_features`) to encode the cut-out box",
    ),
    "map_global": (
        _has_pool_head,
        "a gradable attention pool head (`pool_with_attention_head_grad`); this "
        "backbone provides none (`has_attention_pool_head()` is False)",
    ),
    "value_pool": (
        _has_value_projection,
        "a per-patch value projection (`vlm.project_patch_tokens`); this backbone "
        "has only BaseVLM's normalise-the-raw-tokens fallback, which is not the "
        "value space this row pools",
    ),
    "alpha": (
        _has_alpha_channel,
        "an Alpha-CLIP-style backbone with an alpha channel",
    ),
    # Same requirement as `alpha` — it is the same channel, reached through a
    # crop — so a column serving one always serves the other.
    MASKED_CROP_ALPHA: (
        _has_alpha_channel,
        "an Alpha-CLIP-style backbone with an alpha channel (the published "
        "region protocol delivers the region as a 1.5x crop AND that channel)",
    ),
    # Every MaskInversion variant runs the SAME optimisation on the same engine —
    # the adaptations change the init and the map normalisation, never what the
    # backbone must provide — so they share one probe.
    **{
        name: (
            _has_legrad_recipe,
            "a backbone with a LeGrad recipe (CLIP / SigLIP2)",
        )
        for name in MASK_INVERSION_VARIANTS
    },
    KEY_BIAS_READOUT: (
        _has_map_head_legrad,
        "a LeGrad recipe AND a gradable MAP attention pool head to bias "
        "(`has_attention_pool_head()`); SigLIP/SigLIP2 only — CLIP pools through "
        "a CLS token, so there are no per-key pooling logits to add a bias to",
    ),
    # Both TextRegion variants run the SAME per-backbone readout — the tricks
    # change the working resolution and the mask, never what the backbone must
    # provide — so they share one probe.
    **{
        name: (
            _has_textregion_recipe,
            "a backbone with a TextRegion recipe (HF-backed CLIP / SigLIP2)",
        )
        for name in TEXTREGION_VARIANTS
    },
}
assert set(_REQUIREMENTS) == set(REGION_READOUTS), "readout capability table drift"


def supports(encoder, readout: str) -> bool:
    """Can ``encoder`` serve ``readout``?

    A column may declare its own set as ``region_readouts`` (the duck-typed
    escape hatch the dense suite already uses for partial encoders); otherwise
    the answer comes from that readout's probe in :data:`_REQUIREMENTS`.

    Raises ``ValueError`` on a readout name that is not in :data:`REGION_READOUTS`
    — every caller validates its own (per-task) subset first, so an unknown name
    reaching here is a bug, not a "no".
    """
    readout = str(readout)
    if readout not in _REQUIREMENTS:
        raise ValueError(
            f"unknown readout {readout!r}; known: {list(REGION_READOUTS)}."
        )
    declared = getattr(encoder, "region_readouts", None)
    if declared is not None:
        return readout in {str(r) for r in declared}
    return bool(_REQUIREMENTS[readout][0](encoder))


def serves_any_region_readout(encoder) -> bool:
    """Capability predicate for the readout-axis tasks (refexp / LVIS / FG-OVD).

    Those tasks used to be gated on ``_has("region_pool")``, which admitted any
    column with the method and left an Alpha-CLIP column to die at its first
    forward. The honest gate is "can this column produce a region embedding by
    SOME readout" — an Alpha-CLIP column qualifies through its alpha channel and
    is then held to the per-readout check in the task runner.

    Every row of these tasks is a SCORED row (a region embedding ranked against
    text), so the text half is part of the gate: a column that can produce
    embeddings but cannot score them against a vocabulary — the OWLv2 seg column
    (:class:`~evaluation.dense.zeroshot_segmentation.owlv2_encoder.Owlv2SegEncoder`)
    has dense patch features and no ``score`` — belongs to the segmentation
    table, not this one. Without this half its ``dense_patch_features`` alone
    would admit it (a duck-typed column is taken at face value, see
    :func:`_has_dense_patch_surface`) and it would die at the first ranking.
    """
    if not all(callable(getattr(encoder, m, None)) for m in ("score", "text_features")):
        return False
    return any(supports(encoder, r) for r in REGION_READOUTS)


def requirement_of(readout: str) -> str:
    """What a column must provide to serve ``readout``, as a phrase.

    The one place the "what is missing" half of every capability message comes
    from — :func:`require_support` below and the skip/refusal messages in
    :func:`evaluation.dense.config.check_encoder_readout_support` all read it,
    so a new readout describes itself once, in :data:`_REQUIREMENTS`.
    """
    readout = str(readout)
    if readout not in _REQUIREMENTS:
        raise ValueError(
            f"unknown readout {readout!r}; known: {list(REGION_READOUTS)}."
        )
    return _REQUIREMENTS[readout][1]


def require_support(encoder, readout: str) -> None:
    """Raise unless ``encoder`` can serve ``readout`` (names both, and what is
    missing — the message a mid-run ``NotImplementedError``/``TypeError`` never
    gave)."""
    if supports(encoder, readout):
        return
    name = getattr(encoder, "name", type(encoder).__name__)
    raise ValueError(
        f"encoder {name!r} cannot serve readout {readout!r}: "
        f"{readout!r} needs {requirement_of(readout)}."
    )


# --------------------------------------------------------------------------- #
# Region geometry (the one shape both methods consume)
# --------------------------------------------------------------------------- #

def _geometry(regions, *, use_masks: bool) -> list[tuple]:
    """``[(box_xywh_norm, mask_or_None, False)]`` — the driver's geometry rows.

    ``use_masks=False`` drops the segmentation mask so the region is delivered as
    its box rectangle, which is what a task's ``box`` conditioning source means
    (both reference builders fall back to the box when the mask is ``None``).
    The trailing ``False`` is the driver's localization-miss flag; GT geometry
    never misses.
    """
    rows = []
    for r in regions:
        box = getattr(r, "box_xywh_norm", None)
        if box is None:
            raise TypeError(
                f"region {r!r} has no `box_xywh_norm`; the alpha / mask_inversion "
                "readouts are driven by region geometry, not patch bags."
            )
        rows.append((box, getattr(r, "mask", None) if use_masks else None, False))
    return rows


# --------------------------------------------------------------------------- #
# The embedders
# --------------------------------------------------------------------------- #

class _AlphaEmbedder:
    """Alpha-CLIP's native region path, batched over one image's regions.

    The alpha channel enters ``conv1_alpha`` alongside the pixels, so every
    region needs its own ViT forward; the pixels are identical across an image's
    regions, so they are broadcast and only the alpha varies. Batches are capped
    at ``alpha_batch_size`` to bound activation memory.
    """

    def __init__(self, encoder, transform, *, batch_size: int):
        self._enc = encoder
        self._tf = transform
        self._batch = max(1, int(batch_size))
        self._alpha_from_geometry, _mb, _cs = _reference_geometry()

    @torch.no_grad()
    def __call__(self, image, regions, *, use_masks: bool) -> torch.Tensor:
        enc = self._enc
        size = int(enc.image_size)
        pixels = self._tf(image)                                   # (3, S, S) cpu
        alphas = [self._alpha_from_geometry(mask, box, size)       # (1, S, S) cpu
                  for box, mask, _miss in _geometry(regions, use_masks=use_masks)]
        dtype = getattr(enc, "autocast_dtype", None)
        out: list[torch.Tensor] = []
        for i in range(0, len(alphas), self._batch):
            chunk = alphas[i : i + self._batch]
            pix = pixels.unsqueeze(0).expand(len(chunk), -1, -1, -1).to(enc.device)
            alpha = torch.stack(chunk).to(enc.device)
            with torch.autocast(device_type=enc.device.type, dtype=dtype,
                                enabled=dtype is not None):
                # The wrapper's own single-image region path re-normalises and
                # squeezes; the batched tower call is the only shape that lets an
                # image's regions share one launch. Same call the standalone
                # driver makes (RegionModel.encode_images).
                feats = enc.vlm.model.encode_image(pix, alpha)
            out.append(feats.float())
        return torch.cat(out, dim=0)                               # (R, D)


class _MaskedCropAlphaEmbedder:
    """The PUBLISHED region protocol: a square 1.5x box crop *plus* the alpha channel.

    See :data:`MASKED_CROP_ALPHA`. Unlike :class:`_AlphaEmbedder` the pixels move
    with the region (the crop follows the box), so there is nothing to broadcast
    and each region costs its own transform as well as its own forward; the batch
    cap is shared with ``alpha`` because the tower cost per item is identical.
    """

    def __init__(self, encoder, transform, *, batch_size: int):
        self._enc = encoder
        self._tf = transform
        self._batch = max(1, int(batch_size))
        self._pair = _reference_masked_crop_pair()

    @torch.no_grad()
    def __call__(self, image, regions, *, use_masks: bool) -> torch.Tensor:
        enc = self._enc
        size = int(enc.image_size)
        rows = _geometry(regions, use_masks=use_masks)
        pairs = [self._pair(image, mask, box, size=size, transform=self._tf)
                 for box, mask, _miss in rows]
        dtype = getattr(enc, "autocast_dtype", None)
        out: list[torch.Tensor] = []
        for i in range(0, len(pairs), self._batch):
            chunk = pairs[i : i + self._batch]
            pix = torch.stack([p for p, _a in chunk]).to(enc.device)
            alpha = torch.stack([a for _p, a in chunk]).to(enc.device)
            with torch.autocast(device_type=enc.device.type, dtype=dtype,
                                enabled=dtype is not None):
                feats = enc.vlm.model.encode_image(pix, alpha)
            out.append(feats.float())
        return torch.cat(out, dim=0)                               # (R, D)


class _MiSession:
    """State one column's whole MaskInversion family shares.

    Two things, both per (encoder, ``mask_inversion`` options):

    - **the LeGrad engine.** Building it costs a text-tower forward (the
      background-sink correction), and every rung of the ladder runs on the SAME
      engine — the adaptations change the init and the map normalisation, not the
      backbone or the resolution — so four engines would be four times the setup
      for identical objects.
    - **the masked-crop seed of the current image.** ``_cropinit`` and
      ``_adapted`` seed the LET from the identical embedding, which costs one
      backbone forward per REGION; computing it twice would double the cheapest-
      to-share part of the run. One slot only: the readout-axis runners iterate
      image-outer / readout-inner, so consecutive calls hit, and nothing is held
      across images. The key is object IDENTITY of the exact ``(image, regions)``
      the caller passed (both kept alive here, so the ids cannot be recycled onto
      other objects) — a caller that rebuilds either simply misses and recomputes.

    The LeGrad *capture* is deliberately NOT cached: it pins the image's trunk
    activations and the double-backward graph, and the runners interleave sources
    (box then mask) between readouts, so a one-slot capture would hold gigabytes
    across calls that will never reuse it.
    """

    def __init__(self, encoder, options: MaskInversionOptions):
        self.encoder = encoder
        self.options = options
        _alpha, self.mask_batch, self._crop_seeds = _reference_geometry()
        try:
            self.engine = _legrad_engine(
                encoder.vlm, layer_index=int(options.layer_index),
                image_size=int(options.image_size),
            )
        except TypeError as exc:                # no recipe for this backbone
            raise ValueError(
                f"encoder {getattr(encoder, 'name', '?')!r} cannot serve the "
                f"MaskInversion readouts: {exc}"
            ) from exc
        self._seed_slot: tuple | None = None

    def target_masks(self, rows) -> torch.Tensor:
        """``(R, S, S)`` optimisation targets for one image's geometry rows.

        ``_mask_batch`` falls back to the box rectangle for a mask that vanishes
        under the resize — ``run_mask_inversion`` RAISES on an all-zero target,
        and one degenerate region would otherwise kill a multi-hour run.
        """
        return self.mask_batch(rows, int(self.options.mask_size))

    def crop_seeds(self, image, regions, rows, use_masks: bool) -> torch.Tensor:
        """``(R, D)`` masked-crop embeddings for this image, computed once."""
        key = (id(image), id(regions), bool(use_masks))
        if self._seed_slot is not None and self._seed_slot[0] == key:
            return self._seed_slot[3]
        seeds = self._crop_seeds(self.encoder.vlm, image, rows)
        # Hold `image` and `regions` so their ids stay bound to THEM (a freed
        # object's id can be handed to an unrelated one, which would turn a stale
        # slot into a wrong seed rather than a miss).
        self._seed_slot = (key, image, regions, seeds)
        return seeds


class _MaskInversionEmbedder:
    """One MaskInversion variant: one capture + one joint optimisation per image.

    Deliberately NOT under ``torch.no_grad``: the method IS a gradient
    optimisation, and every task-facing caller runs inside the suite's no-grad
    envelope, so the grad context is re-enabled here and the result is detached
    at the boundary. The task contract therefore stays no-grad.

    The per-image cost is ONE trunk forward (``engine.capture``) plus
    ``iterations`` joint steps on the whole ``(R, D)`` matrix — never a loop over
    regions. Images with more than ``max_regions`` regions are chunked, because
    the method holds per-region activations.

    ``variant`` selects the row: it picks the map normalisation (official min-max
    vs the ``denoise_quantile`` clip) and whether the LET is seeded from the
    masked crop, exactly as :data:`MASK_INVERSION_VARIANTS` declares.
    """

    def __init__(self, session: _MiSession, variant: str):
        if variant not in MASK_INVERSION_VARIANTS:
            raise ValueError(
                f"unknown MaskInversion variant {variant!r}; "
                f"known: {list(MASK_INVERSION_VARIANTS)}."
            )
        self._sess = session
        self._variant = variant
        options = session.options
        denoised, self._cropinit = MASK_INVERSION_VARIANTS[variant]
        from maskinversion.inversion import MaskInversionConfig

        self._cfg = MaskInversionConfig(
            iterations=int(options.iterations), lr=float(options.lr),
            alpha=float(options.alpha),
            # The ONLY difference between the plain and the denoised rows: which
            # quantile normalises the explainability map (None = official min-max).
            robust_norm_quantile=(options.denoise_quantile if denoised
                                  else options.robust_norm_quantile),
            fast_decomposition=bool(options.fast_decomposition),
        )

    def __call__(self, image, regions, *, use_masks: bool) -> torch.Tensor:
        sess = self._sess
        opts, engine = sess.options, sess.engine
        rows = _geometry(regions, use_masks=use_masks)
        masks = sess.target_masks(rows)                             # (R, S, S)
        device = sess.encoder.device
        seeds = (sess.crop_seeds(image, regions, rows, use_masks)
                 if self._cropinit else None)                       # (R, D) | None
        pixel_values = engine.preprocess(image)
        out: list[torch.Tensor] = []
        with torch.enable_grad():
            for start in range(0, len(rows), int(opts.max_regions)):
                stop = start + int(opts.max_regions)
                chunk = masks[start:stop].to(device)
                capture = engine.capture(pixel_values, num_masks=int(chunk.shape[0]))
                init = None if seeds is None else seeds[start:stop]
                res = _mask_inversion(engine, image, chunk, self._cfg, capture,
                                      init_embeddings=init)
                out.append(res.embeddings.detach().float())
                # The capture holds the image's trunk activations and the result
                # its explainability maps; drop both before the next chunk
                # allocates.
                del capture, res, chunk
        return torch.cat(out, dim=0).to(device)                     # (R, D), detached


class _KeyBiasEmbedder:
    """``key_bias_pool``: optimise a per-key logit bias in the MAP attention.

    Same per-image shape as :class:`_MaskInversionEmbedder` (one call, all of the
    image's masks, chunked at ``max_regions``) and the same target masks, so the
    two rows of a table are the same protocol with a different optimised
    parameter. Cheaper per image: only the MAP-head softmax re-runs, there is no
    backbone graph and no double backward, which is why ``iterations`` is its own
    (much larger) knob.
    """

    def __init__(self, session: _MiSession, options: KeyBiasOptions):
        self._sess = session
        from maskinversion.inversion import KeyBiasConfig

        self._cfg = KeyBiasConfig(iterations=int(options.iterations),
                                  lr=float(options.lr),
                                  bias_l2=float(options.bias_l2))

    def __call__(self, image, regions, *, use_masks: bool) -> torch.Tensor:
        sess = self._sess
        opts, engine = sess.options, sess.engine
        rows = _geometry(regions, use_masks=use_masks)
        masks = sess.target_masks(rows)
        device = sess.encoder.device
        out: list[torch.Tensor] = []
        with torch.enable_grad():
            for start in range(0, len(rows), int(opts.max_regions)):
                chunk = masks[start : start + int(opts.max_regions)].to(device)
                # capture=None: this method needs only the post-LN trunk tokens,
                # which it forwards itself under no_grad — building a full LeGrad
                # capture (the MAP head re-applied WITH grad per selected layer)
                # just to hand it one tensor would cost more than it saves.
                res = _key_bias_pooling(engine, image, chunk, self._cfg)
                out.append(res.embeddings.detach().float())
                del res, chunk
        return torch.cat(out, dim=0).to(device)                     # (R, D), detached


class _TextRegionEmbedder:
    """One TextRegion variant: training-free, one (possibly tiled) forward per
    image, all of the image's regions read out of the assembled feature grid.

    The variant name selects the trick pair exactly as
    :data:`TEXTREGION_VARIANTS` declares; the engine owns the whole pipeline
    (rescale → tile → encode → blend → filter → readout), so the caller's
    ``transform`` is never used — TextRegion's preprocessing IS part of the
    published method. Soft-mask handling and the two fixed-cardinality
    fallbacks are documented in :mod:`textregion.engine`.
    """

    def __init__(self, encoder, variant: str, options: TextRegionOptions | None):
        if variant not in TEXTREGION_VARIANTS:
            raise ValueError(
                f"unknown TextRegion variant {variant!r}; "
                f"known: {list(TEXTREGION_VARIANTS)}."
            )
        multi_resolution, gp_filter = TEXTREGION_VARIANTS[variant]
        from textregion import TextRegionConfig, build_textregion

        if multi_resolution:
            # RegionEmbedOptions.from_config already refuses a faithful row
            # without the block; this guards the direct-construction path.
            if options is None:
                raise ValueError(
                    f"readout {variant!r} needs RegionEmbedOptions.textregion "
                    "(scale, global_patch_threshold); refusing to invent "
                    "hyperparameters."
                )
            cfg = TextRegionConfig.faithful(
                scale=options.scale,
                global_patch_threshold=options.global_patch_threshold,
                tile_batch_size=options.tile_batch_size,
            )
        else:
            cfg = TextRegionConfig.plain()
        try:
            self._engine = build_textregion(encoder.vlm, cfg)
        except TypeError as exc:               # no recipe for this backbone
            raise ValueError(
                f"encoder {getattr(encoder, 'name', '?')!r} cannot serve the "
                f"TextRegion readouts: {exc}"
            ) from exc

    @torch.no_grad()
    def __call__(self, image, regions, *, use_masks: bool) -> torch.Tensor:
        rows = _geometry(regions, use_masks=use_masks)
        return self._engine.region_embeddings(image, rows)      # (R, D) fp32


def _legrad_engine(vlm, **kwargs):
    """Indirection over :func:`maskinversion.legrad.build_legrad` (deferred import,
    and the seam the unit tests replace to exercise the batching contract)."""
    from maskinversion.legrad import build_legrad

    return build_legrad(vlm, **kwargs)


def _mask_inversion(engine, image, masks, cfg, capture, init_embeddings=None):
    """Indirection over :func:`maskinversion.inversion.run_mask_inversion` (see
    :func:`_legrad_engine` for why it exists)."""
    from maskinversion.inversion import run_mask_inversion

    return run_mask_inversion(engine, image, masks, cfg, capture=capture,
                              init_embeddings=init_embeddings)


def _key_bias_pooling(engine, image, masks, cfg):
    """Indirection over :func:`maskinversion.inversion.run_key_bias_pooling` (see
    :func:`_legrad_engine` for why it exists)."""
    from maskinversion.inversion import run_key_bias_pooling

    return run_key_bias_pooling(engine, image, masks, cfg)


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #

def build_region_embedder(encoder, readout: str, *, options: RegionEmbedOptions,
                          transform=None, session: _MiSession | None = None):
    """One reusable ``(image, regions, use_masks) -> (R, D)`` embedder.

    Build ONE per (encoder, readout) and call it per image: for the MaskInversion
    family the LeGrad engine costs a text-tower forward to build, and for
    ``alpha`` the transform is worth memoizing. ``transform`` defaults to the
    encoder's own squash region transform — pass the shared
    :meth:`~evaluation.dense.cache.FeatureCache.transform` so the alpha map and
    the pixels are squashed by the identical pipeline.

    ``session`` is the per-column :class:`_MiSession` the MaskInversion family
    shares (engine + masked-crop seed slot); :func:`build_region_embedders` makes
    one per encoder. Left ``None`` this builds a private one, which is correct but
    pays the engine build — and the crop seeds — once per readout instead of once
    per column.
    """
    if readout not in REGION_EMBEDDERS:
        raise ValueError(
            f"unknown region embedder {readout!r}; known: {list(REGION_EMBEDDERS)}."
        )
    require_support(encoder, readout)
    if readout in _ALPHA_READOUTS:
        tf = transform if transform is not None else build_region_transform_for_vlm(
            encoder.vlm, image_size=encoder.image_size, letterbox=False,
        )
        cls = _AlphaEmbedder if readout == "alpha" else _MaskedCropAlphaEmbedder
        return cls(encoder, tf, batch_size=options.alpha_batch_size)
    if readout in TEXTREGION_VARIANTS:
        return _TextRegionEmbedder(encoder, readout, options.textregion)
    if options.mask_inversion is None:
        raise ValueError(
            f"readout {readout!r} needs RegionEmbedOptions.mask_inversion "
            "(iterations/lr/…); refusing to invent hyperparameters."
        )
    if session is None:
        session = _MiSession(encoder, options.mask_inversion)
    if readout == KEY_BIAS_READOUT:
        if options.key_bias_pool is None:
            raise ValueError(
                f"readout {readout!r} needs RegionEmbedOptions.key_bias_pool "
                "(iterations/lr/bias_l2); refusing to invent hyperparameters."
            )
        return _KeyBiasEmbedder(session, options.key_bias_pool)
    return _MaskInversionEmbedder(session, readout)


def build_region_embedders(encoders, readouts, *, options: RegionEmbedOptions,
                           transform_of=None) -> dict:
    """``{(encoder.name, readout): embedder}`` for the readouts of this module.

    A no-op (empty dict, zero cost) when no such readout was requested — which is
    every pre-existing config. ``transform_of`` maps an encoder to its image
    transform (typically ``cache.transform``).

    One :class:`_MiSession` per ENCODER (not per pair), so a table running the
    whole ladder builds one LeGrad engine and computes each image's masked-crop
    seed once for ``_cropinit`` and ``_adapted`` together.
    """
    wanted = [str(r) for r in readouts if str(r) in REGION_EMBEDDERS]
    if not wanted:
        return {}
    out: dict = {}
    for enc in encoders:
        session = None
        for r in wanted:
            if not supports(enc, r):
                continue
            mi_family = r in MASK_INVERSION_VARIANTS or r == KEY_BIAS_READOUT
            if mi_family and session is None and options.mask_inversion is not None:
                session = _MiSession(enc, options.mask_inversion)
            out[(enc.name, r)] = build_region_embedder(
                enc, r, options=options, session=session,
                transform=None if transform_of is None else transform_of(enc),
            )
    return out


def embed_regions(encoder, image, regions, *, readout: str,
                  options: RegionEmbedOptions, use_masks: bool = True,
                  transform=None) -> torch.Tensor:
    """One-shot ``(R, D)`` region embedding — builds an embedder per call.

    Convenience for a single image; in a loop use :func:`build_region_embedder`
    so the (expensive) MaskInversion engine is built once.
    """
    embedder = build_region_embedder(encoder, readout, options=options,
                                     transform=transform)
    return embedder(image, regions, use_masks=use_masks)
