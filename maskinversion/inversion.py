"""MaskInversion: per-mask test-time optimisation of a region embedding.

Reimplements MaskInversion (Bousselham et al., arXiv:2407.20034) on the HF
LeGrad engines in :mod:`maskinversion.legrad`. The backbone stays frozen; per
mask a single d-dim embedding (the "localized embedding token", LET) is
optimised for K steps so that its LeGrad explainability map matches the query
mask under a soft Dice loss, optionally pulled back towards the global image
embedding by an ``alpha``-weighted cosine regulariser (the paper uses
``alpha = 5`` for RefCOCO/RefCOCO+ and ``0`` elsewhere).

Cost structure: **one** image forward per image (the capture); each of the
``R x K`` iterations is a backward through the captured graph
(``retain_graph``) plus an AdamW step on the (R, d) LET matrix. This is the
"vanilla (recompute)" mode of the paper's runtime table and remains the
default. ``MaskInversionConfig.fast_decomposition`` opts in to their §3.3
gradient decomposition (CLIP only, see
:meth:`~maskinversion.legrad.ClipLeGrad.build_fast_decomposition`), which is
mathematically exact and replaces the per-iteration double backward with a
contraction against constants linearised once per capture.

Diagnostics: per-iteration Dice/regulariser traces and the final map-vs-mask
IoU are returned per mask. These are the probes for the key-dominance and
background-sink predictions — log them, don't drop them.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image

from maskinversion.legrad import LeGradCapture, _LeGradBase, _min_max
from models.map_head import map_head_qkv, map_head_readout

__all__ = ["MaskInversionConfig", "MaskInversionResult", "run_mask_inversion",
           "KeyBiasConfig", "KeyBiasResult", "run_key_bias_pooling",
           "soft_dice_loss"]


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-mask soft Dice loss, official formulation (smooth = 1).

    Args:
        pred: (R, H, W) predicted maps in [0, 1].
        target: (R, H, W) binary target masks.

    Returns:
        (R,) per-mask losses (callers reduce; keeping them separate feeds the
        per-mask trace).
    """
    smooth = 1.0
    p = pred.reshape(pred.shape[0], -1)
    t = target.reshape(target.shape[0], -1)
    intersection = (p * t).sum(dim=-1)
    return 1.0 - (2.0 * intersection + smooth) / (p.sum(dim=-1) + t.sum(dim=-1) + smooth)


@dataclass
class MaskInversionConfig:
    """Hyperparameters; defaults are the official implementation's."""

    iterations: int = 10
    lr: float = 0.1
    """Official class default; the released example script uses 0.5."""
    weight_decay: float = 0.0
    alpha: float = 0.0
    """Weight of the pull-back-to-anchor regulariser (paper: 5 for referring
    expressions, 0 for object-only tasks). The anchor is the init embedding."""
    robust_norm_quantile: float | None = None
    """SigLIP2 adaptation (sink denoising): normalise the LeGrad map by a
    quantile clip (e.g. 0.99) instead of the raw min-max, so residual
    background-sink mass can't pin the normalisation. ``None`` = official
    min-max."""
    fast_decomposition: bool = False
    """Opt in to the paper's §3.3 gradient decomposition (CLIP only).

    Off = the vanilla loop described in this module's docstring. On = the
    LET-independent part of ``d map / d probs`` is hoisted out of the loop once
    per capture, so each iteration is a contraction instead of a double
    backward. Mathematically exact — the two paths agree to float noise — but
    it only *pays* above a handful of masks (the precompute is amortised over
    R x K). Fails fast on backbones without a decomposition (SigLIP): a silent
    fallback would hide that the run never got the speed-up."""


@dataclass
class MaskInversionResult:
    embeddings: torch.Tensor
    """(R, D) L2-normalised optimised localized embeddings."""
    expl_maps: torch.Tensor
    """(R, H, W) explainability maps at mask resolution, detached — recomputed
    from the *returned* ``embeddings`` after the final optimizer step, so map
    and embedding always correspond."""
    dice_trace: list[list[float]]
    """dice_trace[k][r] = mask r's Dice loss at iteration k."""
    reg_trace: list[float]
    """Mean regulariser term per iteration (empty when alpha == 0)."""
    final_iou: list[float]
    """Per mask: IoU between the final map thresholded at 0.5 and the mask —
    the direct measure of how well the optimisation matched the region."""
    global_embedding: torch.Tensor
    """(R, D) L2-normalised global embedding, for reference."""
    sink_patches: int | None = None
    """Patches zeroed by the SigLIP sink correction (None for CLIP / when the
    correction is off) — the token-localised-vs-diffuse sink diagnostic."""


def run_mask_inversion(
    engine: _LeGradBase,
    image: Image.Image,
    masks: torch.Tensor,
    cfg: MaskInversionConfig,
    capture: LeGradCapture | None = None,
    init_embeddings: torch.Tensor | None = None,
) -> MaskInversionResult:
    """Optimise one localized embedding per mask on a frozen backbone.

    Args:
        engine: a LeGrad engine (:class:`ClipLeGrad` / :class:`SiglipLeGrad`).
        image: the input image.
        masks: (R, H, W) float tensor of binary masks, any resolution — the
            explainability map is bilinearly resized to the mask resolution
            before the Dice loss, exactly as in the official code.
        cfg: hyperparameters.
        capture: pass a precomputed capture to reuse the image forward (it
            must have been captured with ``num_masks == masks.shape[0]``).
        init_embeddings: (R, D) per-mask seed directions — the crop-init
            adaptation (crop-exceeds-pool: a masked-crop embedding is a better
            region vector than the global, and with only K steps the init
            basin dominates). Rescaled to the per-mask global-embedding norm
            so AdamW dynamics stay comparable; the ``alpha`` regulariser
            re-anchors to this seed too. ``None`` = official global init.

    Returns:
        :class:`MaskInversionResult` with embeddings, maps and traces.
    """
    if masks.ndim != 3:
        raise ValueError(f"masks must be (R, H, W), got {tuple(masks.shape)}")
    num_masks = masks.shape[0]
    if (masks.reshape(num_masks, -1).sum(dim=-1) == 0).any():
        raise ValueError("empty mask in batch — MaskInversion needs a nonempty target")

    if capture is None:
        pixel_values = engine.preprocess(image)
        capture = engine.capture(pixel_values, num_masks=num_masks)
    masks = masks.to(capture.global_embedding.device).float()

    global_norm = F.normalize(capture.global_embedding, dim=-1)
    if init_embeddings is not None:
        if init_embeddings.shape != capture.global_embedding.shape:
            raise ValueError(
                f"init_embeddings {tuple(init_embeddings.shape)} must match the "
                f"global embedding {tuple(capture.global_embedding.shape)}")
        scale = capture.global_embedding.norm(dim=-1, keepdim=True)
        seed = F.normalize(init_embeddings.to(scale.device).float(), dim=-1) * scale
    else:
        seed = capture.global_embedding
    anchor_norm = F.normalize(seed, dim=-1).detach()
    let = seed.detach().clone().requires_grad_(True)
    optimizer = torch.optim.AdamW([let], lr=cfg.lr, weight_decay=cfg.weight_decay)

    # §3.3: one linearisation per capture, reused by all R x K iterations. Built
    # before the loop so an unsupported backbone fails immediately, not after
    # the first (wasted) forward.
    fast = engine.build_fast_decomposition(capture) if cfg.fast_decomposition else None

    def _map(embeddings: torch.Tensor, create_graph: bool) -> torch.Tensor:
        if fast is None:
            return engine.explainability_map(
                capture, embeddings, robust_quantile=cfg.robust_norm_quantile,
                create_graph=create_graph)
        # The fast path has no inner autograd.grad, hence no second-order graph
        # to suppress — create_graph is meaningless for it.
        return engine.explainability_map_fast(
            capture, fast, embeddings, robust_quantile=cfg.robust_norm_quantile)

    dice_steps: list[torch.Tensor] = []
    reg_steps: list[torch.Tensor] = []
    for _ in range(cfg.iterations):
        let_norm = F.normalize(let, dim=-1)
        expl = _map(let_norm, create_graph=True)
        # NB the two-hop upsample (grid -> x patch_size inside the engine, then
        # -> mask resolution here) is deliberate: composed bilinears are not a
        # single bilinear, so a one-hop grid -> mask interpolation would change
        # the Dice landscape and drift from the oracle-validated map numerics.
        expl = F.interpolate(expl, size=masks.shape[-2:], mode="bilinear")[:, 0]
        dice = soft_dice_loss(expl, masks)
        loss = dice.mean()
        if cfg.alpha != 0.0:
            reg = (1.0 - (anchor_norm * let_norm).sum(dim=-1)).mean()
            loss = loss + cfg.alpha * reg
            reg_steps.append(reg.detach())
        dice_steps.append(dice.detach())

        optimizer.zero_grad()
        # Targeted grad instead of loss.backward(): the backbone's parameters
        # all require grad but are never stepped, so a full backward would
        # pointlessly accumulate .grad over every weight each iteration.
        # retain_graph: the capture's forward graph is shared by all
        # iterations (and by the sink map) — it must survive every backward.
        # The fast path never touches that graph (its factors are detached
        # constants), so there retaining would only pin dead buffers.
        (let_grad,) = torch.autograd.grad(loss, let, retain_graph=fast is None)
        let.grad = let_grad
        optimizer.step()

    # Traces accumulate on-device and transfer once: per-element .item() costs
    # one GPU sync per region per iteration.
    dice_trace = torch.stack(dice_steps).cpu().tolist() if dice_steps else []
    reg_trace = torch.stack(reg_steps).cpu().tolist() if reg_steps else []

    # The loop computes each map *before* stepping, so its last map reflects
    # K-1 steps. Recompute once after the final step (mirroring
    # run_key_bias_pooling) so the returned map/IoU correspond to the returned
    # embedding; create_graph=False — nothing differentiates through this map.
    embeddings = F.normalize(let.detach(), dim=-1)
    expl = _map(embeddings, create_graph=False)
    final_maps = F.interpolate(
        expl, size=masks.shape[-2:], mode="bilinear")[:, 0].detach()
    hard = final_maps > 0.5
    target = masks > 0.5
    inter = (hard & target).reshape(num_masks, -1).sum(dim=-1).float()
    union = (hard | target).reshape(num_masks, -1).sum(dim=-1).float()
    final_iou = (inter / union.clamp(min=1)).tolist()

    return MaskInversionResult(
        embeddings=embeddings,
        expl_maps=final_maps,
        dice_trace=dice_trace,
        reg_trace=reg_trace,
        final_iou=final_iou,
        global_embedding=global_norm.detach(),
        sink_patches=(int(capture.sink_zero_mask.sum())
                      if capture.sink_zero_mask is not None else None),
    )


# --------------------------------------------------------------------------- #
# Key-side variant: test-time approximation of key-side conditioning
# --------------------------------------------------------------------------- #

@dataclass
class KeyBiasConfig:
    """Hyperparameters for :func:`run_key_bias_pooling`.

    The optimisation is far cheaper than MaskInversion (no backbone graph, no
    double backprop — only the MAP head re-runs), so more iterations are free.
    """

    iterations: int = 50
    lr: float = 0.5
    """AdamW step on the logit-scale bias (logits are O(1) numbers)."""
    bias_l2: float = 0.0
    """Optional pull toward the unbiased attention (0 = pure mask matching)."""


@dataclass
class KeyBiasResult:
    embeddings: torch.Tensor
    """(R, D) L2-normalised MAP-pooled embeddings under the biased attention."""
    attn_maps: torch.Tensor
    """(R, H, W) final head-mean attention maps at mask resolution, detached."""
    dice_trace: list[list[float]]
    final_iou: list[float]


def run_key_bias_pooling(
    engine,
    image: Image.Image,
    masks: torch.Tensor,
    cfg: KeyBiasConfig,
    capture: LeGradCapture | None = None,
) -> KeyBiasResult:
    """Optimise a per-key logit bias in the MAP attention to match each mask.

    Query-shaped steering has weak leverage over SigLIP2's MAP attention, so
    this variant moves the optimised parameter to the key/logit side. NB the
    *reason* was originally misdiagnosed as "key-dominance" (the keys fixing the
    allocation). That is false: a probe of the MAP head measures it as
    highly query-sensitive (a random query re-ranks the attention and costs
    12-18 pts of ImageNet top-1). What is degenerate is the probe->query
    pathway — ``W_q p`` is tiny and lands parallel to ``b_q`` (per-head cos
    0.95-0.99), so the probe can only rescale the query, i.e. change the softmax
    temperature, never the ranking. A logit bias is the knob that re-ranks:
    ``probs = softmax(qk/sqrt(d) +
    b)`` with one bias ``b in R^N`` per mask, Dice between the (min-max
    normalised, upsampled) head-mean attention row and the mask, then the
    region embedding is the MAP pool **under the biased attention** (out_proj
    + LN/MLP residual — the head's true readout path; ``b = 0`` reproduces
    ``pooler_output`` exactly).

    This is deliberately the test-time approximation of *trained* key-side
    conditioning — run it as an ablation rung between MaskInversion and the
    conditioned head, not as a rival baseline. Like every allocation-side fix
    it cannot repair value-space miscalibration for non-dominant regions.

    Cost: one no-grad image forward (skipped entirely when ``capture`` carries
    the stashed trunk tokens); each iteration re-runs only the MAP-head
    softmax (tokens, q, k, v are constants), so there is no shared retained
    graph and no backbone autograd at all.

    Args:
        engine: a :class:`~maskinversion.legrad.SiglipLeGrad` (needs a MAP
            head; CLIP has no key-side pooling attention to bias).
        image: input image.
        masks: (R, H, W) float binary masks at any resolution.
        cfg: hyperparameters.
        capture: a :class:`~maskinversion.legrad.LeGradCapture` of the same
            image at the engine's resolution (e.g. the one MaskInversion
            already holds). Its stashed ``post_ln_tokens`` are exactly the
            head input this function needs, so passing it skips the
            re-preprocess and the second trunk forward. ``None`` (or a capture
            without stashed tokens) recomputes them.
    """
    head = getattr(engine.hf.vision_model, "head", None)
    if head is None:
        raise TypeError(
            "run_key_bias_pooling needs a MAP-head backbone (SigLIP/SigLIP2); "
            f"{type(engine).__name__} has none.")
    if masks.ndim != 3:
        raise ValueError(f"masks must be (R, H, W), got {tuple(masks.shape)}")
    num_masks = masks.shape[0]
    if (masks.reshape(num_masks, -1).sum(dim=-1) == 0).any():
        raise ValueError("empty mask in batch — key-bias pooling needs a nonempty target")

    device = engine.device
    if capture is not None and capture.post_ln_tokens is not None:
        tokens = capture.post_ln_tokens.to(device)
    else:
        pixel_values = engine.preprocess(image).to(device)
        with torch.no_grad():
            out = engine.hf.vision_model(pixel_values=pixel_values,
                                         interpolate_pos_encoding=True)
            # SigLIP's last_hidden_state is post-layernorm — the head's true input.
            tokens = out.last_hidden_state
    with torch.no_grad():
        _, _, v, logits = map_head_qkv(head, tokens)
    n_patches = logits.shape[-1]
    grid = engine.image_size // engine.patch_size
    logits = logits.expand(num_masks, -1, -1, -1)      # (R, h, 1, N), constant
    v = v.expand(num_masks, -1, -1, -1)                # (R, h, N, d_h), constant
    masks = masks.to(device).float()

    bias = torch.zeros(num_masks, n_patches, device=device, requires_grad=True)
    optimizer = torch.optim.AdamW([bias], lr=cfg.lr, weight_decay=0.0)
    dice_steps: list[torch.Tensor] = []
    for _ in range(cfg.iterations):
        probs = torch.softmax(logits + bias[:, None, None, :], dim=-1)
        attn = probs.mean(dim=1)[:, 0].view(num_masks, 1, grid, grid)
        attn = F.interpolate(_min_max(attn), size=masks.shape[-2:], mode="bilinear")[:, 0]
        dice = soft_dice_loss(attn, masks)
        loss = dice.mean()
        if cfg.bias_l2 != 0.0:
            loss = loss + cfg.bias_l2 * bias.pow(2).mean()
        dice_steps.append(dice.detach())
        optimizer.zero_grad()
        loss.backward()  # tiny per-iteration graph, nothing retained
        optimizer.step()
    # One CPU transfer for the whole trace instead of R x K .item() syncs.
    dice_trace = torch.stack(dice_steps).cpu().tolist() if dice_steps else []

    with torch.no_grad():
        probs = torch.softmax(logits + bias[:, None, None, :], dim=-1)
        pooled = map_head_readout(head, probs, v)
        attn = probs.mean(dim=1)[:, 0].view(num_masks, 1, grid, grid)
        attn = F.interpolate(_min_max(attn), size=masks.shape[-2:], mode="bilinear")[:, 0]

    hard = attn > 0.5
    target = masks > 0.5
    inter = (hard & target).reshape(num_masks, -1).sum(dim=-1).float()
    union = (hard | target).reshape(num_masks, -1).sum(dim=-1).float()

    return KeyBiasResult(
        embeddings=F.normalize(pooled, dim=-1),
        attn_maps=attn.detach(),
        dice_trace=dice_trace,
        final_iou=(inter / union.clamp(min=1)).tolist(),
    )
