"""LeGrad explainability maps on HuggingFace CLIP / SigLIP backbones.

Reimplements LeGrad (Bousselham et al., arXiv:2404.03214) for the HF model
stack this repo uses. The released implementation (``legrad_torch``, pip) is
OpenCLIP/timm-based and cannot wrap HF ``CLIPModel`` / ``SiglipModel``; this
module mirrors its two recipes exactly so the OpenCLIP package can serve as a
numerical oracle:

* **CLIP** (``compute_legrad_clip``): for each selected layer ``l``, the score
  target is ``normalize(proj(ln_post(mean over ALL tokens of layer-l output)))``
  and the gradient is taken w.r.t. that layer's **trunk self-attention
  probabilities**; ReLU -> mean over heads -> mean over queries -> drop CLS ->
  patch grid -> bilinear x patch_size -> accumulate over layers -> per-map
  min-max.
* **SigLIP** (``compute_legrad_siglip``): the trunk self-attention is *not*
  used. For each selected layer the **MAP attention-pooling head is re-applied
  to that layer's tokens** (without the final ``post_layernorm`` — mirroring
  the official code, which pools timm's pre-norm ``feat_post_mlp``) and the
  gradient is taken w.r.t. the MAP head's attention probabilities; ReLU ->
  mean over heads -> probe row -> patch grid -> accumulate -> optional
  empty-prompt background-sink correction -> min-max -> bilinear x patch_size.
  This is "Option B" of the SigLIP adaptation: the score is MAP-pooled, so the
  optimisation signal flows through the pooling head's attention.

Deliberate deviations from ``legrad_torch`` (documented for the oracle test):

1. **Batched score is the diagonal** ``sum_i cos(emb_i, target_i)`` — each
   mask embedding is paired with its own image copy. The official CLIP path
   does the same via a one-hot trick, but the official SigLIP path sums the
   full ``R x R`` similarity matrix, which mixes gradients across masks for
   ``R > 1`` (every map is then driven by the *sum* of all embeddings). The
   oracle test therefore compares SigLIP at ``R = 1``, where both agree.
2. The SigLIP **sink correction mask is computed once per capture** instead of
   once per optimisation step — it does not depend on the optimised embedding,
   so this is numerically identical and K times cheaper.
3. Higher-resolution inference uses HF ``interpolate_pos_encoding=True``
   (bicubic) instead of OpenCLIP's dynamic-size forward (also bicubic via
   timm); tiny numerical differences are possible.

The whole method runs under autograd with the backbone in ``eval()``:
never wrap calls into this module in ``torch.no_grad()``.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from PIL import Image

from models.clip import CLIP
from models.map_head import map_head_forward
from models.siglip2 import SigLIP2

__all__ = [
    "LeGradCapture",
    "ClipFastLayer",
    "ClipLeGrad",
    "SiglipLeGrad",
    "build_legrad",
    "preprocess_image",
]


def preprocess_image(
    image: Image.Image,
    image_size: int,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    """Resize (bicubic, square) + normalise, mirroring LeGrad's ``LePreprocess``.

    Bypasses the HF processor so arbitrary ``image_size`` (the paper uses 448)
    works uniformly across backbones.

    Returns:
        (1, 3, image_size, image_size) float tensor.
    """
    resized = image.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    x = torch.frombuffer(bytearray(resized.tobytes()), dtype=torch.uint8)
    x = x.view(image_size, image_size, 3).permute(2, 0, 1).float() / 255.0
    x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.unsqueeze(0)


def _min_max(maps: torch.Tensor) -> torch.Tensor:
    """Per-map min-max normalisation over spatial dims; input (R, 1, H, W)."""
    r, c = maps.shape[:2]
    lo = maps.reshape(r, c, -1).min(dim=-1, keepdim=True).values.unsqueeze(-1)
    hi = maps.reshape(r, c, -1).max(dim=-1, keepdim=True).values.unsqueeze(-1)
    return (maps - lo) / (hi - lo + 1e-12)


def _robust_norm(maps: torch.Tensor, quantile: float) -> torch.Tensor:
    """Quantile-clipped normalisation to [0, 1]; input (R, 1, H, W).

    Sink-denoising adaptation: min-max lets a single high-activation outlier
    (a residual background sink the LET cannot optimise away) pin the max and
    compress the real signal. Clipping at the ``quantile`` / ``1 - quantile``
    tails before scaling keeps the normalisation anchored to the bulk.
    """
    if not 0.5 < quantile < 1.0:
        raise ValueError(f"robust-norm quantile must be in (0.5, 1), got {quantile}")
    r, c = maps.shape[:2]
    flat = maps.reshape(r, c, -1)
    hi = flat.quantile(quantile, dim=-1, keepdim=True).unsqueeze(-1)
    lo = flat.quantile(1.0 - quantile, dim=-1, keepdim=True).unsqueeze(-1)
    return ((maps - lo) / (hi - lo + 1e-12)).clamp(0.0, 1.0)


def _layer_norm_stats(mod: torch.nn.LayerNorm,
                      x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(gamma, sigma, x_hat)`` of ``mod`` evaluated at ``x`` (last-dim norm).

    These are the only activation-dependent quantities a LayerNorm's VJP needs,
    so caching them once turns the VJP into a fixed linear operator.
    """
    mu = x.mean(dim=-1, keepdim=True)
    sigma = (x.var(dim=-1, unbiased=False, keepdim=True) + mod.eps).sqrt()
    return mod.weight.detach(), sigma, (x - mu) / sigma


def _layer_norm_vjp(g: torch.Tensor, gamma: torch.Tensor, sigma: torch.Tensor,
                    x_hat: torch.Tensor) -> torch.Tensor:
    """Transpose-Jacobian of a LayerNorm applied to cotangent ``g``.

    Exact (the ``eps`` inside ``sigma`` is already folded into ``x_hat``):
    ``dL/dx = (g' - mean(g') - x_hat * mean(g' * x_hat)) / sigma``  with
    ``g' = gamma * g``. Written as plain differentiable ops on purpose — the
    whole point of the fast path is that no ``autograd.grad`` runs per
    iteration.
    """
    gh = g * gamma
    return (gh - gh.mean(dim=-1, keepdim=True)
            - x_hat * (gh * x_hat).mean(dim=-1, keepdim=True)) / sigma


@dataclass
class ClipFastLayer:
    """Activation-independent constants of one CLIP block's ``d score/d probs``.

    MaskInversion §3.3: the LeGrad score is *linear* in the query embedding, so
    the Jacobian ``d target / d probs`` does not depend on the LET and can be
    hoisted out of the optimisation loop. Materialising that Jacobian is
    hopeless (``(D, h, N, N)`` — tens of GB for CLIP-L at 448), but it never has
    to be: with the values ``V`` held fixed the attention output is *linear* in
    the probabilities, so the Jacobian factors as a chain of small constant
    linear maps (this dataclass) that is applied to the LET per iteration.

    Every field is detached: applying the chain must not build a graph into the
    frozen backbone weights.
    """

    values: torch.Tensor
    """(h, N, d_h) attention values ``V`` of the block — constant given the
    block input, and the factor that turns a per-query cotangent into the
    per-(query, key) probability gradient."""

    n_heads: int
    head_dim: int
    n_tokens: int

    out_weight: torch.Tensor
    """(D_m, D_m) ``self_attn.out_proj.weight``."""
    fc1_weight: torch.Tensor
    """(d_ff, D_m) ``mlp.fc1.weight``."""
    fc2_weight: torch.Tensor
    """(D_m, d_ff) ``mlp.fc2.weight``."""
    proj_weight: torch.Tensor
    """(D, D_m) ``visual_projection.weight``."""

    act_grad: torch.Tensor
    """(1, N, d_ff) elementwise derivative of the MLP activation at its
    pre-activation — the only nonlinearity between the block input and the score
    target, and constant because the block input is."""

    ln2_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    """``layer_norm2`` stats at the post-attention residual (per token)."""
    post_ln_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    """``post_layernorm`` stats at the token-mean feature (one row)."""

    z_hat: torch.Tensor
    """(1, D) unit score target ``normalize(z)``."""
    z_norm: torch.Tensor
    """(1, 1) ``||z||`` — the L2-normalisation Jacobian's scale."""

    def grad_probs(self, emb: torch.Tensor) -> torch.Tensor:
        """``d (sum_r emb_r . target_r) / d probs`` for (R, D) unit embeddings.

        Reproduces ``autograd.grad(score, probs)`` exactly, but with first-order
        tensor ops only, so the Dice loss backpropagates to the LET through a
        plain (single) backward instead of a double backward.

        Returns:
            (R, h, N, N) gradient w.r.t. the block's attention probabilities.
        """
        # d score/d z: L2-normalisation Jacobian, linear in emb.
        c = (emb - self.z_hat * (emb * self.z_hat).sum(dim=-1, keepdim=True)) / self.z_norm
        g_mean = _layer_norm_vjp(c @ self.proj_weight, *self.post_ln_stats)
        # The score target is the mean over ALL tokens, so every token receives
        # the same cotangent — keep it rank-1 in the token axis and let it
        # broadcast (this is what makes the per-iteration cost one MLP pass).
        g_h2 = (g_mean / self.n_tokens).unsqueeze(1)                    # (R, 1, D_m)
        g_mlp = (g_h2 @ self.fc2_weight) * self.act_grad                # (R, N, d_ff)
        g_h1 = g_h2 + _layer_norm_vjp(g_mlp @ self.fc1_weight, *self.ln2_stats)
        # Residual: the attention output's cotangent is the block's, and the
        # per-head context's is that pulled back through out_proj.
        ctx = g_h1 @ self.out_weight                                    # (R, N, D_m)
        num_masks = ctx.shape[0]
        g_ctx = ctx.view(num_masks, self.n_tokens, self.n_heads,
                         self.head_dim).transpose(1, 2)                 # (R, h, N, d_h)
        # attn_out[q] = sum_k probs[h, q, k] V[h, k]  =>  contract over d_h.
        return torch.einsum("bhqd,hkd->bhqk", g_ctx, self.values)


@dataclass
class LeGradCapture:
    """Graph-linked tensors from one image forward (batch dim = num masks R).

    Keep this object alive for the whole optimisation: every
    ``explainability_map`` call backpropagates through the graph it holds
    (with ``retain_graph``), so the forward runs once per image.
    """

    global_embedding: torch.Tensor
    """(R, D) projected global embedding via the model's true pooling path,
    detached — the LET init and the alpha-regulariser target."""

    layer_targets: list[torch.Tensor]
    """Per selected layer: (R, D) normalised score target (graph-linked)."""

    attn_probs: list[torch.Tensor]
    """Per selected layer: attention-probability tensor to differentiate.
    CLIP: trunk self-attn (R, h, N, N). SigLIP: MAP-head probs (R, h, 1, N)."""

    grid: tuple[int, int]
    """Patch-grid (rows, cols) of the forwarded resolution."""

    sink_zero_mask: torch.Tensor | None = field(default=None)
    """(R, 1, gh, gw) bool — SigLIP empty-prompt sink patches to zero out."""

    post_ln_tokens: torch.Tensor | None = field(default=None)
    """(1, N, D) detached post-layernorm trunk tokens (``last_hidden_state``)
    from the capture forward — SigLIP only. Lets
    :func:`maskinversion.inversion.run_key_bias_pooling` reuse the capture's
    image forward instead of re-preprocessing and re-forwarding the trunk."""

    block_inputs: list[torch.Tensor] | None = field(default=None)
    """Per selected layer: (1, N, D_m) detached hidden states *entering* that
    block — CLIP only. The §3.3 fast path linearises each block around its own
    input, and these tensors are already alive in the retained graph, so
    stashing them costs nothing."""


class _LeGradBase:
    """Shared plumbing; subclasses implement ``capture`` + ``explainability_map``."""

    #: number of non-patch prefix tokens in the trunk sequence (CLIP: CLS at 0)
    n_prefix = 0

    def __init__(self, hf_model, image_mean, image_std, layer_index: int = -1,
                 image_size: int = 448):
        """
        Args:
            hf_model: HF ``CLIPModel`` / ``SiglipModel`` (the wrapper's ``.model``).
            image_mean / image_std: processor normalisation (3 floats each).
            layer_index: first trunk layer whose attention contributes, counted
                as in the official code (``-1`` = last layer only — the
                MaskInversion default; ``-2`` = last two — the LeGrad default).
            image_size: square inference resolution; positional embeddings are
                bicubic-interpolated (the paper runs 448 on a 224 backbone).
        """
        self.hf = hf_model
        self.image_mean = list(image_mean)
        self.image_std = list(image_std)
        self.image_size = image_size
        vision_cfg = hf_model.config.vision_config
        self.patch_size = vision_cfg.patch_size
        num_layers = vision_cfg.num_hidden_layers
        start = layer_index if layer_index >= 0 else num_layers + layer_index
        if not 0 <= start < num_layers:
            raise ValueError(
                f"layer_index {layer_index} out of range for {num_layers} layers"
            )
        self.selected_layers = list(range(start, num_layers))

    # ------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        """Where the backbone currently lives (models may move after init)."""
        return next(self.hf.parameters()).device

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """PIL -> (1, 3, S, S) normalised tensor at the engine's resolution."""
        return preprocess_image(image, self.image_size, self.image_mean, self.image_std)

    def _grid(self) -> tuple[int, int]:
        g = self.image_size // self.patch_size
        return (g, g)

    def _hooked_forward(
        self, pixel_values: torch.Tensor, need_attn: bool
    ) -> tuple[object, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        """Forward the inner vision transformer, capturing per-layer tensors.

        ``CLIPModel.vision_model`` / ``SiglipModel.vision_model`` are the bare
        inner transformers — TF5's ``output_hidden_states`` /
        ``output_attentions`` recording lives on the ``*VisionModel`` wrapper
        classes, which these models do not expose. Temporary forward hooks on
        the selected encoder layers capture the block outputs (graph-linked)
        and, when ``need_attn``, each block's self-attention probabilities
        (the second element of the attention module's output — only
        materialised under eager attention).

        Returns:
            (model output, {layer: block output}, {layer: attn probs}).
        """
        vm = self.hf.vision_model
        feats: dict[int, torch.Tensor] = {}
        attns: dict[int, torch.Tensor] = {}
        handles = []

        def _feat_hook(layer):
            def hook(_module, _inputs, output):
                feats[layer] = output[0] if isinstance(output, tuple) else output
            return hook

        def _attn_hook(layer):
            def hook(_module, _inputs, output):
                attns[layer] = output[1]
            return hook

        for layer in self.selected_layers:
            block = vm.encoder.layers[layer]
            handles.append(block.register_forward_hook(_feat_hook(layer)))
            if need_attn:
                handles.append(block.self_attn.register_forward_hook(_attn_hook(layer)))
        try:
            out = vm(pixel_values=pixel_values, interpolate_pos_encoding=True)
        finally:
            for handle in handles:
                handle.remove()
        if need_attn:
            missing = [layer for layer in self.selected_layers if attns.get(layer) is None]
            if missing:
                raise RuntimeError(
                    f"No attention probabilities captured for layers {missing} — "
                    "the backbone is not running eager attention "
                    "(SDPA/flash kernels never materialise the probs)."
                )
        return out, feats, attns

    def capture(self, pixel_values: torch.Tensor, num_masks: int) -> LeGradCapture:
        raise NotImplementedError

    def explainability_map(self, cap: LeGradCapture, embeddings: torch.Tensor,
                           robust_quantile: float | None = None,
                           create_graph: bool = True) -> torch.Tensor:
        """Differentiable LeGrad map for a batch of query embeddings.

        Args:
            cap: capture from :meth:`capture` (batch R must match).
            embeddings: (R, D) query embeddings — text embeddings for plain
                LeGrad, the (normalised) LETs during MaskInversion. Gradients
                flow back into ``embeddings``.
            robust_quantile: quantile-clipped normalisation instead of the
                official min-max (sink denoising, see :func:`_robust_norm`);
                ``None`` = official recipe.
            create_graph: keep the default for the LET optimisation (the Dice
                loss backpropagates *through* this map, a double backward);
                pass ``False`` for a read-only map — same values, no
                second-order graph.

        Returns:
            (R, 1, S, S) maps in [0, 1] at the forwarded image resolution.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # MaskInversion §3.3 gradient decomposition (opt-in fast path)
    # ------------------------------------------------------------------
    def build_fast_decomposition(self, cap: LeGradCapture) -> list[ClipFastLayer]:
        """Hoist the LET-independent Jacobian factors out of the loop.

        Only implemented where the recipe's score target is a *linear* readout
        of one block's output (CLIP's trunk self-attention). Fail loudly rather
        than falling back: a silent fallback would hide the fact that the run
        did not get the speed-up it asked for.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no §3.3 gradient decomposition — only "
            "ClipLeGrad implements the fast path. Run with "
            "MaskInversionConfig(fast_decomposition=False)."
        )

    def explainability_map_fast(self, cap: LeGradCapture,
                                fast: list[ClipFastLayer],
                                embeddings: torch.Tensor,
                                robust_quantile: float | None = None) -> torch.Tensor:
        """:meth:`explainability_map` via :meth:`build_fast_decomposition`."""
        raise NotImplementedError(
            f"{type(self).__name__} has no §3.3 gradient decomposition — only "
            "ClipLeGrad implements the fast path. Run with "
            "MaskInversionConfig(fast_decomposition=False)."
        )


class ClipLeGrad(_LeGradBase):
    """LeGrad on HF ``CLIPModel`` — trunk self-attention recipe.

    Eager attention is mandatory during :meth:`capture` (SDPA/flash kernels
    never materialise the attention probabilities, so there is no tensor to
    differentiate); it is scoped to the capture and the model's previous
    implementation is restored afterwards, so a shared wrapper keeps its fast
    kernels for every other consumer.
    """

    n_prefix = 1

    @classmethod
    def from_wrapper(cls, vlm: CLIP, **kwargs) -> "ClipLeGrad":
        proc = vlm.processor.image_processor
        return cls(vlm.model, proc.image_mean, proc.image_std, **kwargs)

    def capture(self, pixel_values: torch.Tensor, num_masks: int) -> LeGradCapture:
        """One no-grad trunk forward, then a grad-enabled re-run of only the
        selected blocks at batch R.

        The gradient targets are the selected layers' self-attention probs and
        the score targets are functions of those same layers' outputs, so the
        trunk below the first selected layer is never differentiated. Running
        it once at batch 1 under ``no_grad`` and expanding the first selected
        block's input to R gives the same numbers as R identical grad-enabled
        trunk forwards, without holding the full trunk graph.
        """
        if pixel_values.shape[0] != 1:
            raise ValueError(
                f"capture expects a single image (1, 3, S, S); got batch "
                f"{pixel_values.shape[0]} — the mask batch is num_masks."
            )
        px = pixel_values.to(self.device)
        vm = self.hf.vision_model
        prev_attn = self.hf.config._attn_implementation
        self.hf.set_attn_implementation("eager")
        try:
            # 1) Full trunk once, no grad: the true global path and the hidden
            #    states entering the first selected block.
            block_input: dict[str, torch.Tensor] = {}

            def _capture_input(_module, args, kwargs):
                block_input["x"] = args[0] if args else kwargs["hidden_states"]

            handle = vm.encoder.layers[self.selected_layers[0]].register_forward_pre_hook(
                _capture_input, with_kwargs=True
            )
            try:
                with torch.no_grad():
                    out = vm(pixel_values=px, interpolate_pos_encoding=True)
                    # True global path: proj(post_layernorm(CLS)) == get_image_features.
                    global_emb = self.hf.visual_projection(out.pooler_output)
            finally:
                handle.remove()

            # 2) Re-run the selected blocks with grad, batched to R masks.
            hidden = block_input["x"].detach().expand(num_masks, -1, -1)
            feats: dict[int, torch.Tensor] = {}
            attns: dict[int, torch.Tensor] = {}
            block_inputs: list[torch.Tensor] = []
            for layer in self.selected_layers:
                block = vm.encoder.layers[layer]
                # Row 0 only: every row is the same expanded image (see above),
                # and the §3.3 linearisation is therefore R-independent.
                block_inputs.append(hidden[:1].detach())
                attn_handle = block.self_attn.register_forward_hook(
                    lambda _m, _i, output, layer=layer: attns.__setitem__(layer, output[1])
                )
                try:
                    hidden = block(hidden, None)
                finally:
                    attn_handle.remove()
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
                feats[layer] = hidden
            missing = [layer for layer in self.selected_layers if attns.get(layer) is None]
            if missing:
                raise RuntimeError(
                    f"No attention probabilities captured for layers {missing} — "
                    "the backbone is not running eager attention "
                    "(SDPA/flash kernels never materialise the probs)."
                )

            layer_targets = []
            for layer in self.selected_layers:
                # Official recipe per layer: proj(ln_post(mean over ALL tokens,
                # CLS included)) of the block output.
                z = self.hf.visual_projection(vm.post_layernorm(feats[layer].mean(dim=1)))
                layer_targets.append(F.normalize(z, dim=-1))
        finally:
            self.hf.set_attn_implementation(prev_attn)
        return LeGradCapture(
            global_embedding=global_emb.expand(num_masks, -1),
            layer_targets=layer_targets,
            attn_probs=[attns[layer] for layer in self.selected_layers],
            grid=self._grid(),
            block_inputs=block_inputs,
        )

    def _relevance(self, grad: torch.Tensor) -> torch.Tensor:
        """(R, h, N, N) probability gradient -> (R, N - n_prefix) patch relevance.

        ReLU -> mean heads -> mean queries -> drop CLS from the key axis. The
        ReLU is elementwise on the full (head, query, key) tensor *before* the
        means, so neither axis can be reduced early.
        """
        return grad.clamp(min=0).mean(dim=1).mean(dim=1)[:, self.n_prefix:]

    def _assemble(self, cap: LeGradCapture, relevances: list[torch.Tensor],
                  robust_quantile: float | None) -> torch.Tensor:
        """Per-layer patch relevances -> accumulated, normalised image-size map."""
        accum = None
        for rel in relevances:
            emap = rel.view(rel.shape[0], 1, *cap.grid)
            emap = F.interpolate(emap, scale_factor=self.patch_size, mode="bilinear")
            accum = emap if accum is None else accum + emap
        if robust_quantile is not None:
            return _robust_norm(accum, robust_quantile)
        return _min_max(accum)

    def explainability_map(self, cap: LeGradCapture, embeddings: torch.Tensor,
                           robust_quantile: float | None = None,
                           create_graph: bool = True) -> torch.Tensor:
        emb = F.normalize(embeddings, dim=-1)
        relevances = []
        for target, probs in zip(cap.layer_targets, cap.attn_probs):
            score = (emb * target).sum()  # diagonal: mask i vs its image copy i
            grad = torch.autograd.grad(score, probs, create_graph=create_graph,
                                       retain_graph=True)[0]
            relevances.append(self._relevance(grad))
        return self._assemble(cap, relevances, robust_quantile)

    # ------------------------------------------------------------------
    # MaskInversion §3.3 gradient decomposition
    # ------------------------------------------------------------------
    def build_fast_decomposition(self, cap: LeGradCapture) -> list[ClipFastLayer]:
        """Linearise each selected block around its (constant) input.

        Runs once per capture and is independent of R and of the LET, which is
        why the amortised win grows with the number of masks — exactly the
        regime the paper reports (their Table 5: the decomposition only beats
        the vanilla loop above ~5 masks per image).

        The block is re-derived from its stashed input rather than read off the
        autograd graph, so the reconstruction is checked against the capture's
        own score target: an HF block restructure would show up here as an O(1)
        mismatch instead of as silently wrong maps.
        """
        if cap.block_inputs is None:
            raise ValueError(
                "capture carries no block_inputs — it was not produced by "
                "ClipLeGrad.capture(); rebuild the capture with this engine.")
        vm = self.hf.vision_model
        fast: list[ClipFastLayer] = []
        for i, layer in enumerate(self.selected_layers):
            block = vm.encoder.layers[layer]
            attn = block.self_attn
            x = cap.block_inputs[i]
            n_tokens = x.shape[1]
            probs = cap.attn_probs[i][:1].detach()
            with torch.no_grad():
                values = attn.v_proj(block.layer_norm1(x)).view(
                    1, n_tokens, attn.num_heads, attn.head_dim).transpose(1, 2)
                ctx = torch.matmul(probs, values)
                h1 = x + attn.out_proj(
                    ctx.transpose(1, 2).reshape(1, n_tokens, -1))
                ln2_stats = _layer_norm_stats(block.layer_norm2, h1)
                pre_act = block.mlp.fc1(block.layer_norm2(h1))
                h2 = h1 + block.mlp.fc2(block.mlp.activation_fn(pre_act))
                mean_feat = h2.mean(dim=1)
                post_ln_stats = _layer_norm_stats(vm.post_layernorm, mean_feat)
                z = self.hf.visual_projection(vm.post_layernorm(mean_feat))
            # The activation is elementwise, so grad-of-sum *is* its derivative.
            pre = pre_act.detach().requires_grad_(True)
            act_grad = torch.autograd.grad(
                block.mlp.activation_fn(pre).sum(), pre)[0].detach()

            z_norm = z.norm(dim=-1, keepdim=True)
            z_hat = z / z_norm
            # Structure check, not a precision check: a wrong block model gives
            # an O(1) drift, while half precision legitimately gives ~1e-2.
            tol = 1e-4 if z.dtype in (torch.float32, torch.float64) else 5e-2
            drift = (cap.layer_targets[i].detach() - z_hat).abs().max().item()
            if drift > tol:
                raise RuntimeError(
                    f"§3.3 linearisation of encoder layer {layer} disagrees with "
                    f"the capture's score target (max |diff| {drift:.2e} > {tol:.0e}). "
                    "Either the HF block structure changed (pre-norm residual + "
                    "MLP assumed) or the capture batch is not one expanded image.")
            fast.append(ClipFastLayer(
                values=values[0],
                n_heads=attn.num_heads,
                head_dim=attn.head_dim,
                n_tokens=n_tokens,
                out_weight=attn.out_proj.weight.detach(),
                fc1_weight=block.mlp.fc1.weight.detach(),
                fc2_weight=block.mlp.fc2.weight.detach(),
                proj_weight=self.hf.visual_projection.weight.detach(),
                act_grad=act_grad,
                ln2_stats=ln2_stats,
                post_ln_stats=post_ln_stats,
                z_hat=z_hat,
                z_norm=z_norm,
            ))
        return fast

    def explainability_map_fast(self, cap: LeGradCapture,
                                fast: list[ClipFastLayer],
                                embeddings: torch.Tensor,
                                robust_quantile: float | None = None) -> torch.Tensor:
        """Same map as :meth:`explainability_map`, without any inner backward.

        Mathematically identical (the decomposition is exact); differences from
        the vanilla path are float reassociation only.
        """
        if len(fast) != len(cap.layer_targets):
            raise ValueError(
                f"fast decomposition has {len(fast)} layers but the capture has "
                f"{len(cap.layer_targets)} — they must come from the same capture.")
        emb = F.normalize(embeddings, dim=-1)
        relevances = [self._relevance(layer.grad_probs(emb)) for layer in fast]
        return self._assemble(cap, relevances, robust_quantile)


class SiglipLeGrad(_LeGradBase):
    """LeGrad on HF ``SiglipModel`` — MAP-head attention recipe (Option B).

    The score is MAP-pooled per layer, so the gradient flows through the
    pooling head's probe->patch attention only; the trunk needs no eager
    attention and no ``output_attentions``.

    ``empty_embedding`` enables the official background-sink correction: the
    LeGrad paper reports SigLIP maps carry high input-invariant background
    activations; patches whose "empty prompt" map exceeds
    ``sink_threshold`` are zeroed.
    """

    n_prefix = 0

    def __init__(self, hf_model, image_mean, image_std, layer_index: int = -1,
                 image_size: int = 448, empty_embedding: torch.Tensor | None = None,
                 sink_threshold: float = 0.8):
        super().__init__(hf_model, image_mean, image_std, layer_index, image_size)
        self.empty_embedding = empty_embedding
        self.sink_threshold = sink_threshold

    @classmethod
    def from_wrapper(cls, vlm: SigLIP2, apply_sink_correction: bool = True,
                     **kwargs) -> "SiglipLeGrad":
        """Build from a :class:`models.siglip2.SigLIP2` wrapper.

        ``apply_sink_correction`` computes the empty-prompt embedding through
        the wrapper's text tower (lowercased by ``encode_text``), matching the
        official implementation's ``'a photo of a'`` query.
        """
        proc = vlm.processor.image_processor
        empty = vlm.encode_text("a photo of a") if apply_sink_correction else None
        return cls(vlm.model, proc.image_mean, proc.image_std,
                   empty_embedding=empty, **kwargs)

    def capture(self, pixel_values: torch.Tensor, num_masks: int) -> LeGradCapture:
        """One no-grad trunk forward; the MAP head is re-applied with grad.

        The gradient targets live inside the re-applied MAP head — the trunk
        features only ever enter it as constants — so the trunk graph is never
        differentiated. Run the trunk once at batch 1 under ``no_grad``,
        detach, and expand to R where region-batched tensors are needed: same
        numbers as R identical grad-enabled trunk forwards, head-only graph.
        """
        if pixel_values.shape[0] != 1:
            raise ValueError(
                f"capture expects a single image (1, 3, S, S); got batch "
                f"{pixel_values.shape[0]} — the mask batch is num_masks."
            )
        px = pixel_values.to(self.device)
        vm = self.hf.vision_model
        with torch.no_grad():
            out, feats, _ = self._hooked_forward(px, need_attn=False)
        global_emb = out.pooler_output.detach()
        post_ln = out.last_hidden_state.detach()

        def _head_capture(n: int) -> LeGradCapture:
            layer_targets, attn_probs = [], []
            for layer in self.selected_layers:
                # Official recipe pools the *pre-norm* block output (timm
                # ``feat_post_mlp``); post_layernorm is deliberately not applied.
                tokens = feats[layer].detach().expand(n, -1, -1)
                pooled, probs = map_head_forward(vm.head, tokens)
                layer_targets.append(F.normalize(pooled, dim=-1))
                attn_probs.append(probs)
            return LeGradCapture(
                global_embedding=global_emb.expand(n, -1),
                layer_targets=layer_targets,
                attn_probs=attn_probs,
                grid=self._grid(),
                post_ln_tokens=post_ln,
            )

        cap = _head_capture(num_masks)
        if self.empty_embedding is not None:
            empty = self.empty_embedding.to(px.device).view(1, -1)
            # The sink map is embedding-independent w.r.t. the optimisation, so
            # compute it once per capture (official code redoes it every step),
            # at R=1 and without the double-backward graph — it is detached
            # right after. The mask is expanded (a view) so downstream
            # consumers still see the (R, 1, gh, gw) shape.
            sink_cap = cap if num_masks == 1 else _head_capture(1)
            sink = _min_max(self._grid_maps(sink_cap, empty, create_graph=False)).detach()
            cap.sink_zero_mask = (sink > self.sink_threshold).expand(num_masks, -1, -1, -1)
        return cap

    def _grid_maps(self, cap: LeGradCapture, embeddings: torch.Tensor,
                   create_graph: bool = True) -> torch.Tensor:
        """Accumulated ReLU-grad maps at patch-grid resolution, (R, 1, gh, gw)."""
        emb = F.normalize(embeddings, dim=-1)
        num_masks = emb.shape[0]
        accum = None
        for target, probs in zip(cap.layer_targets, cap.attn_probs):
            score = (emb * target).sum()  # diagonal (official sums the full RxR)
            grad = torch.autograd.grad(score, probs, create_graph=create_graph,
                                       retain_graph=True)[0]
            rel = grad.clamp(min=0).mean(dim=1)[:, 0]  # mean heads, probe row
            emap = rel.view(num_masks, 1, *cap.grid)
            accum = emap if accum is None else accum + emap
        return accum

    def explainability_map(self, cap: LeGradCapture, embeddings: torch.Tensor,
                           robust_quantile: float | None = None,
                           create_graph: bool = True) -> torch.Tensor:
        accum = self._grid_maps(cap, embeddings, create_graph=create_graph)
        if cap.sink_zero_mask is not None:
            # Zeroing before normalisation also un-pins the max from sink
            # tokens — the normalisation statistics only see non-sink mass.
            accum = accum.masked_fill(cap.sink_zero_mask, 0.0)
        accum = (_robust_norm(accum, robust_quantile) if robust_quantile is not None
                 else _min_max(accum))
        return F.interpolate(accum, scale_factor=self.patch_size, mode="bilinear")


def build_legrad(vlm, **kwargs):
    """Engine for a BaseVLM wrapper: :class:`CLIP` or :class:`SigLIP2` (v1/v2)."""
    if isinstance(vlm, CLIP):
        return ClipLeGrad.from_wrapper(vlm, **kwargs)
    if isinstance(vlm, SigLIP2):
        return SiglipLeGrad.from_wrapper(vlm, **kwargs)
    raise TypeError(f"No LeGrad recipe for wrapper type {type(vlm).__name__}")
