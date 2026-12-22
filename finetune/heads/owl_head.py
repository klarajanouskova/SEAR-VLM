"""OWL-style dense detection heads over ViT patch tokens.

These are the small, fully-trained heads stacked on top of a frozen/LoRA'd
SigLIP2 vision tower to turn its dense patch tokens into open-vocabulary
detections, in the spirit of OWL-ViT / OWLv2:

- :class:`BoxHead` — a per-token 3-layer MLP predicting a box
  ``(cx, cy, w, h)`` in image-normalised ``[0, 1]`` coordinates. Following
  OWL-ViT, each token's raw prediction is added to a **per-patch box bias**
  (the inverse-sigmoid of that patch's grid-cell centre + a patch-sized default
  extent) before the final sigmoid, so every token starts with a prior box
  anchored at its own location and only has to learn a residual.
- :class:`ObjectnessHead` — a per-token MLP predicting one objectness logit
  (used both to rank predictions at inference and as the matching cost for the
  region-pool variant, where per-token class scores are not available before
  Hungarian matching).
- :class:`TokenClassProjection` — projects each patch token into the
  text-comparable embedding space for the *per-token* semantic variant. The
  *region-pool* variant does not use this; its semantic feature is the
  attention-pooled box region (already text-comparable), produced by the
  backbone adapter.

The heads are backbone-agnostic: construct them with ``embed_dim`` (the
text-comparable dim) and ``grid_size`` (patches per side). They own no
backbone weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    """A small multi-layer perceptron with GELU activations (DETR/OWL style)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"_MLP needs num_layers >= 1, got {num_layers}")
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.gelu(x)
        return x


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Numerically-stable logit (inverse of ``sigmoid``)."""
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


def compute_box_bias(grid_size: int, *, device=None, dtype=None) -> torch.Tensor:
    """Per-patch prior box bias in logit space, shape ``(P, 4)``.

    For a ``grid_size × grid_size`` token grid (row-major, matching SigLIP2's
    flattened patch order), each patch ``p`` gets a prior box centred on its
    grid cell with a patch-sized default extent ``1/grid_size``:

        bias[p] = [ logit(cx_p), logit(cy_p), logit(1/G), logit(1/G) ]

    where ``(cx_p, cy_p)`` is the normalised centre of patch ``p``. Added to the
    box head's raw output before the final sigmoid (see :class:`BoxHead`).
    """
    g = grid_size
    # Normalised cell centres; row index -> y (cy), col index -> x (cx).
    coords = (torch.arange(g, device=device, dtype=torch.float32) + 0.5) / g
    cy = coords.view(g, 1).expand(g, g).reshape(-1)   # (P,)
    cx = coords.view(1, g).expand(g, g).reshape(-1)   # (P,)
    centres = torch.stack([cx, cy], dim=-1)           # (P, 2)
    size = torch.full((g * g, 2), 1.0 / g, device=device, dtype=torch.float32)
    bias = torch.cat([_inverse_sigmoid(centres), _inverse_sigmoid(size)], dim=-1)
    if dtype is not None:
        bias = bias.to(dtype)
    return bias  # (P, 4)


class BoxHead(nn.Module):
    """Per-token box-regression head → ``(cx, cy, w, h)`` in ``[0, 1]``."""

    def __init__(self, embed_dim: int, grid_size: int, *, num_layers: int = 3):
        super().__init__()
        self.grid_size = grid_size
        self.mlp = _MLP(embed_dim, embed_dim, 4, num_layers)
        # Per-patch prior, registered as a buffer so it follows .to(device/dtype)
        # and is restored on load. Recomputed here once for the fixed grid.
        self.register_buffer("box_bias", compute_box_bias(grid_size), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens`` ``(B, P, D)`` -> boxes ``(B, P, 4)`` cxcywh in ``[0, 1]``."""
        raw = self.mlp(tokens)                          # (B, P, 4)
        bias = self.box_bias.to(raw.dtype)              # (P, 4)
        return torch.sigmoid(raw + bias)


class ObjectnessHead(nn.Module):
    """Per-token objectness head → one logit per token."""

    def __init__(self, embed_dim: int, *, num_layers: int = 2):
        super().__init__()
        self.mlp = _MLP(embed_dim, embed_dim, 1, num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens`` ``(B, P, D)`` -> objectness logits ``(B, P)``."""
        return self.mlp(tokens).squeeze(-1)


class TokenClassProjection(nn.Module):
    """Project each patch token into the text-comparable embedding space.

    Used only by the *per-token* semantic variant. A residual 2-layer MLP keeps
    the projection close to the identity at init (SigLIP2's hidden dim already
    equals the text-comparable dim), so early training stays near the
    pretrained alignment. The output is **not** L2-normalised — callers
    normalise before computing similarities.
    """

    def __init__(self, embed_dim: int, *, num_layers: int = 2):
        super().__init__()
        self.mlp = _MLP(embed_dim, embed_dim, embed_dim, num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.mlp(tokens)


class OwlDetectionHead(nn.Module):
    """Bundle of the dense detection heads, owned by the OWL task.

    Args:
        embed_dim: Text-comparable embedding dim (SigLIP2 hidden size).
        grid_size: Patches per side of the square token grid.
        semantic_variant: ``"per_token"`` builds the per-token class
            projection; ``"region_pool"`` omits it (the semantic feature comes
            from the backbone's attention pooling instead).
    """

    VARIANTS = ("per_token", "region_pool")

    def __init__(self, embed_dim: int, grid_size: int, *, semantic_variant: str):
        super().__init__()
        if semantic_variant not in self.VARIANTS:
            raise ValueError(
                f"semantic_variant={semantic_variant!r} invalid; "
                f"choose one of {self.VARIANTS}."
            )
        self.semantic_variant = semantic_variant
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.box_head = BoxHead(embed_dim, grid_size)
        self.objectness_head = ObjectnessHead(embed_dim)
        self.class_proj = (
            TokenClassProjection(embed_dim) if semantic_variant == "per_token" else None
        )

    def forward(self, tokens: torch.Tensor) -> dict:
        """Run the geometry heads (and per-token class proj when applicable).

        Returns a dict with:
            ``pred_boxes``  ``(B, P, 4)`` cxcywh in ``[0, 1]``,
            ``objectness``  ``(B, P)`` logits,
            ``token_embed`` ``(B, P, D)`` un-normalised per-token semantic
                            features (only for the per-token variant; ``None``
                            otherwise).
        """
        out = {
            "pred_boxes": self.box_head(tokens),
            "objectness": self.objectness_head(tokens),
            "token_embed": None,
        }
        if self.class_proj is not None:
            out["token_embed"] = self.class_proj(tokens)
        return out
