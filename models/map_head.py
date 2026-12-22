"""SigLIP MAP-head anatomy — the single home of the Q/K/V in-projection split.

``SiglipMultiheadAttentionPoolingHead`` wraps ``nn.MultiheadAttention``, which
packs the query/key/value projections into one ``in_proj_weight`` ``(3D, D)`` /
``in_proj_bias`` ``(3D,)``. Every consumer of the head in this repo needs that
split, so it lives here once:

* :func:`split_in_proj` — the raw weight-level split (views, dtype preserved).
* :class:`MAPHeadParams` / :func:`unpack_head` / :func:`params_from_state_dict`
  — a detached float32 parameter bundle for analysis,
  buildable from a live module or from a
  ``pool_head.pt`` sidecar state dict.
* :func:`map_head_qkv` / :func:`map_head_readout` / :func:`map_head_forward` —
  the head's forward inlined with an explicit softmax, in the model's own
  dtype and graph-linked, for autograd on the attention probabilities
  (``maskinversion.legrad`` / ``maskinversion.inversion``).

The float32 analysis path and the model-dtype autograd path are deliberately
kept separate (the latter is pinned by ``tests/test_maskinversion_core.py``) and
their numerics must not be merged.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "MAPHeadParams",
    "split_in_proj",
    "unpack_head",
    "params_from_state_dict",
    "map_head_qkv",
    "map_head_readout",
    "map_head_forward",
]


def split_in_proj(
    weight: Tensor, bias: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Split a packed ``nn.MultiheadAttention`` in-projection into Q/K/V.

    Args:
        weight: ``in_proj_weight`` of shape ``(3D, D)``.
        bias: ``in_proj_bias`` of shape ``(3D,)``.

    Returns:
        ``(w_q, b_q, w_k, b_k, w_v, b_v)`` as **views** of the inputs — dtype,
        device and autograd linkage are preserved.
    """
    dim = weight.shape[1]
    return (
        weight[:dim], bias[:dim],
        weight[dim: 2 * dim], bias[dim: 2 * dim],
        weight[2 * dim:], bias[2 * dim:],
    )


@dataclass(frozen=True)
class MAPHeadParams:
    """The MAP head's attention weights, split out of ``nn.MultiheadAttention``.

    Detached float32 copies — the analysis-side view of the head (softmax
    entropies and norm decompositions are not worth measuring in bf16). Build
    from a live module via :func:`unpack_head` or from a ``pool_head.pt``
    sidecar via :func:`params_from_state_dict`.
    """

    probe: Tensor      # (D,)   the learned query parameter
    w_q: Tensor        # (D, D)
    b_q: Tensor        # (D,)
    w_k: Tensor        # (D, D)
    b_k: Tensor        # (D,)
    w_v: Tensor        # (D, D)
    b_v: Tensor        # (D,)
    num_heads: int
    dim: int

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    def query(self, probe: Tensor | None = None) -> Tensor:
        """The effective query ``q = W_q p + b_q``, shaped ``(H, d_head)``.

        ``probe=None`` uses the head's own learned probe. This is the vector the
        softmax actually sees — the probe parameter is only *one addend* of it.
        """
        p = self.probe if probe is None else probe
        q = F.linear(p.to(self.w_q.device, self.w_q.dtype), self.w_q, self.b_q)
        return q.view(self.num_heads, self.head_dim)


def unpack_head(head: torch.nn.Module) -> MAPHeadParams:
    """Split ``SiglipMultiheadAttentionPoolingHead``'s packed in-projection."""
    attn = head.attention
    dim = attn.embed_dim
    w = attn.in_proj_weight.detach().float()
    b = attn.in_proj_bias.detach().float()
    w_q, b_q, w_k, b_k, w_v, b_v = split_in_proj(w, b)
    return MAPHeadParams(
        probe=head.probe.detach().float().reshape(-1),
        w_q=w_q, b_q=b_q,
        w_k=w_k, b_k=b_k,
        w_v=w_v, b_v=b_v,
        num_heads=attn.num_heads,
        dim=dim,
    )


def params_from_state_dict(state: dict, num_heads: int) -> MAPHeadParams:
    """Rebuild :class:`MAPHeadParams` from a ``pool_head.pt`` sidecar.

    The sidecar is the head's own ``state_dict``, so the Q/K/V split is the one
    :func:`unpack_head` does on a live module — but there is no module here to
    read ``num_heads`` off. That is a property of the architecture, not of the
    checkpoint, so it must come from a reference backbone.
    """
    weight = state["attention.in_proj_weight"].float()
    bias = state["attention.in_proj_bias"].float()
    dim = state["probe"].shape[-1]
    w_q, b_q, w_k, b_k, w_v, b_v = split_in_proj(weight, bias)
    return MAPHeadParams(
        probe=state["probe"].float().reshape(-1),
        w_q=w_q, b_q=b_q,
        w_k=w_k, b_k=b_k,
        w_v=w_v, b_v=b_v,
        num_heads=num_heads,
        dim=dim,
    )


# ---------------------------------------------------------------------------
# Graph-linked forward (model dtype) — the autograd path used by LeGrad /
# MaskInversion. Numerically identical to ``head(tokens)`` (parity-tested).
# ---------------------------------------------------------------------------

def map_head_qkv(head, tokens: Tensor):
    """Project tokens through the MAP head's probe/key/value projections.

    Returns ``(q, k, v)`` shaped ``(B, h, {1, N, N}, d_h)`` plus the attention
    logits ``q @ k^T / sqrt(d_h)`` of shape ``(B, h, 1, N)``.
    """
    bsz, n, d = tokens.shape
    n_heads = head.attention.num_heads
    head_dim = d // n_heads

    probe = head.probe.expand(bsz, -1, -1)
    w_q, b_q, w_k, b_k, w_v, b_v = split_in_proj(
        head.attention.in_proj_weight, head.attention.in_proj_bias
    )
    q = F.linear(probe, w_q, b_q)
    k = F.linear(tokens, w_k, b_k)
    v = F.linear(tokens, w_v, b_v)
    q = q.view(bsz, 1, n_heads, head_dim).transpose(1, 2)
    k = k.view(bsz, n, n_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, n, n_heads, head_dim).transpose(1, 2)
    logits = q @ k.transpose(-1, -2) / head_dim**0.5
    return q, k, v, logits


def map_head_readout(head, probs: Tensor, v: Tensor) -> Tensor:
    """Finish the MAP head from attention probs: value mix -> out_proj -> LN/MLP."""
    bsz, _, _, _ = probs.shape
    d = head.attention.embed_dim
    attn_out = (probs @ v).transpose(1, 2).reshape(bsz, 1, d)
    attn_out = head.attention.out_proj(attn_out)
    return (attn_out + head.mlp(head.layernorm(attn_out)))[:, 0]


def map_head_forward(head, tokens: Tensor) -> tuple[Tensor, Tensor]:
    """SigLIP MAP head with an explicit softmax so attention probs stay in-graph.

    ``nn.MultiheadAttention`` (used by HF's ``SiglipMultiheadAttentionPoolingHead``)
    returns attention weights that are a *sibling* of the output in the autograd
    graph — gradients w.r.t. them are undefined. Inlining the math is the only
    way to differentiate the pooled score w.r.t. the probs.

    Args:
        head: ``SiglipMultiheadAttentionPoolingHead``.
        tokens: (B, N, D).

    Returns:
        pooled (B, D) — numerically identical to ``head(tokens)`` — and
        probs (B, h, 1, N), the per-head probe->patch attention.
    """
    _, _, v, logits = map_head_qkv(head, tokens)
    probs = torch.softmax(logits, dim=-1)
    return map_head_readout(head, probs, v), probs
