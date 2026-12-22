"""Trunk-equivalence detection: let two encoder columns share ONE ViT forward.

Motivating case: ``dense_bench`` evaluates ``base SigLIP2-L @384`` (off-the-shelf)
next to ``rbb_s2_maphead`` — a MAP-POOLING-HEAD-ONLY finetune of the *same*
backbone (adapter strategy
``pool_head`` → :func:`finetune.adapters.freeze_except_pool_head`). Only
``vision_model.head`` was trained, and
:meth:`models.finetune_adapter.SigLIP2FinetuneAdapter.patch_tokens` is the entire
frozen vision tower *below* that head, so the two columns' ``patch_tokens``
output is bit-identical. The ViT forward dominates the GPU cost of these evals
and the fp32 token cache dominates their RSS, so computing it twice is pure
waste.

:class:`evaluation.dense.cache.FeatureCache` keys its token / pixel entries by
:func:`trunk_key` rather than ``encoder.name``. ``trunk_key`` defaults to
``encoder.name``, so **nothing changes** unless something explicitly assigns a
shared key — which only :func:`assign_trunk_keys` does, and only for encoders
that pass :func:`trunk_mismatch`. This mirrors the precedent already in that
module: ``FeatureCache.region_indices`` is deliberately keyed by encoder
*geometry* rather than identity, because the patch bag provably does not depend
on the weights.

THE GATE (:func:`trunk_mismatch`) is the correctness-critical part. Two
independently built encoders may share only when sharing is *provable*:

1. both are real dense-benchmark encoders (``adapter`` + ``vlm``) of the same
   adapter/backbone class, on the same device, with the same autocast dtype;
2. identical trunk geometry — ``image_size``, ``patch_size``, ``grid_size``,
   ``interpolate_pos``, ``pool_layers`` — and neither carries an extra
   ``region_head`` (see :func:`_geometry_signature` for why that one is a
   refusal rather than a comparison);
3. every tensor of the vision tower *except the pooling head's* is ``torch.equal``
   — same key set, same dtype, same shape, same values. The pooling head is
   excluded because it is exactly what a ``pool_head`` recipe trains, and it is
   NOT read by ``patch_tokens`` (SigLIP2's MAP head is applied after
   ``last_hidden_state``; CLIP's "pooling head" is the final block, which
   ``CLIPFinetuneAdapter.patch_tokens`` deliberately stops short of);
4. an empirical forward probe — both encoders run ``patch_tokens`` on the SAME
   pseudo-random pixel batch and must return bit-identical tokens. This is what
   makes (3)'s exclusion safe: if any *differing* tensor did influence the trunk
   forward on some backbone we have not audited, the probe catches it here
   instead of silently corrupting a column's numbers.

A LoRA or full-finetune column can never pass (3): LoRA adapters live inside the
ViT encoder layers, so the wrapped tower's key set differs and the tensor values
differ. Refusal is LOUD (logged with the reason) and falls back to per-encoder
keys — i.e. exactly today's behaviour — never to silent sharing.
"""

from __future__ import annotations

import hashlib
import itertools
import logging

import torch

logger = logging.getLogger(__name__)

#: Seed for the forward-probe input. Fixed so the probe is reproducible across
#: runs (a flaky probe would silently toggle sharing between runs).
_PROBE_SEED = 20260721


def trunk_key(encoder) -> str:
    """Cache key for everything produced by ``encoder``'s frozen trunk.

    Defaults to ``encoder.name`` — the pre-existing key — for every encoder that
    does not define a ``trunk_key`` (the duck-typed columns: the OWLv2 seg
    encoder, test stubs). :class:`evaluation.dense.encoders.Encoder` defines it
    as a property that is *also* ``self.name`` until :func:`assign_trunk_keys`
    overwrites it with a group key, so this is behaviour-preserving by
    construction.
    """
    key = getattr(encoder, "trunk_key", None)
    return str(key) if key else str(encoder.name)


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #

def _pooling_head_tensor_ids(encoder) -> set[int]:
    """``id()`` of every tensor belonging to the backbone's pooling head.

    Identity-based, not name-based: ``CLIP.pooling_head()`` returns a *fresh*
    ``ModuleList`` view over live submodules, so it has no name in the tower's
    ``named_parameters()`` and a prefix heuristic would miss it entirely. Its
    parameters are the same objects as the tower's, so ``id()`` matches.
    """
    vlm = getattr(encoder, "vlm", None)
    pooling_head = getattr(vlm, "pooling_head", None)
    if not callable(pooling_head):
        return set()
    head = pooling_head()
    if head is None:
        return set()
    return {id(t) for t in itertools.chain(head.parameters(), head.buffers())}


def _trunk_tensors(encoder) -> dict[str, torch.Tensor]:
    """``{name: tensor}`` for the vision tower MINUS the pooling head.

    This is the set of weights ``patch_tokens`` reads. Buffers are included
    (a differing buffer can change a forward just as a parameter can).
    """
    tower = encoder.adapter.vision_tower
    skip = _pooling_head_tensor_ids(encoder)
    return {
        name: t
        for name, t in itertools.chain(tower.named_parameters(), tower.named_buffers())
        if id(t) not in skip
    }


def _geometry_signature(encoder) -> tuple:
    """Everything that fixes the trunk's *shape of computation*.

    ``pool_layers`` is part of it because at ``N > 1`` the trunk stops ``N-1``
    encoder blocks short (the region tail owns them) and skips ``post_layernorm``
    — a genuinely different forward over the same weights.
    ``interpolate_pos``/``image_size`` fix the position-embedding interpolation
    and the transform. ``autocast_dtype`` fixes the arithmetic.
    """
    adapter = encoder.adapter
    return (
        type(adapter).__name__,
        type(encoder.vlm).__name__,
        int(encoder.image_size),
        int(encoder.patch_size),
        int(encoder.grid_size),
        bool(adapter.interpolate_pos),
        int(adapter.pool_layers),
        str(getattr(encoder, "autocast_dtype", None)),
        str(encoder.device),
    )


def _is_shareable_encoder(encoder) -> bool:
    """Whether ``encoder`` exposes the surface the gate needs to reason about it.

    The duck-typed columns (OWLv2 seg, test stubs) do not carry a
    ``FinetuneAdapter``, so there is nothing to prove equality over — they always
    keep their own key.
    """
    adapter = getattr(encoder, "adapter", None)
    return (
        adapter is not None
        and getattr(encoder, "vlm", None) is not None
        and hasattr(adapter, "vision_tower")
        and hasattr(adapter, "pool_layers")
        and hasattr(adapter, "interpolate_pos")
        and callable(getattr(encoder, "patch_tokens", None))
    )


def _probe_input(encoder) -> torch.Tensor:
    """Deterministic pseudo-random ``(1, 3, S, S)`` pixel batch for the probe."""
    gen = torch.Generator(device="cpu").manual_seed(_PROBE_SEED)
    size = int(encoder.image_size)
    return torch.randn(1, 3, size, size, generator=gen)


def trunk_mismatch(a, b, *, probe: bool = True) -> str | None:
    """``None`` when ``a`` and ``b`` provably share a trunk, else WHY they do not.

    Returning the reason (rather than a bool) is deliberate: the caller logs it,
    so a refusal is never silent. See this module's docstring for the full list
    of conditions.

    ``probe=False`` skips the forward check — for unit tests that count forwards,
    never for production grouping.
    """
    for enc, side in ((a, "left"), (b, "right")):
        if not _is_shareable_encoder(enc):
            return (f"{enc.name!r} ({side}) is not a FinetuneAdapter-backed encoder "
                    "— nothing to prove trunk equality over")

    sig_a, sig_b = _geometry_signature(a), _geometry_signature(b)
    if sig_a != sig_b:
        diff = [f"{x!r} != {y!r}" for x, y in zip(sig_a, sig_b) if x != y]
        return f"geometry/config differs ({'; '.join(diff)})"

    # A dedicated region head is refused rather than compared: at pool_layers > 1
    # it OWNS trailing trunk blocks, so "the trunk" is no longer simply the tower
    # minus the pooler, and no column pairing in the current bench needs it. If a
    # dual-pool-head column ever has to share, that is a deliberate extension —
    # not something to get for free from a loose check here.
    for enc, side in ((a, "left"), (b, "right")):
        if getattr(enc.adapter, "region_head", None) is not None:
            return f"{enc.name!r} ({side}) carries a dedicated region_head"

    ta, tb = _trunk_tensors(a), _trunk_tensors(b)
    if ta.keys() != tb.keys():
        only_a = sorted(ta.keys() - tb.keys())[:1]
        only_b = sorted(tb.keys() - ta.keys())[:1]
        return (f"vision-tower parameter sets differ "
                f"({len(ta)} vs {len(tb)} tensors; e.g. only-left={only_a}, "
                f"only-right={only_b}) — a LoRA-wrapped tower lands here")
    for name, x in ta.items():
        y = tb[name]
        if x.dtype != y.dtype or x.shape != y.shape:
            return (f"vision-tower tensor {name!r} differs in dtype/shape "
                    f"({x.dtype}/{tuple(x.shape)} vs {y.dtype}/{tuple(y.shape)})")
        if not torch.equal(x, y):
            return f"vision-tower tensor {name!r} differs in value (trained trunk)"

    if not probe:
        return None

    # Empirical confirmation on the REAL forward path: identical input must give
    # bit-identical tokens. This is what licenses excluding the pooling head from
    # the tensor comparison above — if any excluded tensor actually fed the trunk
    # on a backbone we have not audited, the outputs would diverge here.
    x = _probe_input(a)
    tok_a = a.patch_tokens(x.to(a.device)).detach().cpu()
    tok_b = b.patch_tokens(x.to(b.device)).detach().cpu()
    if tok_a.shape != tok_b.shape:
        return (f"probe patch_tokens shapes differ "
                f"({tuple(tok_a.shape)} vs {tuple(tok_b.shape)})")
    if not torch.equal(tok_a, tok_b):
        return "probe patch_tokens are not bit-identical on the same input"
    return None


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #

def _group_key(index: int, representative) -> str:
    """Stable, collision-free cache key for trunk-equivalence class ``index``.

    The digest is over the geometry signature only (cheap); ``index`` is what
    guarantees uniqueness, since two groups can share a signature and differ in
    weights. The representative's name is carried purely so the key reads
    meaningfully in a debugger — the group is not "owned" by that column.
    """
    digest = hashlib.blake2b(
        repr(_geometry_signature(representative)).encode(), digest_size=6
    ).hexdigest()
    return f"{representative.name}#trunk{index}:{digest}"


def assign_trunk_keys(encoders: list) -> list[list]:
    """Group ``encoders`` into trunk-equivalence classes and share a cache key.

    Greedy single-pass grouping against each class's representative, which is
    sound because :func:`trunk_mismatch` is an equivalence relation (exact tensor
    equality + equal geometry are both transitive).

    Groups of one are left completely alone — their ``trunk_key`` stays
    ``encoder.name``, i.e. the pre-existing per-column cache. Only a group of two
    or more gets a shared key, and only after every member proved equal to the
    representative. Returns the groups (in encoder order) so callers can report.
    """
    groups: list[list] = []
    for enc in encoders:
        for group in groups:
            reason = trunk_mismatch(group[0], enc)
            if reason is None:
                group.append(enc)
                break
            logger.debug("trunk sharing: %r not grouped with %r — %s",
                         enc.name, group[0].name, reason)
        else:
            groups.append([enc])

    shared = 0
    for i, group in enumerate(groups):
        if len(group) < 2:
            continue
        key = _group_key(i, group[0])
        for enc in group:
            enc.trunk_key = key
        shared += 1
        logger.info(
            "trunk sharing: %d columns share trunk %r (%s) — 1 ViT forward per "
            "image instead of %d",
            len(group), key, ", ".join(e.name for e in group), len(group),
        )
    if not shared:
        logger.info(
            "trunk sharing: no two of the %d encoder column(s) proved trunk-equivalent "
            "— every column keeps its own token cache (unchanged behaviour). "
            "Enable DEBUG logging on %s for the per-pair reason.",
            len(encoders), __name__,
        )
    return groups
