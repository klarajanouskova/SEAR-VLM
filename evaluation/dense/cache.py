"""Feature + text-embedding caches shared by every dense-benchmark task.

One :class:`FeatureCache` is shared by all tasks of a benchmark entry so that,
per (encoder, image), the ViT forward runs once (:meth:`FeatureCache.tokens`),
each label string is text-encoded once per encoder across tasks
(:meth:`FeatureCache.text_embedder`), and each GT instance's patch bag is
computed once per encoder *geometry* (:meth:`FeatureCache.region_indices`).
Pixel tensors are transient for an offline run: they exist only to produce the
tokens and are evicted as soon as the tokens are materialized. The in-loop dev
validation opts out of that eviction by owning the pixel store (see
``pixel_cache`` below), so it can persist transformed pixels across evals and
re-run only the ViT forward on the live weights.

Cache entries hang off ``(trunk_key(encoder), sample.uid)``. The trunk key is
``encoder.name`` for every column unless the dense_bench ``share_trunk`` gate
proved two columns' vision towers bit-identical and gave them a shared key — see
:mod:`evaluation.dense.trunk_sharing`. Everything TRUNK-SIDE (the transform, the
transformed pixels, the patch tokens) is keyed that way; the TEXT memo is not
(see :meth:`FeatureCache.text_embedder`). ``uid`` is the image
path (see :attr:`EvalSample.uid`) — NOT the dataset-local ``image_id``, which is a
display label: SACo-Gold ids are bare file names whose directory
(``images_metaclip/`` vs ``images_sa1b/``) depends on the domain, and COCO ids are
integers from a different id space entirely, so an id-keyed cache shared across
benchmark entries could serve one dataset's tokens for another's image, silently.
The fresh cache per benchmark entry therefore exists purely for memory: it caps
peak RAM at one dataset's images+tokens rather than the whole matrix's.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

import torch

from datasets.transforms import build_region_transform_for_vlm
from evaluation.dense.samples import EvalSample
from evaluation.dense.trunk_sharing import trunk_key

logger = logging.getLogger(__name__)

#: Max decoded PIL images held by :attr:`FeatureCache._img`. The decoded-image
#: cache used to be unbounded, which made peak RSS scale with the SPLIT rather
#: than the working set: ObjectNet is 18,574 images at ~3.0 MP, i.e. ~11.5 MB
#: decoded each, so it alone reached ~210 GB and OOM-killed the eval even at
#: --mem=250G. Nothing needs whole-split residency — the access pattern is
#: strictly streaming (one image's regions, then the next), and the only late
#: reader is the <=4-example viz block, which simply re-decodes. 256 keeps well
#: more than one warm_tokens batch (<=128) resident while capping the term at a
#: few GB.
_IMAGE_CACHE_MAX = 256

#: Byte ceiling for the fp32 patch-token cache (:attr:`FeatureCache._tok`), the
#: OTHER term that scaled with the split rather than the working set. Tokens are
#: ``P x D`` fp32 — 576 x 1024 x 4 B = 2.25 MiB per image for a ViT-L/16 @384 —
#: so a whole split is 11 GiB on Visual Genome but **40.8 GiB on ObjectNet's
#: 18,574 images**, which is what OOM-killed the region sweep at --mem=56G
#: (measured MaxRSS 55.5 GiB, of which ~14.7 GiB is everything else).
#:
#: This is a budget, not a hard cap: :meth:`FeatureCache.token_blocks` warms a
#: split in one piece whenever it fits, and only blocks (and releases) when it
#: does not. 24 GiB keeps ObjectNet to two blocks and peaks the whole eval near
#: 39 GiB, while leaving every other dataset in the suite single-block — i.e.
#: byte-identical to the unbounded behaviour, WiSE-FT token sharing intact.
_TOKEN_CACHE_MAX_BYTES = 24 * 1024**3

# Labels per text-tower forward when pre-encoding a task's vocabulary — the
# same bound as ``evaluation.dense.multilabel.mlc`` (``text_chunk=512``).
_TEXT_CHUNK = 512


class TextEmbedder:
    """Memoized ``labels -> (N, D)`` text encoder for one encoder column.

    Backed by a per-encoder dict owned by :class:`FeatureCache`, so the memo
    persists across tasks and across :meth:`FeatureCache.text_embedder` calls.
    SigLIP tokenizes with ``padding="max_length"``, so a label's embedding does
    not depend on which batch it was encoded in — chunked warming and the old
    encode-on-first-use produce the same vectors.
    """

    def __init__(self, encoder, store: dict[str, torch.Tensor]):
        self._encoder = encoder
        self._store = store

    def warm(self, labels: list[str]) -> None:
        """Pre-encode every not-yet-cached label, ``_TEXT_CHUNK`` per forward."""
        miss = list(dict.fromkeys(l for l in labels if l not in self._store))
        for i in range(0, len(miss), _TEXT_CHUNK):
            chunk = miss[i : i + _TEXT_CHUNK]
            feats = self._encoder.text_features(chunk)
            for l, fv in zip(chunk, feats):
                self._store[l] = fv

    def __call__(self, labels: list[str]) -> torch.Tensor:
        self.warm(list(labels))
        return torch.stack([self._store[l] for l in labels])


class FeatureCache:
    """Memoize per-image / per-(encoder, image) features for ONE benchmark entry.

    Keyed by :attr:`EvalSample.uid` (the image path), NOT ``image_id`` — see
    that property for why the id cannot serve as an identity.
    """

    def __init__(self, *, pixel_cache: dict | None = None,
                 token_budget_bytes: int = _TOKEN_CACHE_MAX_BYTES) -> None:
        # uid -> decoded PIL, bounded LRU (see _IMAGE_CACHE_MAX). Bounded, not
        # unbounded-"kept for viz": holding a whole split's decoded pixels cost
        # ~210 GB on ObjectNet, and the viz block re-decodes its <=4 examples.
        self._img: OrderedDict = OrderedDict()
        # trunk_key -> transform. Trunk-keyed like the pixels it feeds: the
        # transform depends only on (vlm, image_size) — both pinned equal by the
        # trunk-sharing gate (`_geometry_signature` compares image_size AND the
        # backbone class, and two columns cannot pass the tensor comparison
        # unless they are the same backbone) — so a shared entry is the same
        # object either way. Keeping it name-keyed would build a second,
        # identical transform whose output already went into a trunk-keyed pixel
        # entry, which is just confusing.
        self._tf: dict = {}
        # Transformed pixel tensors depend only on (image, encoder.image_size) —
        # both fixed for a run — so an optional caller-owned dict lets the in-loop
        # dev validation persist them across evals and skip the JPEG decode +
        # resize each time (the ViT forward in ``tokens`` still reruns on the live
        # weights, which is the whole point of the probe). Offline runs pass
        # nothing: a fresh dict per benchmark entry, capping peak RAM at one
        # dataset's pixels. Keyed by (trunk_key, uid) — globally unique — so a
        # shared store across entries/evals never serves one image's pixels for
        # another. When we own the store (offline path) ``tokens`` evicts each
        # pixel tensor after materializing its tokens; when the caller owns it
        # (dev validation) we keep the pixels so the next eval reuses them.
        self._pv: dict = pixel_cache if pixel_cache is not None else {}
        self._owns_pixels: bool = pixel_cache is None
        self._tok: dict = {}   # (trunk_key, uid) -> patch tokens (CPU)
        self._token_budget: int = int(token_budget_bytes)
        # encoder.name -> label -> (D,). DELIBERATELY name-keyed, unlike the
        # trunk-side caches above: the text tower is a different module, and
        # trunk equivalence says nothing about it. `pool_head` happens to freeze
        # the text tower too, so sharing WOULD be sound for that one recipe — but
        # a text-LoRA column with a frozen ViT would pass the trunk gate and then
        # silently read another column's text embeddings. The upside is small
        # (a vocabulary is thousands of short strings, encoded once per column
        # for the whole run, versus one ViT forward per image), so the safe key
        # wins. Sharing text would need its own gate over the text tower.
        self._txt: dict[str, dict[str, torch.Tensor]] = {}
        self._region_idx: dict = {}  # (geometry, uid, instance, source, thr, resolution) -> (bag, miss)

    def image(self, sample: EvalSample):
        img = self._img.get(sample.uid)
        if img is None:
            img = sample.load_image()
            self._img[sample.uid] = img
            while len(self._img) > _IMAGE_CACHE_MAX:
                self._img.popitem(last=False)      # evict least-recently-used
        else:
            self._img.move_to_end(sample.uid)
        return img

    def transform(self, encoder):
        key = trunk_key(encoder)
        if key not in self._tf:
            self._tf[key] = build_region_transform_for_vlm(
                encoder.vlm, image_size=encoder.image_size, letterbox=False
            )
        return self._tf[key]

    def pixel_values(self, encoder, sample: EvalSample) -> torch.Tensor:
        # Cache on CPU (one tensor per (encoder, image)); move to device on access.
        # Keeping every image's pixels/tokens resident on a single GPU OOMs at
        # scale (100 imgs × 8 encoders); CPU RAM is ample and the re-upload is cheap.
        key = (trunk_key(encoder), sample.uid)
        if key not in self._pv:
            tf = self.transform(encoder)
            self._pv[key] = tf(self.image(sample)).unsqueeze(0)  # CPU
        return self._pv[key].to(encoder.device)

    def tokens(self, encoder, sample: EvalSample) -> torch.Tensor:
        key = (trunk_key(encoder), sample.uid)
        if key not in self._tok:
            self._tok[key] = encoder.patch_tokens(self.pixel_values(encoder, sample)).detach().cpu()
            # The pixel tensor exists only to produce the tokens; drop it now —
            # but ONLY when we own the store. A caller-owned pixel_cache (dev
            # validation) must persist the pixels across evals so the next
            # eval's ViT forward on the live weights skips the JPEG decode +
            # resize (a later pixel_values() call otherwise recomputes it from
            # the cached PIL image through the same deterministic transform).
            if self._owns_pixels:
                self._pv.pop(key, None)
        return self._tok[key].to(encoder.device)

    def warm_tokens(self, encoder, samples, batch_size: int = 32) -> None:
        """Precompute :meth:`tokens` for ``samples`` with a BATCHED ViT forward.

        :meth:`tokens` is lazy and per-image, so the region tasks drive the ViT at
        batch 1: measured on a V100 that leaves the GPU at 0-30% utilisation (the
        per-image CPU work — JPEG decode, RLE mask decode, patch-bag construction —
        dominates, and a batch-1 ViT-L forward cannot saturate the SMs anyway).
        Warming in batches collapses those kernel launches.

        Numerically identical to the lazy path: same transform, same encoder, same
        no-grad autocast — only the batch dimension of the forward changes. It also
        honours the pixel-cache contract exactly (populate through
        :meth:`pixel_values`, evict only when we own the store), and stores each
        entry with the SAME ``(1, P, D)`` shape :meth:`tokens` produces, so every
        region-pool call site is untouched.

        ``batch_size <= 1`` is a no-op — the lazy per-image path stays in force.
        """
        if batch_size <= 1:
            return
        tkey = trunk_key(encoder)
        todo, seen = [], set()
        for s in samples:                       # a sample list may repeat an image
            if (tkey, s.uid) not in self._tok and s.uid not in seen:
                seen.add(s.uid)
                todo.append(s)
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            # pixel_values() returns (1, C, H, W) on the device and fills self._pv.
            px = torch.cat([self.pixel_values(encoder, s) for s in chunk], dim=0)
            tok = encoder.patch_tokens(px).detach().cpu()        # (B, P, D)
            for j, s in enumerate(chunk):
                self._tok[(tkey, s.uid)] = tok[j:j + 1]          # keep (1, P, D)
                if self._owns_pixels:
                    self._pv.pop((tkey, s.uid), None)

    def token_bytes_per_image(self, encoder) -> int | None:
        """Bytes one cached token tensor occupies, or ``None`` if none is cached.

        Measured off a real entry rather than derived from patch/resolution
        arithmetic, which differs per backbone (patch size, register tokens, a
        prepended CLS) and would silently mis-size the budget on a new one.
        """
        tkey = trunk_key(encoder)
        for (key, _uid), t in self._tok.items():
            if key == tkey:
                return t.element_size() * t.nelement()
        return None

    def release_tokens(self, encoder, samples) -> None:
        """Drop cached tokens for ``samples``. See :meth:`token_blocks`.

        Trunk-keyed, so under trunk sharing this drops the entry the OTHER
        column would have reused. That is correct, not a leak of freshness: the
        dense runners iterate ENCODERS OUTERMOST (``for enc in encoders: for s in
        samples``), so no second column is mid-iteration when a block is
        released, and a later miss simply re-encodes. The budget behaviour is
        therefore unchanged — an in-budget split still warms once, yields once
        and releases nothing (so the second column is a pure cache hit, which is
        the whole speedup), and an over-budget split still re-encodes per column
        exactly as it did before this change.
        """
        tkey = trunk_key(encoder)
        for s in samples:
            self._tok.pop((tkey, s.uid), None)

    def token_blocks(self, encoder, samples, batch_size: int = 32):
        """Yield ``samples`` in slices whose tokens fit :attr:`_token_budget`.

        The token cache is what makes the region tasks' peak RSS scale with the
        SPLIT instead of the working set (see :data:`_TOKEN_CACHE_MAX_BYTES`).
        This bounds it without changing any number the caller computes: the
        consumer's meter accumulates across blocks, so the metrics are bit-exact
        either way.

        The single most important property is that an in-budget split takes the
        SAME path it always did — one warm, one yield, no release. That keeps the
        tower-shared WiSE-FT sweep's cross-alpha token reuse (encode once, score
        four alphas) for every dataset that fits, which is all of them but
        ObjectNet and ReImageNet. An over-budget split falls back to re-encoding
        per alpha; that costs one extra batched ViT pass per alpha, which is far
        cheaper than the per-image CPU work already in the loop, and it is the
        only way to hold the ceiling.

        Not an LRU on ``_tok``: ``warm_tokens`` fills a whole block up front, so
        an LRU would evict that block's own early entries before the scoring loop
        ever read them, and thrash one re-encode per image.
        """
        if not samples:
            return
        # Probe first so the per-image size is measured, not guessed. warm_tokens
        # is a no-op at batch_size<=1 (the lazy path), so fall back to a single
        # lazy tokens() call to get one entry on the books.
        probe = samples[: max(1, min(len(samples), batch_size))]
        self.warm_tokens(encoder, probe, batch_size)
        per = self.token_bytes_per_image(encoder)
        if per is None:
            self.tokens(encoder, samples[0])
            per = self.token_bytes_per_image(encoder)
        # Distinct images, not samples: a sample list may repeat an image, and
        # _tok is keyed by uid, so repeats cost nothing.
        n_images = len({s.uid for s in samples})
        if per is None or per * n_images <= self._token_budget:
            self.warm_tokens(encoder, samples, batch_size)
            yield samples
            return
        block = max(1, self._token_budget // per)
        logger.info(
            "token cache: %d images x %.2f MiB = %.1f GiB exceeds the %.1f GiB budget "
            "— scoring in blocks of %d (tokens are re-encoded per alpha)",
            n_images, per / 1024**2, per * n_images / 1024**3,
            self._token_budget / 1024**3, block,
        )
        for i in range(0, len(samples), block):
            chunk = samples[i:i + block]
            self.warm_tokens(encoder, chunk, batch_size)
            yield chunk
            self.release_tokens(encoder, chunk)

    def text_embedder(self, encoder) -> TextEmbedder:
        """Memoized ``labels -> (N, D)`` text encoder; one persistent memo per encoder.

        Keyed by ``encoder.name``, NOT the trunk key — trunk equivalence is a
        statement about the VISION tower only. See :attr:`_txt`.
        """
        return TextEmbedder(encoder, self._txt.setdefault(encoder.name, {}))

    def region_indices(
        self,
        encoder,
        sample: EvalSample,
        instance_idx: int,
        *,
        source: str,
        mask_threshold: float,
        region_opts=None,
    ) -> tuple[list[int], bool]:
        """Patch bag + localization-miss flag for one GT instance, memoized.

        Delegates to :func:`evaluation.dense.region_recognition.runner.region_patch_indices`
        (region_source-aware: ``region_opts=None`` is the GT-geometry default,
        other sources resolve a predicted box/mask). Returns
        ``(patch_indices, localization_miss)`` — the same pair the runners
        unpack, so the ``region_source`` semantics and the miss flag survive the
        memo.

        The bag depends only on the encoder *geometry* (``image_size`` /
        ``patch_size`` / ``grid_size``) plus the region resolution, NOT the
        weights — so encoders sharing a geometry share entries. The key carries
        ``region_opts.resolution_key()`` so two entries that differ in
        ``match_iou`` / the SAM3 thresholds never read back one another's
        geometry.
        """
        from evaluation.dense.region_source import RegionSourceOptions

        opts = region_opts or RegionSourceOptions()
        key = (
            encoder.image_size, encoder.patch_size, encoder.grid_size,
            sample.uid, instance_idx, source, mask_threshold, opts.resolution_key(),
        )
        if key not in self._region_idx:
            # Deferred import: region_recognition.runner imports this module.
            from evaluation.dense.region_recognition.runner import region_patch_indices

            self._region_idx[key] = region_patch_indices(
                encoder, sample, instance_idx, sample.instances[instance_idx],
                source=source, mask_threshold=mask_threshold, region_opts=opts,
            )
        return self._region_idx[key]


def text_embedder(encoder):
    """Return a memoized ``labels -> (N, D)`` text encoder for one encoder.

    Standalone (per-call) memo for the runners that build their own embedder
    outside a shared cache (detection / multilabel /
    visual_genome / zeroshot_segmentation). Region tasks use the cache-owned
    :meth:`FeatureCache.text_embedder` instead, whose memo persists across tasks.
    """
    cache: dict[str, torch.Tensor] = {}

    def emb(labels: list[str]) -> torch.Tensor:
        miss = [l for l in labels if l not in cache]
        if miss:
            feats = encoder.text_features(miss)
            for l, fv in zip(miss, feats):
                cache[l] = fv
        return torch.stack([cache[l] for l in labels])

    return emb


def global_candidate_bank(global_vocab: list[str], emb):
    """Precompute ``(cand, cidx, txt)`` once for the dataset-global vocabulary.

    COCO and ReImageNet give every sample the identical candidate set (no
    per-image hard negatives), unlike SACo-Gold. Without this, every image
    re-derives the full-vocabulary ``cidx`` dict and re-``torch.stack``s the
    cached text embeddings from scratch — ``emb`` (a per-encoder embedder)
    already skips re-running the text tower, but the per-image gather/stack is
    still pure waste when the result never changes. Callers fall back to
    :meth:`EvalSample.candidate_labels` per-sample whenever a sample carries its
    own ``negative_labels``. Returns ``None`` when ``global_vocab`` is empty
    (``candidate_labels`` has no constant branch to precompute there).
    """
    if not global_vocab:
        return None
    cand = list(global_vocab)
    cidx = {c: i for i, c in enumerate(cand)}
    return cand, cidx, emb(cand)
