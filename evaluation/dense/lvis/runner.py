"""LVIS zero-shot region classification (CLOC Table-2 protocol) — the runner.

For every GT LVIS region, pool a region embedding out of the frozen backbone
and classify it against the **fixed 1203-class vocabulary** (macro metrics in
:mod:`evaluation.dense.lvis.metrics`). Two conditioning variants of the main
readout run side by side (``sources``):

- ``box``  — box → patch bag (any-overlap rule) → conditioned MAP head,
- ``mask`` — instance mask → patch bag (coverage ≥ ``mask_threshold``) →
  conditioned MAP head — LVIS ships masks, so the box/mask pair on identical
  regions is a free conditioning-type comparison.

plus the internal baseline rows (``baselines``), same text pipeline, same
frozen backbone, one table:

- ``crop``       — crop+resize the box through the global image encoder,
- ``map_global`` — the *unconditioned* (global) MAP head over the same
  box/mask-restricted token bag (for dual-head finetunes this isolates the
  region-head specialisation; identical to ``region_pool`` on single-head
  encoders by construction),
- ``gap``        — plain mean of the region's patch tokens,
- ``value_pool`` — TextRegion-style value pooling: each patch token through
  the MAP head's value/output projections (``project_patch_tokens``), averaged
  over the region — training-free, isolates "learned readout" as the only
  difference from ``region_pool``.

Frozen region→patch conversion (shared with ``region_recognition`` via
:func:`~evaluation.dense.region_recognition.runner.region_patch_indices`):
boxes take every patch with any positive overlap (``min_overlap=0.0``), masks
take patches with coverage ≥ ``mask_threshold`` and fall back to the box
patches, both fall back to the box-centre patch — a region is never empty.
The patches-per-region histogram (small-object stress-test sanity artifact)
is emitted as a companion ``TaskResult`` so it lands in ``metrics.json`` and
the report next to the accuracy tables.

Text pipeline (frozen): per class, each synonym is embedded **separately**
(template applied to the normalized name — parenthetical glosses stripped
unless ``keep_parenthetical``) and the L2-normalized embeddings are averaged
into one class vector; lowercasing + ``padding="max_length"`` (64) happen
inside ``SigLIP2.tokenize_text`` as everywhere in the repo.

Unlike the other dense tasks, image tensors/tokens are NOT memoized in the
shared :class:`~evaluation.dense.cache.FeatureCache`: at the full 19 809-image
split a token cache is ~47 GB (576 x 1024 fp32 per image), which is exactly the
whole-split residency :data:`~evaluation.dense.cache._TOKEN_CACHE_MAX_BYTES`
exists to prevent. Instead the scoring loop is **sample-outer**: one image's
tokens are computed once, consumed by every encoder column that shares the
backbone's trunk, then dropped. That is the same reuse a cache would buy at O(1)
token memory instead of O(split). Columns are grouped by
:func:`group_by_shared_trunk` over the trunk identity
:mod:`evaluation.dense.trunk_sharing` proves, so columns that do NOT share a
trunk still each get their own forward.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache
from evaluation.dense.geometry import indices_to_bags
from evaluation.dense.lvis.loader import LvisVocabulary
from evaluation.dense.lvis.metrics import LvisMacroMeter, patch_bag_stats
from evaluation.dense.region_embedders import (
    REGION_EMBEDDERS,
    RegionEmbedOptions,
    build_region_embedders,
)
from evaluation.dense.region_embedders import supports as readout_supported
from evaluation.dense.region_recognition.runner import region_patch_indices
from evaluation.predictions import topk_record
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample
from evaluation.dense.trunk_sharing import trunk_key

logger = logging.getLogger(__name__)

_SOURCES = ("box", "mask")
_BASELINES = ("crop", "map_global", "gap", "value_pool", *REGION_EMBEDDERS)
READOUT_LABELS = {
    "region_pool": "region MAP (conditioned)",
    "crop": "crop+resize (global encode)",
    "map_global": "MAP global head (unconditioned)",
    "gap": "GAP over patches",
    "value_pool": "value pooling (TextRegion-style)",
    # Model-native region conditioning (evaluation.dense.region_embedders): these
    # bypass the patch bag entirely — the region reaches the model as pixels-side
    # conditioning (Alpha-CLIP) or as the target of a test-time optimisation
    # (MaskInversion), so neither can be served off the cached tokens.
    "alpha": "Alpha-CLIP alpha channel",
    # The rung Alpha-CLIP publishes region recognition with: the alpha
    # channel of a square 1.5x box crop, not of the full frame.
    "masked_crop_alpha": "1.5x crop + alpha channel",
    "mask_inversion": "MaskInversion (test-time)",
    # This repo's SigLIP2 adaptations of the same optimisation, and the key-side
    # rung below it.
    "mask_inversion_cropinit": "MaskInversion + crop init",
    "mask_inversion_denoised": "MaskInversion + sink denoising",
    "mask_inversion_adapted": "MaskInversion + crop init + denoising",
    "key_bias_pool": "MAP key-bias pooling (test-time)",
    # TextRegion (arXiv:2505.23769, textregion/engine.py) — unlike the
    # `value_pool` row above (per-token value projection then mean, off the
    # cached tokens) these run the paper's own pipeline on the raw image, so
    # they live with the model-native readouts.
    "textregion": "TextRegion (multi-res + filter)",
    "textregion_plain": "TextRegion (native res, no tricks)",
}
#: Readouts that need the image's patch tokens (everything except the pixel-side
#: crop baseline and the model-native readouts above).
_TOKEN_READOUTS = frozenset(READOUT_LABELS) - frozenset(REGION_EMBEDDERS) - {"crop"}
_TEXT_CHUNK = 256   # class-prompt batch size through the text tower
_CROP_CHUNK = 64    # crop batch size through the vision tower


@torch.no_grad()
def class_text_matrix(
    encoder, vocab: LvisVocabulary, *, template: str, keep_parenthetical: bool,
) -> torch.Tensor:
    """Per-class text embeddings ``(C, D)`` — synonym-averaged, template'd.

    Each synonym is embedded separately and the **L2-normalized** embeddings
    are averaged per class (standard prompt-ensembling; the scorer
    re-normalizes, so the average acts as a spherical mean).
    """
    if "{}" not in template:
        raise ValueError(f"template must contain a '{{}}' placeholder, got {template!r}")
    prompts: list[str] = []
    slices: list[tuple[int, int]] = []
    for cls in vocab.classes:
        names = cls.prompt_names(keep_parenthetical=keep_parenthetical)
        slices.append((len(prompts), len(prompts) + len(names)))
        prompts.extend(template.format(n) for n in names)
    feats: list[torch.Tensor] = []
    for i in range(0, len(prompts), _TEXT_CHUNK):
        f = encoder.text_features(prompts[i : i + _TEXT_CHUNK])
        feats.append(F.normalize(f, dim=-1))
    flat = torch.cat(feats)
    return torch.stack([flat[a:b].mean(dim=0) for a, b in slices])


def group_by_shared_trunk(encoders: list) -> list[list]:
    """Partition encoder columns into groups that may share ONE ViT forward.

    Consumes — never re-derives — the trunk identity established by
    :mod:`evaluation.dense.trunk_sharing`: :func:`~evaluation.dense.trunk_sharing.
    assign_trunk_keys` is what *proves* two trunks bit-identical (tensor equality
    + a forward probe) and stamps them with a shared
    :func:`~evaluation.dense.trunk_sharing.trunk_key`; this function only groups
    by the result. ``trunk_key`` defaults to ``encoder.name``, so **nothing is
    shared unless that gate said so**, and the behaviour is then exactly the old
    one-forward-per-(encoder, image).

    Geometry rides in the group key as defence in depth. ``assign_trunk_keys``
    already checks it far more thoroughly, but this loop hands one column's
    *tokens and patch bags* to another, and both are only interchangeable at
    identical ``(image_size, patch_size, grid_size)`` on one device. A mismatch
    splits the group (one forward each) rather than silently feeding a column the
    wrong tokens — correctness over reuse.

    Group order and within-group order follow ``encoders``, so each column's
    accumulation sequence over samples is unchanged and metrics are bit-exact.

    NOTE: natural long-term home is ``evaluation.dense.trunk_sharing`` beside
    ``assign_trunk_keys``; it lives here only to keep this change off a module
    owned by a concurrent one.
    """
    groups: dict[tuple, list] = {}
    for enc in encoders:
        key = (trunk_key(enc),
               enc.image_size, enc.patch_size, enc.grid_size, str(enc.device))
        groups.setdefault(key, []).append(enc)
    return list(groups.values())


def _gather_bags(tokens: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    """Gather per-region token bags ``(R, K_max, D)`` from one image's tokens."""
    return tokens[0][pad.clamp(min=0)]


@torch.no_grad()
def crop_features(encoder, tf, image, instances) -> torch.Tensor:
    """Crop+resize each instance's box through the global image encoder.

    Public because :mod:`evaluation.dense.fg_ovd.runner` serves the same ``crop``
    readout over the same ``GTInstance`` geometry and imports this rather than
    growing a third spelling of it (refexp has its own, over ``RefExpSample``
    candidates instead of instances). The two callers must stay bit-identical:
    ``crop`` is one row of the paper table, and a per-task crop would make the
    LVIS and FG-OVD cells of that row incomparable.
    """
    w, h = image.size
    crops = []
    for ins in instances:
        x, y, bw, bh = ins.box_xywh_norm
        x0 = min(max(int(np.floor(x * w)), 0), w - 1)
        y0 = min(max(int(np.floor(y * h)), 0), h - 1)
        x1 = min(max(int(np.ceil((x + bw) * w)), x0 + 1), w)
        y1 = min(max(int(np.ceil((y + bh) * h)), y0 + 1), h)
        crops.append(tf(image.crop((x0, y0, x1, y1))))
    feats = []
    for i in range(0, len(crops), _CROP_CHUNK):
        batch = torch.stack(crops[i : i + _CROP_CHUNK]).to(encoder.device)
        feats.append(encoder.global_image_features(batch))
    return torch.cat(feats)


@torch.no_grad()
def _readout_features(
    encoder, readout: str, tokens: torch.Tensor,
    per_idx: list[list[int]], pad: torch.Tensor, mask: torch.Tensor,
    img_zero: torch.Tensor, img_ctx: dict,
) -> torch.Tensor:
    """One ``(R, D)`` feature matrix for a token-bag readout variant."""
    if readout == "region_pool":
        return encoder.region_pool(tokens, pad, mask, img_zero)
    if readout == "map_global":
        gathered = _gather_bags(tokens, pad)
        # head=None → the backbone's own global vision_model.head (which is the
        # trained head for pool-head finetunes; the contrast targets dual-head
        # models where region_pool routes through the dedicated region head).
        return encoder.vlm.pool_with_attention_head_grad(gathered, key_padding_mask=~mask)
    if readout == "gap":
        gathered = _gather_bags(tokens, pad)
        valid = mask.unsqueeze(-1).to(gathered.dtype)
        return (gathered * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    if readout == "value_pool":
        if "value_proj" not in img_ctx:  # once per image, shared by box/mask passes
            # patch_only: `per_idx` indexes the PATCH GRID, but `tokens` is the
            # encoder's full sequence — [CLS, patch_0, …] on CLIP/DINOv3. Without
            # the strip every bag would read one patch early and never reach the
            # last one. No-op on SigLIP2, so published cells are unchanged.
            img_ctx["value_proj"] = encoder.vlm.project_patch_tokens(
                encoder.patch_only(tokens)[0])
        proj = img_ctx["value_proj"]  # (P, D), per-token L2-normalized
        return torch.stack([proj[idx].mean(dim=0) for idx in per_idx])
    raise ValueError(f"unknown readout {readout!r}")


def _hist_panel(bag_sizes: list[int], title: str) -> str:
    """Patches-per-region histogram → base64 PNG (log-scaled count axis)."""
    import matplotlib.pyplot as plt  # Agg backend set by evaluation.dense.viz

    arr = np.asarray(bag_sizes, dtype=np.int64)
    clip = 64
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.hist(np.minimum(arr, clip), bins=np.arange(1, clip + 2) - 0.5,
            color="#a8c9e6", edgecolor="#5b87ad", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlabel(f"patches per region (clipped at {clip})")
    ax.set_ylabel("regions (log)")
    ax.set_title(title, fontsize=9)
    return viz._fig_to_b64(fig)


def task_lvis_region_recognition(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    vocab: list[str],
    *,
    cache: FeatureCache,
    sources: list[str],
    mask_threshold: float,
    keep_parenthetical: bool,
    template: str,
    baselines: list[str],
    viz_examples: int = 4,
    open_predictions=None,
    predictions_topk: int = 5,
    readout_options=None,
) -> list[TaskResult]:
    """Run the LVIS region-classification matrix → one ``TaskResult`` per
    conditioning source (+ one patches-per-region histogram result each).

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). One record per scored *region*, in
    one store per ``(encoder, source, readout)`` cell, so a stored run can be
    re-scored per LVIS frequency band without touching the GPU.
    """
    # -- fail-fast option validation ------------------------------------
    if not isinstance(vocab, LvisVocabulary):
        raise TypeError(
            "lvis_region_recognition needs the LvisVocabulary the LVIS loader "
            f"returns (got {type(vocab).__name__}) — synonym/frequency metadata "
            "drives the text pipeline and the macro bands."
        )
    if not sources or any(s not in _SOURCES for s in sources):
        raise ValueError(f"sources must be a non-empty subset of {_SOURCES}, got {sources!r}")
    if any(b not in _BASELINES for b in baselines):
        raise ValueError(f"unknown baseline(s) in {baselines!r}; known: {_BASELINES}")
    if "{}" not in template:
        raise ValueError(f"template must contain a '{{}}' placeholder, got {template!r}")

    sources = list(dict.fromkeys(str(s) for s in sources))
    baselines = list(dict.fromkeys(str(b) for b in baselines))
    # The crop baseline is box-defined — run it once, in the box variant when
    # present (its row would be byte-identical in the mask table).
    crop_source = "box" if "box" in sources else sources[0]

    def requested_for(source: str) -> list[str]:
        outs = ["region_pool"] + [b for b in baselines if b != "crop"]
        if "crop" in baselines and source == crop_source:
            outs.insert(1, "crop")
        return outs

    # Per-column readout sets, resolved ONCE (the capability probe inspects the
    # column's adapter, so it does not belong in the per-image loop). Per-encoder
    # because the readout axis now spans model-native conditioning: an Alpha-CLIP
    # column serves `alpha` and nothing else, a SigLIP2 column everything but
    # `alpha`. Dropping an unservable readout from one column (rather than
    # crashing at its first forward) is the capability idiom `run_benchmarks`
    # applies per task; the promises are enforced below.
    _readouts_of = {
        (enc.name, src): [r for r in requested_for(src) if readout_supported(enc, r)]
        for enc in encoders for src in sources
    }

    def readouts_for(enc, source: str) -> list[str]:
        return _readouts_of[(enc.name, source)]

    # Fail fast, before any model/text work. A `baselines` entry is a CONFIG
    # promise of a reported row, so one that no loaded column can serve is a
    # config error. `region_pool` is not config-declared — it is this task's
    # built-in headline row — so a column that cannot serve it (an Alpha-CLIP
    # column, whose region path is the alpha channel) simply has no headline
    # row, logged rather than fatal. A column that ends up with NO row at all
    # would be an empty promise, so that raises too.
    for readout in baselines:
        capable = [e for e in encoders if readout_supported(e, readout)]
        if not capable:
            raise ValueError(
                f"lvis_region_recognition readout {readout!r} was requested but "
                f"none of the loaded encoders can serve it "
                f"({[e.name for e in encoders]})."
            )
        if len(capable) < len(encoders):
            logger.info("readout %s: %d/%d capable encoder(s) (%s)", readout,
                        len(capable), len(encoders), ", ".join(e.name for e in capable))
    for enc in encoders:
        for source in sources:
            if not readouts_for(enc, source):
                raise ValueError(
                    f"lvis_region_recognition: encoder {enc.name!r} can serve none "
                    f"of the {source!r} readouts {requested_for(source)}."
                )
        dropped = set(requested_for(sources[0])) - set(readouts_for(enc, sources[0]))
        if dropped:
            logger.info("%s: skipping readout(s) %s it cannot serve",
                        enc.name, sorted(dropped))

    # Model-native embedders, built ONCE per (column, readout): MaskInversion's
    # LeGrad engine costs a text-tower forward to construct. Empty (and free)
    # unless `baselines` asked for one of them.
    requested = [r for src in sources for r in requested_for(src)]
    embedders = build_region_embedders(
        encoders, sorted({r for r in requested if r in REGION_EMBEDDERS}),
        options=RegionEmbedOptions.from_config(readout_options, requested),
        transform_of=cache.transform,
    )

    frequencies = vocab.frequencies
    # Keyed per encoder: one shared meter would silently merge all encoder
    # columns into identical aggregate rows.
    meters: dict[tuple[str, str, str], LvisMacroMeter] = {
        (enc.name, src, READOUT_LABELS[r]): LvisMacroMeter(frequencies)
        for enc in encoders for src in sources for r in readouts_for(enc, src)
    }
    bag_sizes: dict[tuple[str, str], list[int]] = {}
    viz_preds: dict[tuple[str, str], list] = {}
    # Per-region record lists, one per (encoder, source, readout) cell — the same
    # keying as `meters`, so a stored cell and its aggregate row are the same
    # population. Opened up front (not lazily in the loop) so a run that scores
    # zero regions still fails loudly at flush rather than silently writing nothing.
    rec_lists: dict[tuple[str, str, str], list | None] = {}
    if open_predictions is not None:
        for enc in encoders:
            for src in sources:
                for r in readouts_for(enc, src):
                    rec_lists[(enc.name, src, READOUT_LABELS[r])] = open_predictions(
                        "lvis_region_recognition", enc.name,
                        variant=f"{src}_{READOUT_LABELS[r]}", vocab=list(vocab),
                    )

    # Per-encoder state hoisted out of the (now sample-outer) scoring loop. The
    # class bank is one text-tower pass per column either way; holding all of
    # them at once costs n_columns x 1203 x D fp32 (~5 MB per column at D=1152).
    txt_of = {
        enc.name: class_text_matrix(
            enc, vocab, template=template, keep_parenthetical=keep_parenthetical,
        )
        for enc in encoders
    }
    tf_of = {enc.name: cache.transform(enc) for enc in encoders}
    trunk_groups = group_by_shared_trunk(encoders)

    # SAMPLE-outer (see module docstring): the ViT forward dominates GPU cost and
    # is identical for every column sharing a trunk, so it runs once per (trunk,
    # image) and its tokens die at the end of the iteration. Encoder-outer would
    # re-encode each image once per column; routing through the FeatureCache
    # would instead pin ~47 GB of tokens for the full split. Per-column state
    # (`meters` / `rec_lists` / `bag_sizes` / `viz_preds`) is keyed by
    # `enc.name`, so each column still sees the samples in the same order as
    # before and every accumulation is bit-identical to the encoder-outer run.
    for s_i, s in enumerate(samples):
        if not s.instances:
            continue
        gt_idx, areas = [], []
        for ins in s.instances:
            area = getattr(ins, "area", None)
            if area is None:
                raise ValueError(
                    f"image {s.image_id!r}: instance lacks `area` — LVIS "
                    "samples must come from evaluation.dense.lvis.loader."
                )
            gt_idx.append(vocab.index_of[ins.label])
            areas.append(float(area))
        image = s.load_image()
        for group in trunk_groups:
            lead = group[0]
            # A group whose columns serve only model-native readouts (an
            # Alpha-CLIP column: alpha conditions the PATCH EMBEDDING, so its
            # forward cannot be shared and its tokens are never read) needs
            # neither the trunk forward nor the RLE-decoding bag conversion — and
            # its adapter would raise on `patch_tokens` anyway.
            wants_tokens = any(r in _TOKEN_READOUTS
                               for enc in group for src in sources
                               for r in readouts_for(enc, src))
            tokens = None
            bags: dict[str, tuple] = {}
            if wants_tokens:
                pix = tf_of[lead.name](image).unsqueeze(0).to(lead.device)
                tokens = lead.patch_tokens(pix)
            # Patch bags depend only on the encoder GEOMETRY (see
            # FeatureCache.region_indices, which keys its memo on exactly that),
            # and geometry is part of the group key — so the whole group shares
            # one conversion. On LVIS that also saves re-decoding every
            # instance's RLE mask once per column.
            for source in (sources if wants_tokens else ()):
                # region_patch_indices returns (indices, localization_miss); the
                # miss flag only ever fires for a *predicted* region_source, and
                # LVIS conditions on GT boxes/masks exclusively, so it is
                # discarded here.
                per_idx = [
                    region_patch_indices(
                        lead, s, i_ins, ins, source=source, mask_threshold=mask_threshold,
                    )[0]
                    for i_ins, ins in enumerate(s.instances)
                ]
                bags[source] = (per_idx,
                                *indices_to_bags(per_idx, [0] * len(per_idx), lead.device))
            for enc in group:
                img_ctx: dict = {}   # per (image, column): value_pool caches a HEAD output
                for source in sources:
                    per_idx, pad, mask, img_zero = bags.get(source, (None, None, None, None))
                    if per_idx is not None:
                        bag_sizes.setdefault((enc.name, source), []).extend(
                            len(ix) for ix in per_idx)
                    for readout in readouts_for(enc, source):
                        if readout in REGION_EMBEDDERS:
                            # Raw image + geometry, never the cached tokens: the
                            # mask conditions the model itself (see the module
                            # docstring of evaluation.dense.region_embedders).
                            feats = embedders[(enc.name, readout)](
                                image, s.instances, use_masks=(source == "mask"),
                            )
                        elif readout == "crop":
                            # NOT shared across the group: crop+resize goes through
                            # global_image_features, i.e. trunk AND head, and the head
                            # is exactly what differs between same-trunk columns.
                            feats = crop_features(enc, tf_of[enc.name], image, s.instances)
                        else:
                            feats = _readout_features(
                                enc, readout, tokens, per_idx, pad, mask, img_zero, img_ctx,
                            )
                        logits = enc.score(feats, txt_of[enc.name])  # (R, 1203)
                        row = READOUT_LABELS[readout]
                        pred_cols = meters[(enc.name, source, row)].update(logits, gt_idx, areas)
                        recs = rec_lists.get((enc.name, source, row))
                        if recs is not None:
                            # id = "<image>#<instance>", the repo-wide join key (see
                            # region_recognition's records / localization.detection_store).
                            # `area` rides along in extra: the LVIS macro bands are a
                            # function of class frequency, but area is what every
                            # small/medium/large breakdown needs and it is not
                            # recoverable from the vocab alone.
                            for r_i in range(len(gt_idx)):
                                recs.append(topk_record(
                                    f"{s.image_id}#{r_i}", logits[r_i], gt_idx[r_i],
                                    topk=predictions_topk,
                                    extra={"area": areas[r_i], "source": source, "readout": row},
                                ))
                        if s_i < viz_examples and readout == "region_pool" and source == sources[0]:
                            viz_preds[(enc.name, str(s.image_id))] = [
                                (s.instances[i].label, vocab[pred_cols[i]], pred_cols[i] == gt_idx[i])
                                for i in range(len(gt_idx))
                            ]
            del tokens, bags   # O(1) token residency: drop before the next group/image

    # -- assemble results -------------------------------------------------
    note = (
        f"Zero-shot classification of GT LVIS regions against the fixed {len(vocab)}-class "
        "vocabulary (CLOC Table-2 protocol). macc_* = macro mean of per-class accuracy "
        "(rare/common/frequent per LVIS `frequency`; rare is the headline). Frozen text "
        "pipeline: per class each synonym is embedded separately with the template "
        f"“{template}” (names normalized: underscores→spaces, parenthetical glosses "
        f"{'KEPT' if keep_parenthetical else 'stripped'}) and the L2-normalized embeddings are "
        "averaged; lowercase + padding='max_length' 64 inside tokenize_text. Frozen region→patch "
        "rule: box = any positive patch overlap (min_overlap=0); mask = patch coverage ≥ "
        f"{mask_threshold} with box fallback; centre-patch fallback guarantees ≥ 1 patch. "
        "top1_small/medium/large = COCO-style area bands on the annotation mask area (micro "
        "within band). Baseline rows share the identical text pipeline and frozen backbone; on "
        "single-head encoders the unconditioned MAP row coincides with region MAP by construction. "
        "The alpha / MaskInversion rows are MODEL-NATIVE readouts: they bypass the "
        "region→patch rule entirely (the region reaches the model as an alpha channel, or "
        "as the target of a per-image test-time optimisation), so they are the only rows "
        "whose conditioning is not the shared patch bag."
    )

    results: list[TaskResult] = []
    for source in sources:
        metrics = {
            f"{enc.name} · {READOUT_LABELS[r]}": meters[(enc.name, source, READOUT_LABELS[r])].compute()
            for enc in encoders for r in readouts_for(enc, source)
        }
        viz_items: list[VizItem] = []
        if source == sources[0]:
            for s in samples[:viz_examples]:
                boxes = [ins.box_xywh_norm for ins in s.instances]
                panel = viz.boxes_overlay(s.load_image(), [(boxes, "#2ca02c", "GT")],
                                          title=f"{len(boxes)} GT region(s)")
                lines = []
                for enc in encoders:
                    rec = viz_preds.get((enc.name, str(s.image_id)), [])
                    shown = ", ".join(
                        f"“{gt}”→“{pred}”{' ✓' if ok else ' ✗'}" for gt, pred, ok in rec[:3]
                    )
                    lines.append(f"<b>{enc.name}</b> (region MAP): {shown}")
                viz_items.append(VizItem(title=f"image {s.image_id}",
                                         caption="<br>".join(lines),
                                         panels=[("GT regions", panel)]))
        results.append(TaskResult("lvis_region_recognition", dataset_label,
                                  metrics, note, viz_items, variant=source))

    hist_note = (
        "Patches-per-region sanity artifact for the frozen region→patch conversion — LVIS is "
        "small-object-heavy and stresses the box/mask→patch-grid step more than any other "
        "benchmark. A large frac_1patch mass means conversion granularity, not the readout, "
        "binds; read it against the size-stratified top1_small/medium/large rows above."
    )
    for source in sources:
        stats = {enc.name: patch_bag_stats(bag_sizes[(enc.name, source)])
                 for enc in encoders if (enc.name, source) in bag_sizes}
        if not stats:
            continue
        panels = []
        seen_geom: set[tuple[int, int]] = set()
        for enc in encoders:
            geom = (enc.image_size, enc.patch_size)
            if geom in seen_geom or (enc.name, source) not in bag_sizes:
                continue  # identical geometry ⇒ identical histogram
            seen_geom.add(geom)
            panels.append((
                f"{enc.image_size}px / {enc.patch_size}px patches",
                _hist_panel(bag_sizes[(enc.name, source)],
                            f"{dataset_label} · {source} bags @{enc.image_size}px"),
            ))
        results.append(TaskResult(
            "lvis_region_recognition", dataset_label, stats, hist_note,
            [VizItem(title=f"patches per region ({source})", caption="", panels=panels)],
            variant=f"{source}-patchhist",
        ))
    return results
