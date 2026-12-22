"""Protocol B — GT-mask class retrieval (MaskInversion protocol).

Pool each GT-masked region (the union mask of one class present in the image)
through the attention-pooling head and rank it against the FULL dataset
vocabulary; report top-1/5/10. No proposals, no pasting — this isolates
region-embedding quality from mask generation, which is why it runs first as
the smoke test for Protocol A (weak B ⇒ A cannot be strong; strong B + weak A
⇒ the problem is proposals/pasting, not the embedding).

Documented deviation from MaskInversion: query regions are per-class union
masks derived from the semantic maps (PASCAL-Context has no instance masks;
using the same construction on VOC keeps the two benchmarks identical in
protocol). Ranking scores are the calibrated SigLIP logits — a monotone
transform of cosine, so ranks are unchanged.

**Readout axis.** The region embedding was hardwired to the conditioned MAP
head; ``readouts`` opens the same axis the other three readout-axis tasks carry
(refexp, LVIS, FG-OVD), so the paper table's ``crop`` and Alpha-CLIP ``alpha``
rows can be filled on this benchmark too. ``region_pool`` stays the default and
keeps its bare metric-key spelling, so no shipped config's numbers or metric
keys move. The non-default readouts are driven from region GEOMETRY rather than
the patch bag, which is why this module derives a
:class:`~datasets.instances.GTInstance` per class-union mask (see
:func:`_class_regions`) — the readouts then come from
:mod:`evaluation.dense.region_embedders` and LVIS's ``crop_features``,
imported rather than re-spelled, so a crop row means the same thing here as on
LVIS.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from datasets.instances import GTInstance
from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.geometry import indices_to_bags
from evaluation.dense.lvis.runner import READOUT_LABELS, crop_features
from evaluation.dense.ovseg.data import SegSample
from evaluation.dense.ovseg.miou import mask_to_grid_indices
from evaluation.dense.ovseg.vocab import (
    collapse_queries_to_classes,
    encode_queries,
    load_vocab,
)
from evaluation.dense.region_embedders import (
    REGION_EMBEDDERS,
    RegionEmbedOptions,
    build_region_embedders,
)
from evaluation.dense.region_embedders import supports as readout_supported
from evaluation.dense.results import TaskResult, VizItem
from evaluation.predictions import topk_record

logger = logging.getLogger(__name__)

_TOP_KS = (1, 5, 10)
#: The readouts this task can serve. Spellings and display labels are LVIS's, so
#: one model x readout lands on ONE row of the paper table across both benchmarks.
#: ``value_pool`` pools the SAME per-class union-mask bags as the default
#: readout, through the value pathway instead of the MAP head — no extra forward,
#: no geometry, so it rides the cached tokens like ``region_pool`` does.
_DEFAULT_READOUT = "region_pool"
_CROP_READOUT = "crop"
_VALUE_READOUT = "value_pool"
_READOUTS = (_DEFAULT_READOUT, _CROP_READOUT, _VALUE_READOUT, *REGION_EMBEDDERS)


def _metric_key(enc_name: str, readout: str) -> str:
    """Result-table row for one ``(column, readout)`` cell.

    The default readout keeps the BARE encoder name, which is how every
    pre-existing ``metrics.json`` of this task spells it — the unified report
    reads the readout out of the ``" · "`` suffix and falls back to the default
    when there is none, so keeping the bare spelling leaves already-published
    ovseg cells exactly where they are.
    """
    return (enc_name if readout == _DEFAULT_READOUT
            else f"{enc_name} · {READOUT_LABELS[readout]}")


def _class_regions(lbl: np.ndarray, present: list[int], vocab, image) -> list[GTInstance]:
    """One :class:`GTInstance` per present class: its union mask + tight box.

    The geometry-driven readouts (``crop`` and everything in
    ``REGION_EMBEDDERS``) consume region OBJECTS, not the patch bags Protocol B
    builds — they need a box to cut pixels from and a mask to paint an alpha
    channel with. This is the one place the semantic label map is turned into
    that shape.

    The label map and the image must agree on aspect, or a normalised box
    computed on one frame would address a different area of the other. They are
    the same picture (the derived PNGs are decoded at the pixelmap's own size),
    so a mismatch means a corrupt or mis-paired derived map — raise rather than
    silently publish a mis-cropped number.
    """
    h, w = lbl.shape
    iw, ih = image.size
    if abs(w / h - iw / ih) > 1e-3:
        raise ValueError(
            f"label map {w}x{h} and image {iw}x{ih} disagree on aspect ratio — the "
            "normalised region boxes would address different areas of the two frames. "
            "Check the derived-PNG cache for this benchmark."
        )
    regions: list[GTInstance] = []
    for c in present:
        m = lbl == c
        ys, xs = np.nonzero(m)          # `present` comes from np.unique(lbl): never empty
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        regions.append(GTInstance(
            label=vocab.class_names[c],
            box_xywh_norm=(x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h),
            mask=m,
        ))
    return regions


def task_seg_gtmask_retrieval(
    encoders: list,
    samples: list[SegSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    mask_threshold: float = 0.0,
    readouts: list[str] | None = None,
    viz_examples: int = 4,
    open_predictions=None,
    predictions_topk: int = 5,
    readout_options=None,
) -> TaskResult:
    """Rank every GT class region of every image against the full vocabulary.

    ``readouts=None`` means the historical single ``region_pool`` readout. A
    column only runs the readouts its backbone can serve (an Alpha-CLIP column
    only ``alpha``); a readout NO column can serve raises, because a requested
    readout is a promise of a table row.

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). One classification-shaped record per
    scored *GT region*, one store per (encoder, readout): the aggregate row here is
    a mean over regions, so a stored cell re-scores per class / per image offline
    without touching the GPU.
    """
    readouts = list(dict.fromkeys(
        str(r) for r in (readouts if readouts else [_DEFAULT_READOUT])))
    unknown = [r for r in readouts if r not in _READOUTS]
    if unknown:
        raise ValueError(f"unknown readout(s) {unknown}; allowed: {list(_READOUTS)}.")

    # Per-column readout sets — the same capability idiom the other readout-axis
    # runners apply. A readout no column can serve is a config error, not a
    # silently missing row.
    readouts_of: dict[str, list[str]] = {
        enc.name: [r for r in readouts if readout_supported(enc, r)] for enc in encoders
    }
    for readout in readouts:
        capable = [e.name for e in encoders if readout in readouts_of[e.name]]
        if not capable:
            raise ValueError(
                f"seg_gtmask_retrieval readout {readout!r} was requested but none of "
                f"the loaded encoders can serve it ({[e.name for e in encoders]})."
            )
        if len(capable) < len(encoders):
            logger.info("readout %s: %d/%d capable encoder(s) (%s)", readout,
                        len(capable), len(encoders), ", ".join(capable))
    # Built ONCE per (column, readout) — MaskInversion's LeGrad engine costs a
    # text-tower forward to construct. Empty (and free) when only the default
    # readout was asked for, i.e. for every pre-existing config.
    embedders = build_region_embedders(
        encoders, [r for r in readouts if r in REGION_EMBEDDERS],
        options=RegionEmbedOptions.from_config(readout_options, readouts),
        transform_of=cache.transform,
    )
    #: Readouts driven by region GEOMETRY rather than the patch bag. Only these
    #: need the per-class union masks turned into region objects, so a
    #: default-only run pays nothing for the conversion.
    geom_readouts = {r for r in readouts if r in REGION_EMBEDDERS or r == _CROP_READOUT}

    vocab = load_vocab(samples[0].benchmark)
    ncls = vocab.num_classes
    metrics: dict[str, dict[str, float]] = {}
    example_rows: dict[str, dict[str, list]] = {}
    # One cell per (encoder, readout). Opened up front, like the LVIS runner, so
    # a run that scores zero regions reports an empty cell at flush instead of
    # silently never opening one.
    rec_lists: dict[tuple[str, str], list | None] = {}
    if open_predictions is not None:
        for enc in encoders:
            for readout in readouts_of[enc.name]:
                # The default readout passes NO variant, so the sink's own
                # default names the cell and an existing store path does not
                # move; only the added readouts get a variant of their own.
                kw = {} if readout == _DEFAULT_READOUT else {"variant": readout}
                rec_lists[(enc.name, readout)] = open_predictions(
                    "seg_gtmask_retrieval", enc.name,
                    vocab=list(vocab.class_names), **kw,
                )

    for enc in encoders:
        emb = text_embedder(enc)
        txt = encode_queries(enc, vocab, emb)  # (Q, D)
        g = enc.grid_size
        tf = cache.transform(enc)
        # Per (readout) accumulators — one independent scoreboard each, so the
        # rows of one column are computed over exactly the same region sequence.
        hits = {r: {k: 0 for k in _TOP_KS} for r in readouts_of[enc.name]}
        per_class_hits = {r: np.zeros(ncls) for r in readouts_of[enc.name]}
        per_class_total = {r: np.zeros(ncls) for r in readouts_of[enc.name]}
        n_regions = dict.fromkeys(readouts_of[enc.name], 0)
        example_rows[enc.name] = {}

        for s in samples:
            lbl = s.label_map()
            present = [int(c) for c in np.unique(lbl) if c != 255]
            # On background benchmarks class 0 is "everything else", not an
            # object category — exclude it from the query-region set.
            if vocab.has_background:
                present = [c for c in present if c != 0]
            if not present:
                continue
            # Loaded once per image and shared by every geometry-driven readout
            # (the crop re-encode and the model-native embedders both take raw
            # pixels); untouched when only region_pool runs.
            image = regions = None
            if geom_readouts & set(readouts_of[enc.name]):
                image = cache.image(s)
                regions = _class_regions(lbl, present, vocab, image)

            for readout in readouts_of[enc.name]:
                if readout in REGION_EMBEDDERS:
                    # Raw image + geometry, never the cached tokens (see
                    # evaluation.dense.region_embedders). use_masks=True: this
                    # protocol's region IS the union mask — its box is only the
                    # crop rectangle, never the conditioning.
                    sem = embedders[(enc.name, readout)](image, regions, use_masks=True)
                elif readout == _CROP_READOUT:
                    sem = crop_features(enc, tf, image, regions)
                else:
                    bags = [mask_to_grid_indices(lbl == c, g, g, mask_threshold)
                            for c in present]
                    tokens = cache.tokens(enc, s)
                    pad, mask, img_idx = indices_to_bags(bags, [0] * len(bags), enc.device)
                    pool = (enc.value_region_pool
                            if readout == _VALUE_READOUT else enc.region_pool)
                    sem = pool(tokens, pad, mask, img_idx)                    # (R, D)
                scores = collapse_queries_to_classes(enc.score(sem, txt), vocab)  # (R, C)
                ranks = (scores > scores.gather(1, torch.tensor(
                    present, device=scores.device).view(-1, 1))).sum(dim=1)  # 0 = top-1
                rows = []
                recs = rec_lists.get((enc.name, readout))
                for i, c in enumerate(present):
                    r = int(ranks[i])
                    for k in _TOP_KS:
                        hits[readout][k] += int(r < k)
                    per_class_total[readout][c] += 1
                    per_class_hits[readout][c] += int(r < 1)
                    n_regions[readout] += 1
                    pred = int(scores[i].argmax())
                    rows.append((vocab.class_names[c], vocab.class_names[pred], r + 1))
                    if recs is not None:
                        # id = "<image>#<mask index>", the repo-wide region join key.
                        # The stored top-k is `predictions_topk` wide but the headline
                        # metric goes to top-10, so the true class's `rank` (1-based,
                        # as in the viz rows) rides along in extra — it is the one
                        # number the truncated score vector cannot reproduce.
                        recs.append(topk_record(
                            f"{s.image_id}#{i}", scores[i], c, topk=predictions_topk,
                            extra={"rank": r + 1, "readout": readout},
                        ))
                # Viz lines come from the FIRST readout the column runs, so the
                # panel keeps showing one line per encoder rather than one per
                # (encoder, readout).
                if readout == readouts_of[enc.name][0]:
                    example_rows[enc.name][s.image_id] = rows

        for readout in readouts_of[enc.name]:
            seen = per_class_total[readout] > 0
            metrics[_metric_key(enc.name, readout)] = {
                **{f"top{k}": hits[readout][k] / max(n_regions[readout], 1)
                   for k in _TOP_KS},
                "macro_top1": float(np.mean(
                    per_class_hits[readout][seen] / per_class_total[readout][seen]
                )) if seen.any() else 0.0,
                "n_regions": float(n_regions[readout]),
                "n_classes": float(ncls),
            }

    viz_items: list[VizItem] = []
    for s in samples[:viz_examples]:
        lbl = s.label_map()
        fg = (lbl != 255) if not vocab.has_background else ((lbl != 255) & (lbl != 0))
        panel = viz.mask_overlay(cache.image(s), fg, title="GT foreground")
        lines = []
        for enc in encoders:
            rows = example_rows.get(enc.name, {}).get(s.image_id, [])
            shown = ", ".join(f"“{gt}”→“{pred}” (rank {r})" for gt, pred, r in rows[:4])
            lines.append(f"<b>{enc.name}</b>: {shown}")
        viz_items.append(VizItem(title=f"image {s.image_id}",
                                 caption="<br>".join(lines),
                                 panels=[("GT classes", panel)]))

    readout_note = "" if readouts == [_DEFAULT_READOUT] else (
        " Readout rows (` · ` suffix) share this protocol and differ only in how the "
        f"region embedding is produced: {', '.join(READOUT_LABELS[r] for r in readouts)}."
    )
    note = (
        f"MaskInversion-style GT-mask class retrieval over the {vocab.name} vocabulary "
        f"({ncls} classes; template “This is a photo of {{}}.”, no ensemble). Regions are "
        "per-class union masks pooled through the attention head "
        f"(mask→patch coverage > {mask_threshold}); topK = fraction of regions whose true "
        "class ranks in the best K; macro_top1 averages per-class top-1 over classes seen. "
        "No proposals, no pasting — Protocol A's embedding-quality smoke test."
        f"{readout_note}"
    )
    return TaskResult("seg_gtmask_retrieval", dataset_label, metrics, note, viz_items)
