"""FG-OVD fine-grained caption ranking on GT regions — the runner.

For every GT object, pool a region embedding out of the frozen backbone and rank
its POSITIVE caption against that object's hard negatives (attribute-substituted
captions). We report the per-object ranking metrics (median rank, rank@1, a
retrieval ``map`` = mean 1/rank; :mod:`evaluation.dense.fg_ovd.metrics`) per
track and macro-averaged across the requested tracks — the score-sensitive
signal that FG-OVD's COCO-detection mAP throws away under GT boxes (see the
module docstring there).

Two conditioning variants of the region readout can run side by side
(``sources``), reusing the frozen region→patch conversion shared with
``region_recognition`` / ``lvis_region_recognition``:

- ``box``  — GT box → patch bag (any-overlap rule) → conditioned MAP head (the
  FG-OVD protocol's conditioning),
- ``mask`` — PACO instance mask → patch bag (coverage ≥ ``mask_threshold``) →
  conditioned MAP head — a free conditioning-type comparison (PACO ships masks).

Text pipeline (frozen): FG-OVD captions are full descriptive sentences
(*"A soap dispenser with a white plastic cap, a transparent plastic shoulder…"*),
so the default ``template`` is the identity ``"{}"`` — no ``"a photo of"`` wrapper.
Each unique caption in a track is embedded once (batched) and reused across the
track's objects; lowercasing + ``padding="max_length"`` (64) happen inside
``tokenize_text`` as everywhere in the repo. Captions longer than 64 tokens are
truncated by the tokenizer — a handful of the most verbose captions hit this,
noted in the report.

Like ``lvis_region_recognition``, image tensors/tokens are NOT memoized in the
shared :class:`~evaluation.dense.cache.FeatureCache` — a whole-split token cache
is the residency ``_TOKEN_CACHE_MAX_BYTES`` exists to prevent. The scoring loop
is instead **track-outer → sample-outer → encoder-inner**: one image's tokens are
computed once, consumed by every encoder column that shares the backbone's trunk
(:func:`~evaluation.dense.lvis.runner.group_by_shared_trunk`), then dropped —
the reuse a cache would buy, at O(1) token memory. The price is that the track's
caption bank is held for *every* column at once rather than one at a time
(~102 MB per column at the largest track's 22 114 unique captions, D=1152, fp32),
rebuilt per track so nothing accumulates; see :func:`task_fg_ovd_ranking`.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache
from evaluation.dense.fg_ovd.loader import TRACK_DISPLAY, TRACK_ORDER
from evaluation.dense.fg_ovd.metrics import (
    FgOvdRankMeter,
    macro_over_tracks,
    rank_of_positive,
)
from evaluation.dense.geometry import indices_to_bags
# Shared-trunk grouping over the trunk identity evaluation.dense.trunk_sharing
# proves. Currently hosted by the LVIS runner, which carries the memory argument
# in its docstring — see that function's NOTE for its intended home.
from evaluation.dense.lvis.runner import crop_features, group_by_shared_trunk
from evaluation.dense.region_embedders import (
    REGION_EMBEDDERS,
    RegionEmbedOptions,
    build_region_embedders,
)
from evaluation.dense.region_embedders import supports as readout_supported
from evaluation.dense.region_recognition.runner import region_patch_indices
from evaluation.dense.results import TaskResult, VizItem
from evaluation.predictions import topk_record

logger = logging.getLogger(__name__)

_SOURCES = ("box", "mask")
#: Region readouts. This task had NO readout axis — the region embedding was
#: hardwired to the conditioned MAP head — so ``region_pool`` stays the default
#: and its result rows/variants keep their historical names (see ``_variant``),
#: which is what leaves every shipped fg_ovd config's numbers and prediction
#: stores untouched. ``crop`` is the pixel-crop control (LVIS and both refexp
#: protocols already carry it; FG-OVD is the one readout-axis task that did
#: not, which left the paper table's crop rows blank on this benchmark). The
#: rest are model-native conditioning served by
#: :mod:`evaluation.dense.region_embedders`.
#: ``value_pool`` reads the SAME patch bags as the default readout and differs
#: only in how they are pooled (MaskCLIP-zhou / CLIPSelf value pathway instead of
#: the conditioned MAP head), so it costs no extra forward and rides the same
#: trunk group.
_DEFAULT_READOUT = "region_pool"
_CROP_READOUT = "crop"
_VALUE_READOUT = "value_pool"
_READOUTS = (_DEFAULT_READOUT, _CROP_READOUT, _VALUE_READOUT, *REGION_EMBEDDERS)
_TEXT_CHUNK = 256   # caption batch size through the text tower
_CROP_CHUNK = 64    # crop batch size through the vision tower
_VIZ_CHARS = 60     # caption truncation for the viz captions


def _variant(source: str, readout: str) -> str:
    """Result / prediction-cell variant for one ``(source, readout)`` cell.

    The default readout keeps the bare source, so a pre-existing run's
    ``metrics.json`` keys and per-image store paths do not move when the axis is
    added.
    """
    return source if readout == _DEFAULT_READOUT else f"{source}_{readout}"


def _short(text: str) -> str:
    """Truncate a long caption for display in the viz panel captions."""
    text = " ".join(text.split())
    return text if len(text) <= _VIZ_CHARS else text[: _VIZ_CHARS - 1] + "…"


@torch.no_grad()
def encode_captions(encoder, captions: list[str], *, template: str) -> torch.Tensor:
    """Per-caption text embeddings ``(C, D)`` (L2-normalized), template applied.

    Normalizing here makes the returned matrix a plain cosine bank; the runner's
    per-object similarity is then ``region_emb · cand_emb`` up to the calibrated
    scale/bias (rank is invariant to that positive-affine map).
    """
    if "{}" not in template:
        raise ValueError(f"template must contain a '{{}}' placeholder, got {template!r}")
    feats: list[torch.Tensor] = []
    for i in range(0, len(captions), _TEXT_CHUNK):
        chunk = [template.format(c) for c in captions[i : i + _TEXT_CHUNK]]
        feats.append(F.normalize(encoder.text_features(chunk), dim=-1))
    return torch.cat(feats) if feats else torch.empty(0)


def task_fg_ovd_ranking(
    encoders: list,
    samples: list,
    dataset_label: str,
    vocab: list[str],
    *,
    cache: FeatureCache,
    sources: list[str],
    mask_threshold: float,
    template: str,
    readouts: list[str] | None = None,
    viz_examples: int = 4,
    open_predictions=None,
    predictions_topk: int = 5,
    readout_options=None,
) -> list[TaskResult]:
    """Run the FG-OVD caption-ranking matrix → one ``TaskResult`` per (source, readout).

    Each result's table carries a per-track row and a macro-over-tracks row per
    encoder (``"<encoder> · <Track>"`` / ``"<encoder> · macro (N tracks)"``); the
    readout rides in the result VARIANT, so the rows themselves are unchanged.
    ``readouts=None`` means the historical single ``region_pool`` readout.

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). One record per scored *object*, in
    one store per ``(encoder, source, track)`` cell, so a stored run can be
    re-scored per track / per negative-count offline without touching the GPU.
    """
    # -- fail-fast option validation ------------------------------------
    if not sources or any(s not in _SOURCES for s in sources):
        raise ValueError(f"sources must be a non-empty subset of {_SOURCES}, got {sources!r}")
    if "{}" not in template:
        raise ValueError(f"template must contain a '{{}}' placeholder, got {template!r}")
    sources = list(dict.fromkeys(str(s) for s in sources))
    readouts = list(dict.fromkeys(
        str(r) for r in (readouts if readouts else [_DEFAULT_READOUT])))
    unknown = [r for r in readouts if r not in _READOUTS]
    if unknown:
        raise ValueError(f"unknown readout(s) {unknown}; allowed: {list(_READOUTS)}.")

    # Group samples by track, in the canonical display order.
    by_track: dict[str, list] = {}
    for s in samples:
        by_track.setdefault(s.track, []).append(s)
    tracks = [t for t in TRACK_ORDER if t in by_track]
    if not tracks:
        raise ValueError("fg_ovd_ranking: no samples with a known track were loaded.")

    # Per-column readout sets: a column serves the readouts its backbone can
    # (an Alpha-CLIP column only `alpha`, a SigLIP2 column everything else) —
    # the same capability idiom `run_benchmarks` applies per task. A readout NO
    # column can serve raises: a requested readout is a promise of a table.
    readouts_of: dict[str, list[str]] = {
        enc.name: [r for r in readouts if readout_supported(enc, r)] for enc in encoders
    }
    for readout in readouts:
        capable = [e.name for e in encoders if readout in readouts_of[e.name]]
        if not capable:
            raise ValueError(
                f"fg_ovd_ranking readout {readout!r} was requested but none of the "
                f"loaded encoders can serve it ({[e.name for e in encoders]})."
            )
        if len(capable) < len(encoders):
            logger.info("readout %s: %d/%d capable encoder(s) (%s)", readout,
                        len(capable), len(encoders), ", ".join(capable))
    # Built ONCE per (column, readout) — MaskInversion's LeGrad engine costs a
    # text-tower forward to construct. Empty (and free) for the default readout.
    embedders = build_region_embedders(
        encoders, [r for r in readouts if r in REGION_EMBEDDERS],
        options=RegionEmbedOptions.from_config(readout_options, readouts),
        transform_of=cache.transform,
    )
    #: Readouts that need the image's patch tokens (i.e. the trunk forward).
    #: ``crop`` is excluded with the model-native ones: it re-encodes cropped
    #: pixels through the global image path and never reads the trunk's tokens,
    #: so a crop-only column must not pay for the forward.
    token_readouts = {r for r in readouts
                      if r not in REGION_EMBEDDERS and r != _CROP_READOUT}

    # The crop readout is BOX-defined — the crop is taken from the instance's
    # box whether or not a mask exists — so running it under both sources would
    # score the identical embedding twice and publish two rows that can only
    # ever agree. Run it once, under `box` when that source is present (the
    # geometry it actually uses), exactly as the LVIS runner does.
    crop_source = "box" if "box" in sources else sources[0]

    def readouts_for(enc_name: str, source: str) -> list[str]:
        """The readouts column ``enc_name`` actually runs for ``source``."""
        return [r for r in readouts_of[enc_name]
                if r != _CROP_READOUT or source == crop_source]

    # The one (source, readout) cell the viz panels are drawn from: the first
    # pair in declaration order that some column actually runs. Identical to the
    # historical `(sources[0], readouts[0])` whenever that pair runs; the
    # fallback matters only for a crop-only config over `mask`, where crop is
    # served under `box` and the historical pair would draw nothing.
    viz_cell = next(
        ((src, r) for src in sources for r in readouts
         if any(r in readouts_for(e.name, src) for e in encoders)),
        None,
    )

    # (source, readout, track) -> {encoder name -> metrics}
    per_track: dict[tuple[str, str, str], dict[str, dict]] = {}
    viz_records: dict[tuple[str, str], list] = {}  # (enc, image_id) -> [(pos, top1, rank)]

    # Per-object record lists, one per (encoder, source, track) cell. The track
    # belongs in the CELL, not just in `extra`: a track is a reported table ROW
    # (`"<enc> · <Track>"`) and every track has its own caption/negative
    # distribution, so a (encoder, source)-only cell would pool eight
    # differently-hard populations into one store whose aggregate matches no
    # published row. Same shape as the LVIS runner, whose per-readout rows are
    # likewise pushed into the variant. The raw track KEY (not TRACK_DISPLAY) is
    # used: it is the canonical identifier in TRACK_ORDER/TRACK_FILES and is
    # already path-safe. Opened up front so a run that scores zero objects fails
    # loudly at flush rather than silently writing nothing.
    rec_lists: dict[tuple[str, str, str, str], list | None] = {}
    if open_predictions is not None:
        for enc in encoders:
            for source in sources:
                for readout in readouts_for(enc.name, source):
                    for track in tracks:
                        rec_lists[(enc.name, source, readout, track)] = open_predictions(
                            "fg_ovd_ranking", enc.name,
                            variant=f"{_variant(source, readout)}_{track}",
                            # No global vocab: each object is scored against its OWN
                            # candidate list, so the candidates ride on the records.
                            vocab=None,
                        )

    tf_of = {enc.name: cache.transform(enc) for enc in encoders}   # bounded memo
    trunk_groups = group_by_shared_trunk(encoders)

    for track in tracks:
        tsamples = by_track[track]
        caps = sorted({
            c for s in tsamples for ins in s.instances
            for c in ([ins.label, *ins.negatives])
        })
        row_of = {c: i for i, c in enumerate(caps)}
        # Caption banks for EVERY column up front — the loop below is sample-outer
        # (one ViT forward per (trunk, image) instead of per (column, image)), so a
        # per-column bank cannot be built lazily inside it. Cost is n_columns x
        # |caps| x D fp32 for ONE track at a time; the banks are rebuilt per track,
        # so nothing accumulates across the 8 tracks. Measured worst case
        # (1_attributes: 22 114 unique captions, D=1152) is ~102 MB per column,
        # i.e. ~102 MB more resident than the encoder-outer version held — cheap
        # against a ViT-L forward per image per column over the track's ~1.7k
        # images, and three orders of magnitude under the token cache this task
        # deliberately bypasses.
        cap_emb_of = {
            enc.name: encode_captions(enc, caps, template=template) for enc in encoders
        }
        # (column, source, readout) -> meter. Each column still consumes the
        # track's samples in load order, so every meter accumulates exactly the
        # sequence the encoder-outer loop fed it and the rows are bit-identical.
        meters = {(enc.name, src, r): FgOvdRankMeter()
                  for enc in encoders for src in sources for r in readouts_for(enc.name, src)}

        for s_i, s in enumerate(tsamples):
            image = s.load_image()
            for group in trunk_groups:
                lead = group[0]
                # A group serving only model-native readouts (an Alpha-CLIP
                # column: alpha conditions the PATCH EMBEDDING, so its forward is
                # per-region and its tokens are never read) needs neither the
                # trunk forward nor the bag conversion.
                wants_tokens = any(r in token_readouts
                                   for enc in group for r in readouts_of[enc.name])
                tokens = None
                # Patch bags depend only on encoder GEOMETRY, which is part of the
                # group key, so one conversion serves the whole group.
                bags: dict[str, tuple] = {}
                if wants_tokens:
                    pix = tf_of[lead.name](image).unsqueeze(0).to(lead.device)
                    tokens = lead.patch_tokens(pix)
                for source in (sources if wants_tokens else ()):
                    # region_patch_indices returns (indices, localization_miss);
                    # the miss flag only ever fires for a *predicted*
                    # region_source, and FG-OVD conditions on GT boxes/masks
                    # exclusively, so it is discarded here.
                    per_idx = [
                        region_patch_indices(
                            lead, s, i_ins, ins, source=source, mask_threshold=mask_threshold,
                        )[0]
                        for i_ins, ins in enumerate(s.instances)
                    ]
                    bags[source] = indices_to_bags(per_idx, [0] * len(per_idx), lead.device)
                for enc in group:
                    cap_emb = cap_emb_of[enc.name]
                    for source, readout in [
                        (src, r) for src in sources for r in readouts_for(enc.name, src)
                    ]:
                        if readout in REGION_EMBEDDERS:
                            # Raw image + geometry, never the cached tokens (see
                            # evaluation.dense.region_embedders).
                            feats = embedders[(enc.name, readout)](
                                image, s.instances, use_masks=(source == "mask"),
                            )
                        elif readout == _CROP_READOUT:
                            # NOT shared across the trunk group: crop+resize goes
                            # through each column's OWN global image path, on its
                            # own eval transform, so the group's cached tokens are
                            # irrelevant here. Shared with the LVIS runner so the
                            # crop row means the same thing on both benchmarks.
                            feats = crop_features(
                                enc, tf_of[enc.name], image, s.instances)
                        else:
                            pad, mask, img_zero = bags[source]
                            pool = (enc.value_region_pool
                                    if readout == _VALUE_READOUT else enc.region_pool)
                            feats = pool(tokens, pad, mask, img_zero)  # (R, D)
                        for i, ins in enumerate(s.instances):
                            cand = [ins.label, *ins.negatives]
                            cand_emb = cap_emb[[row_of[c] for c in cand]]         # (n_cand, D)
                            # .cpu(): rank_of_positive/torch.argmax below run on the
                            # host, and np.asarray() cannot convert a CUDA tensor —
                            # the GPU path (documented full FG-OVD run) crashes without this.
                            sims = enc.score(feats[i : i + 1], cand_emb)[0].cpu()  # (n_cand,)
                            rank = rank_of_positive(sims)
                            meters[(enc.name, source, readout)].add(rank, len(ins.negatives))
                            recs = rec_lists.get((enc.name, source, readout, track))
                            if recs is not None:
                                # id = "<track>:<coco_image>#<object>", the repo-wide
                                # join key (image_id is already track-namespaced).
                                # target=0: `cand` is [positive, *negatives] and
                                # rank_of_positive reads the positive at index 0.
                                # `candidates` is stored in full because there is no
                                # global vocab in the meta — without the strings
                                # topk_idx is uninterpretable, and "WHICH
                                # attribute-substituted negative outscored the
                                # positive" is the only question a per-object FG-OVD
                                # store exists to answer. Bounded: ≤ 10 negatives per
                                # object, and the sink is opt-in.
                                recs.append(topk_record(
                                    f"{s.image_id}#{i}", sims, 0,
                                    topk=predictions_topk, candidates=cand,
                                    # `rank` is stored, not recomputed: topk_record
                                    # keeps only the k best scores, so a rank deeper
                                    # than k is NOT recoverable from the record and
                                    # median_rank/mean_rank would silently shift.
                                    # n_negatives is what the meter buckets by.
                                    extra={"rank": rank, "n_negatives": len(ins.negatives),
                                           "track": track, "source": source,
                                           "readout": readout},
                                ))
                            if ((source, readout) == viz_cell
                                    and track == tracks[0] and s_i < viz_examples):
                                top = cand[int(torch.argmax(sims).item())]
                                viz_records.setdefault((enc.name, s.image_id), []).append(
                                    (ins.label, top, rank)
                                )
                del tokens, bags   # O(1) token residency: drop before the next group/image
        for source in sources:
            for readout in readouts:
                cell = per_track.setdefault((source, readout, track), {})
                for enc in encoders:
                    if readout in readouts_for(enc.name, source):
                        cell[enc.name] = meters[(enc.name, source, readout)].compute()

    # -- assemble results: one table per (source, readout) ----------------
    note = _note(dataset_label, tracks, sources, mask_threshold, template)
    results: list[TaskResult] = []
    for source in sources:
        for readout in readouts:
            metrics: dict[str, dict] = {}
            for enc in encoders:
                if readout not in readouts_for(enc.name, source):
                    continue
                enc_per_track = {t: per_track[(source, readout, t)][enc.name] for t in tracks}
                for t in tracks:
                    metrics[f"{enc.name} · {TRACK_DISPLAY[t]}"] = enc_per_track[t]
                metrics[f"{enc.name} · macro ({len(tracks)} tracks)"] = (
                    macro_over_tracks(enc_per_track))
            # No column ran this cell — `crop` under the non-crop source is the
            # only way to get here (it is box-defined and scored once). Emitting
            # an empty table would publish a row that reads as "measured, zero"
            # rather than "not applicable", so the cell is dropped entirely.
            if not metrics:
                continue
            viz_items = (
                _viz(by_track[tracks[0]], encoders, viz_records, source)
                if (source, readout) == viz_cell else []
            )
            results.append(TaskResult(
                "fg_ovd_ranking", dataset_label, metrics, note, viz_items,
                variant=_variant(source, readout),
            ))
    return results


def _note(dataset_label, tracks, sources, mask_threshold, template) -> str:
    return (
        f"Fine-grained caption ranking on GT regions (FG-OVD, {len(tracks)} tracks). "
        "For each object the region embedding (conditioned MAP head) ranks its POSITIVE "
        "caption against its hard negatives (attribute-substituted captions); "
        "rank = 1 + #{negatives scoring ≥ the positive} (ties pessimistic, as in FG-OVD's "
        "ranks.py, positive at index 0). median_rank (headline; 1 = perfect) / rank@1 "
        "(positive outranks every negative) / mean_rank; map = mean per-object retrieval "
        "AP with the positive as the sole relevant item (= mean 1/rank), the score-sensitive "
        "stand-in for FG-OVD's headline mAP. The `macro (N tracks)` row is the unweighted mean "
        "over tracks. Frozen region→patch rule: box = any positive patch overlap; mask = patch "
        f"coverage ≥ {mask_threshold} (box fallback). Text: caption embedded directly with "
        f"template “{template}” (no synonym averaging; lowercase + max_length 64 in tokenize_text — "
        "the most verbose captions are truncated). "
        "CAVEAT: FG-OVD's leaderboard metric is COCO-detection mAP, which is DEGENERATE here "
        "(=1.0): the hard-negative categories have instance_count 0 (never GT), so under GT boxes "
        "every positive is a lone true positive. A leaderboard-comparable mAP needs a detection "
        "stage (objectness boxes + NMS), not GT-box ranking — out of scope for this task."
    )


def _viz(track_samples, encoders, viz_records, source) -> list[VizItem]:
    """GT-box overlay + per-encoder (positive → top-1 caption, rank) lines.

    Only the first-track samples for which ranks were recorded (the first
    ``viz_examples`` images, box source) produce a panel.
    """
    items: list[VizItem] = []
    for s in track_samples:
        if not any((enc.name, s.image_id) in viz_records for enc in encoders):
            continue
        boxes = [ins.box_xywh_norm for ins in s.instances]
        panel = viz.boxes_overlay(s.load_image(), [(boxes, "#2ca02c", "GT")],
                                  title=f"{len(boxes)} GT object(s)")
        lines = []
        for enc in encoders:
            rec = viz_records.get((enc.name, s.image_id), [])
            shown = "<br>".join(
                f"“{_short(pos)}” → “{_short(top)}” (rank {rank}){' ✓' if rank == 1 else ''}"
                for pos, top, rank in rec[:3]
            )
            lines.append(f"<b>{enc.name}</b>:<br>{shown}")
        items.append(VizItem(title=f"{s.image_id}", caption="<br>".join(lines),
                             panels=[("GT regions", panel)]))
    return items
