"""Backbone-agnostic refinement of LLM-predicted boxes into instance masks.

The API annotations carry an LLM-predicted ``bounding_box`` and ``anchor_point``
per object. The box is often loose or wrong, which hurts region-sensitive
training. This module turns that weak box into precise instance mask(s) by
prompting a segmentation backbone (SAM3, see :mod:`localization.sam3`) with the
object's *name*, using the LLM box + anchor only to **disambiguate / verify**
which returned instances belong to the object.

Prompt strategy
---------------
A text query returns *every* instance of the concept in the image, so we only
need one query per unique prompt — :func:`prompts_for` controls which prompts an
object contributes:

* ``"basic"`` (default for the preprocessing run) — the single ``basic_label``.
* ``"cascade"`` — the full fine→coarse ladder (``basic`` → finer → coarser →
  ``brief_description``), tried in order with early-accept. Kept here and
  exercised by the demo; not yet wired into the batch export. See
  :func:`build_prompts`.

Selection
---------
* **Single instance** (``count == 1``): keep the one best-scoring candidate
  (composite of IoU-with-box, anchor-inside, SAM confidence); fall back to the
  LLM box if nothing clears the acceptance bar.
* **Crowd / multi-instance** (``count > 1``): the LLM box bounds a *cluster*.
  Keep every returned instance that sits inside that box (mask-precision ≥
  ``crowd_overlap_min``), NMS only to drop exact duplicates, and report the
  **union** of the kept instance boxes as the refined extent — plus the full
  list of instance masks. (``objects_parts_structured`` has no explicit
  ``iscrowd`` flag; ``count`` is the multiplicity signal.)

Why not pure IoU with the LLM box? The box is exactly the signal we distrust.
The anchor point is usually more reliable than the box extent, so it gets its
own term and a separate (softer) acceptance path. SAM confidence breaks ties.

All geometry is in original image pixel space, boxes are xyxy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from datasets.api_schema.objects_parts_structured.types import ObjectAnnotation
from util.mask_ops import mask_iou  # noqa: F401 — re-exported via localization/__init__


# ---------------------------------------------------------------------------
# Geometry helpers (original pixel space, xyxy)
# ---------------------------------------------------------------------------

def box_to_mask(box: tuple[int, int, int, int], h: int, w: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    m = np.zeros((h, w), dtype=bool)
    m[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
    return m


# Box-vs-box is the fair overlap for "does the SAM detection agree with the
# LLM box" — comparing a *mask* against a filled box (see :func:`mask_box_iou`)
# underestimates overlap for any non-rectangular object. Re-exported here for
# the existing refine-side importers.
from util.boxes import boxes_iou  # noqa: F401  (re-export)


def mask_box_iou(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """IoU between a mask and an axis-aligned box treated as a mask.

    Retained for reference/diagnostics; selection uses :func:`boxes_iou` on the
    mask's tight bbox instead, which is not penalised by mask shape.
    """
    bm = box_to_mask(box, *mask.shape)
    inter = np.logical_and(mask, bm).sum()
    union = np.logical_or(mask, bm).sum()
    return float(inter) / float(union) if union else 0.0


def box_recall(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Fraction of the LLM box covered by the mask (inter / box_area)."""
    bm = box_to_mask(box, *mask.shape)
    box_area = bm.sum()
    if not box_area:
        return 0.0
    return float(np.logical_and(mask, bm).sum()) / float(box_area)


def mask_precision(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Fraction of the mask inside the LLM box (inter / mask_area).

    High precision + lower IoU is the signature of a *loose* LLM box that
    correctly contains a tight SAM mask — a localization win IoU alone misses.
    It is also the natural "does this instance belong inside the crowd box" test.
    """
    mask_area = mask.sum()
    if not mask_area:
        return 0.0
    bm = box_to_mask(box, *mask.shape)
    return float(np.logical_and(mask, bm).sum()) / float(mask_area)


def anchor_inside(mask: np.ndarray, anchor: tuple[int, int]) -> bool:
    h, w = mask.shape
    ax = min(max(anchor[0], 0), w - 1)
    ay = min(max(anchor[1], 0), h - 1)
    return bool(mask[ay, ax])


def union_box(boxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    """Smallest axis-aligned box enclosing all *boxes* (xyxy)."""
    xs1, ys1, xs2, ys2 = zip(*boxes)
    return (min(xs1), min(ys1), max(xs2), max(ys2))


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompts(obj: ObjectAnnotation) -> list[tuple[str, str]]:
    """Ordered ``(prompt_text, level_tag)`` pairs, specific → general.

    basic → finer (most specific) → coarser (nearest first) → brief_description.
    Duplicates removed, order preserved. Used by the ``"cascade"`` strategy.
    """
    pairs: list[tuple[str, str]] = [(obj.basic_label, "basic")]
    if obj.hierarchy is not None:
        for lc in obj.hierarchy.finer_levels:
            pairs.append((lc.label, "finer"))
        for lc in reversed(obj.hierarchy.coarser_levels):
            pairs.append((lc.label, "coarser"))
    if obj.brief_description:
        pairs.append((obj.brief_description, "brief"))

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for text, tag in pairs:
        key = text.strip().lower()
        if text and key not in seen:
            seen.add(key)
            out.append((text, tag))
    return out


def prompts_for(obj: ObjectAnnotation, strategy: str = "basic") -> list[tuple[str, str]]:
    """``(prompt_text, level_tag)`` pairs an object contributes under *strategy*.

    ``"basic"`` → just ``[(basic_label, "basic")]``; ``"cascade"`` →
    :func:`build_prompts`. Raises on an unknown strategy (fail fast).
    """
    if strategy == "basic":
        return [(obj.basic_label, "basic")] if obj.basic_label else []
    if strategy == "cascade":
        return build_prompts(obj)
    raise ValueError(f"Unknown refinement strategy {strategy!r} (expected 'basic' or 'cascade').")


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    sam_score: float
    prompt: str
    level: str
    iou: float            # box-vs-box IoU: SAM tight bbox vs LLM box
    box_recall: float
    mask_precision: float
    anchor_inside: bool
    select_score: float


@dataclass
class LocalizationResult:
    object_id: int
    basic_label: str
    llm_box: tuple[int, int, int, int]
    anchor: tuple[int, int]
    source: str                      # "sam" | "sam_box" | "llm_fallback"
    chosen: Candidate | None         # primary instance (highest select_score)
    prompts_tried: list[str]
    count: int = 1                   # LLM-reported instance count for this object
    instances: list[Candidate] = field(default_factory=list)  # all kept masks
    all_candidates: list[Candidate] = field(default_factory=list)
    # On an llm_fallback, the best-scoring candidate we saw but did NOT accept
    # (off-box / sub-threshold). Kept for inspection/recovery; None when accepted.
    rejected: Candidate | None = None

    @property
    def is_crowd(self) -> bool:
        """True when the LLM reports a multi-instance object (``count > 1``)."""
        return self.count > 1

    @property
    def final_box(self) -> tuple[int, int, int, int]:
        """Refined extent: union of kept instances for a crowd, else the best
        instance box; the LLM box when nothing was localized."""
        if not self.instances:
            return self.chosen.bbox if self.chosen is not None else self.llm_box
        if self.is_crowd:
            return union_box([inst.bbox for inst in self.instances])
        return self.chosen.bbox if self.chosen is not None else self.instances[0].bbox


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RefineConfig:
    sam_threshold: float = 0.4       # SAM instance-confidence floor
    sam_mask_threshold: float = 0.5  # pixel mask binarization
    accept_iou: float = 0.5          # accept on IoU alone
    accept_iou_anchor: float = 0.25  # softer IoU bar when anchor is inside mask
    w_iou: float = 0.5
    w_anchor: float = 0.35
    w_sam: float = 0.15
    max_candidates_kept: int = 5     # for inspection/report
    max_instances: int = 10          # cap on masks kept for a crowd/multi object
    nms_iou: float = 0.5             # mask-mask IoU above which instances merge
    crowd_overlap_min: float = 0.5   # min mask-precision-in-box to keep a crowd member


# ---------------------------------------------------------------------------
# Scoring + selection
# ---------------------------------------------------------------------------

def _score_candidate(
    seg: dict,
    llm_box: tuple[int, int, int, int],
    anchor: tuple[int, int],
    prompt: str,
    level: str,
    cfg: RefineConfig,
) -> Candidate:
    mask = seg["mask"]
    iou = boxes_iou(seg["bbox"], llm_box)   # SAM tight bbox vs LLM box (box-vs-box)
    rec = box_recall(mask, llm_box)
    prec = mask_precision(mask, llm_box)
    inside = anchor_inside(mask, anchor)
    select = cfg.w_iou * iou + cfg.w_anchor * (1.0 if inside else 0.0) + cfg.w_sam * seg["score"]
    return Candidate(
        mask=mask,
        bbox=seg["bbox"],
        sam_score=seg["score"],
        prompt=prompt,
        level=level,
        iou=iou,
        box_recall=rec,
        mask_precision=prec,
        anchor_inside=inside,
        select_score=select,
    )


def _accepts(cand: Candidate, cfg: RefineConfig) -> bool:
    if cand.iou >= cfg.accept_iou:
        return True
    return cand.anchor_inside and cand.iou >= cfg.accept_iou_anchor


def _nms_masks(cands: list[Candidate], iou_thr: float) -> list[Candidate]:
    """Greedy mask-NMS: keep high-score candidates, drop near-duplicate overlaps.

    Input is ranked best-first; a candidate is dropped if it overlaps an
    already-kept one above *iou_thr* (same physical instance found twice).
    """
    kept: list[Candidate] = []
    for c in cands:
        if all(mask_iou(c.mask, k.mask) <= iou_thr for k in kept):
            kept.append(c)
    return kept


def _select(
    cands: list[Candidate],
    *,
    count: int,
    cfg: RefineConfig,
) -> tuple[Candidate | None, list[Candidate]]:
    """Pick the primary candidate and the kept-instance list from *cands*.

    Single (``count <= 1``): the best by select score (the caller decides via
    :func:`_accepts` whether to stop the cascade).
    Crowd (``count > 1``): every candidate inside the box (mask-precision ≥
    ``crowd_overlap_min``), NMS-deduped and capped at ``max_instances`` — the
    LLM ``count`` is an unreliable estimate for crowds, so it does not cap the
    kept set. Ranked best-first; the primary is the top-scoring kept instance.
    When no candidate sits inside the box, returns ``(None, [])`` — treated as
    "not localized" so the caller falls back to the LLM box, consistent with a
    single-instance object that never clears :func:`_accepts`.
    """
    if not cands:
        return None, []
    ranked = sorted(cands, key=lambda c: c.select_score, reverse=True)
    if count <= 1:
        return ranked[0], [ranked[0]]
    members = [c for c in ranked if c.mask_precision >= cfg.crowd_overlap_min]
    if not members:
        # No instance sits inside the box: don't serialize an off-cluster mask as
        # the crowd. Report "not localized" and let the caller fall back to the
        # LLM box (same policy as a single-instance object that fails _accepts).
        return None, []
    kept = _nms_masks(members, cfg.nms_iou)[: cfg.max_instances]
    return kept[0], kept


class _ObjState:
    """Per-object cascade accumulator shared by the lazy and staged drivers.

    Holds the object's pixel box/anchor and the running best candidate /
    instances as prompts are scored in cascade order. :meth:`step` scores one
    prompt's segments and reports whether the object is now resolved (so the
    caller can stop climbing); :meth:`result` builds the final
    :class:`LocalizationResult`.
    """

    def __init__(self, obj: ObjectAnnotation, image_size: tuple[int, int], count: int):
        w, h = image_size
        self.obj = obj
        self.llm_box = obj.box_pixels(w, h)
        self.anchor = obj.anchor_pixels(w, h)
        self.count = count
        self.early = count <= 1     # single-instance objects early-accept
        self.tried: list[str] = []
        self.collected: list[Candidate] = []
        self.best: Candidate | None = None
        self.instances: list[Candidate] = []
        self.rejected_best: Candidate | None = None   # best seen, accepted or not
        self.accepted = False       # a candidate actually cleared the bar
        self.resolved = False

    def step(self, text: str, level: str, segs: list[dict], cfg: RefineConfig) -> bool:
        """Score *segs* for prompt *text*; update best/instances. Returns True
        when the object is resolved (single: cleared the accept bar; crowd: this
        prompt returned anything)."""
        self.tried.append(text)
        cands = [_score_candidate(s, self.llm_box, self.anchor, text, level, cfg) for s in segs]
        self.collected.extend(cands)
        if not cands:
            return False
        # Track the single best-scoring candidate seen (any prompt, in-box or
        # not) so a fallback can still report what SAM came closest with.
        top = max(cands, key=lambda c: c.select_score)
        if self.rejected_best is None or top.select_score > self.rejected_best.select_score:
            self.rejected_best = top
        local_best, local_kept = _select(cands, count=self.count, cfg=cfg)
        if local_best is not None and (self.best is None or local_best.select_score > self.best.select_score):
            self.best, self.instances = local_best, local_kept
        if not self.early:
            # crowd: resolved by the first prompt that yields any in-box member
            # (_select returns None when only off-box masks came back). If none
            # are in-box, keep climbing — then llm_fallback if nothing ever lands.
            if local_best is None:
                return False
            self.accepted = True
            self.resolved = True
            return True
        if local_best is not None and _accepts(local_best, cfg):
            self.best, self.instances = local_best, local_kept
            self.accepted = True
            self.resolved = True
            return True
        return False

    def result(self, cfg: RefineConfig) -> LocalizationResult:
        self.collected.sort(key=lambda c: c.select_score, reverse=True)
        # Only emit a SAM refinement when a candidate actually cleared the bar
        # (single-instance: _accepts; crowd: any in-box member). A running-best
        # that never passed _accepts must NOT be serialized as source="sam" — it
        # would replace the LLM box with an off-object mask. Fall back to the LLM
        # box instead, keeping the rejected candidates only in all_candidates for
        # diagnostics.
        accepted = self.accepted and self.best is not None
        return LocalizationResult(
            object_id=self.obj.id,
            basic_label=self.obj.basic_label,
            llm_box=self.llm_box,
            anchor=self.anchor,
            source="sam" if accepted else "llm_fallback",
            chosen=self.best if accepted else None,
            prompts_tried=self.tried,
            count=self.count,
            instances=self.instances if accepted else [],
            all_candidates=self.collected[: cfg.max_candidates_kept],
            rejected=None if accepted else self.rejected_best,
        )


def localize(
    obj: ObjectAnnotation,
    image_size: tuple[int, int],
    get_segments: "Callable[[str], list[dict]]",
    cfg: RefineConfig,
    strategy: str = "basic",
) -> LocalizationResult:
    """Localize one object, pulling per-prompt segments from *get_segments*.

    ``get_segments(prompt)`` returns the segments a single SAM3 query produced
    for the whole image. It is called **lazily** as the cascade climbs and is
    expected to **memoize per image** — so a prompt shared by several objects
    runs once (dedup), and the expensive higher levels (finer/coarser/brief) are
    only ever requested for objects the cheaper levels failed to localize
    (early-exit). For ``strategy="basic"`` the cascade is one rung deep.

    Walks the object's prompt list (:func:`prompts_for`) in order: a
    single-instance object early-accepts at the first prompt clearing the bar; a
    crowd keeps all in-box members of the first prompt that yields any.
    """
    state = _ObjState(obj, image_size, count=int(obj.count))
    for text, level in prompts_for(obj, strategy):
        if state.step(text, level, get_segments(text), cfg):
            break  # resolved (single early-accept, or crowd's first non-empty prompt)
    return state.result(cfg)


def refine_image(
    objects: "list[ObjectAnnotation]",
    image_size: tuple[int, int],
    run_prompts: "Callable[[list[str]], dict[str, list[dict]]]",
    cfg: RefineConfig,
    strategy: str = "basic",
    batch_prompts: int = 8,
) -> list[LocalizationResult]:
    """Localize all objects in one image with **level-staged, batched** SAM3 calls.

    ``run_prompts(prompts)`` runs ONE batched SAM3 forward for up to
    ``batch_prompts`` prompts (reusing the image's vision embeddings) and returns
    ``{prompt: segments}``. The cascade is staged by level: each round collects
    the still-unresolved objects' prompts at that level, runs the distinct
    *uncached* ones in batches, scores every active object, and drops the
    resolved ones. So a prompt shared by several objects runs once (dedup),
    distinct prompts of a level are batched into one forward (the finer/coarser
    levels too — not one call per object), and higher levels only run for objects
    the cheaper levels failed to resolve (early-exit). Results are returned in the
    same order as *objects*.
    """
    if batch_prompts < 1:
        raise ValueError(f"batch_prompts must be >= 1, got {batch_prompts}")
    states = [_ObjState(o, image_size, count=int(o.count)) for o in objects]
    plans = [prompts_for(o, strategy) for o in objects]
    cache: dict[str, list[dict]] = {}
    max_levels = max((len(p) for p in plans), default=0)

    for level_i in range(max_levels):
        active = [i for i, st in enumerate(states) if not st.resolved and level_i < len(plans[i])]
        if not active:
            break
        # Distinct prompts this level we haven't run yet (cache spans all levels).
        need, seen = [], set()
        for i in active:
            text = plans[i][level_i][0]
            if text not in cache and text not in seen:
                seen.add(text)
                need.append(text)
        for start in range(0, len(need), batch_prompts):
            cache.update(run_prompts(need[start:start + batch_prompts]))
        # Score every active object at its level prompt (step() flips resolved).
        for i in active:
            text, level = plans[i][level_i]
            states[i].step(text, level, cache.get(text, []), cfg)

    return [st.result(cfg) for st in states]


def localize_from_cache(
    obj: ObjectAnnotation,
    image_size: tuple[int, int],
    segments_by_prompt: dict[str, list[dict]],
    cfg: RefineConfig,
    strategy: str = "basic",
) -> LocalizationResult:
    """:func:`localize` over a *precomputed* ``{prompt: segments}`` dict.

    Convenience for callers (and tests) that already hold every prompt's
    segments — prompts absent from the dict resolve to no segments. Prefer
    passing a memoized lazy provider to :func:`localize` for the batch export so
    the cascade's early-exit actually saves SAM3 queries.
    """
    return localize(
        obj, image_size, lambda text: segments_by_prompt.get(text, []), cfg, strategy=strategy
    )


# ---------------------------------------------------------------------------
# Live (un-cached) entry points — used by the demo
# ---------------------------------------------------------------------------

def make_image_segment_provider(
    processor, sam_model, image, device: str, cfg: RefineConfig
) -> "Callable[[str], list[dict]]":
    """A per-image memoized ``get_segments(prompt)`` backed by live SAM3.

    Share one provider across every object in an image: a repeated prompt runs
    SAM3 once, and the cascade's early-exit means higher levels only run for
    objects that need them. This is the efficient path for the batch export.
    """
    from localization.sam3 import encode_image, run_sam3_text_batch

    # Image encoder runs once here; each prompt only pays text-encode + decode.
    vision_embeds, original_sizes = encode_image(processor, sam_model, image, device)
    memo: dict[str, list[dict]] = {}

    def get_segments(prompt: str) -> list[dict]:
        if prompt not in memo:
            segs = run_sam3_text_batch(
                processor, sam_model, vision_embeds, original_sizes, [prompt], device,
                threshold=cfg.sam_threshold, mask_threshold=cfg.sam_mask_threshold,
            )
            memo[prompt] = segs[0] if segs else []
        return memo[prompt]

    return get_segments


def localize_object(
    processor,
    sam_model,
    image,
    obj: ObjectAnnotation,
    device: str,
    cfg: RefineConfig,
    strategy: str = "cascade",
) -> LocalizationResult:
    """Run the prompt strategy for a single object, calling SAM3 live.

    Issues SAM3 text queries on demand via a per-object memoized provider, so
    the cascade early-exits (a single-instance object accepted at ``basic`` costs
    one query). The batch export shares one provider across a whole image — see
    :func:`make_image_segment_provider`.
    """
    get_segments = make_image_segment_provider(processor, sam_model, image, device, cfg)
    return localize(obj, image.size, get_segments, cfg, strategy=strategy)


def localize_object_box(
    processor,
    sam_model,
    image,
    obj: ObjectAnnotation,
    device: str,
    cfg: RefineConfig,
) -> LocalizationResult:
    """Alternative strategy: prompt SAM3 with the LLM box itself (no text).

    The box grounds SAM3's concept directly, so this is a single-shot geometric
    refinement — no prompt cascade. Candidates are scored against the LLM box +
    anchor and selected with the same single/crowd policy.
    """
    from localization.sam3 import run_sam3_box

    w, h = image.size
    llm_box = obj.box_pixels(w, h)
    anchor = obj.anchor_pixels(w, h)
    count = int(obj.count)

    segs = run_sam3_box(
        processor, sam_model, image, llm_box, device,
        threshold=cfg.sam_threshold, mask_threshold=cfg.sam_mask_threshold,
    )
    cands = [_score_candidate(s, llm_box, anchor, "<llm box>", "box", cfg) for s in segs]
    best, instances = _select(cands, count=count, cfg=cfg)
    cands.sort(key=lambda c: c.select_score, reverse=True)

    # Gate on acceptance, mirroring the cascade path's result(): for a single
    # instance the selected candidate must clear _accepts (the IoU/anchor bar);
    # for a crowd, _select already returns None unless an in-box member exists.
    # Otherwise fall back to the LLM box rather than serialize an off-box mask as
    # source="sam_box".
    accepted = best is not None and (count > 1 or _accepts(best, cfg))

    return LocalizationResult(
        object_id=obj.id,
        basic_label=obj.basic_label,
        llm_box=llm_box,
        anchor=anchor,
        source="sam_box" if accepted else "llm_fallback",
        chosen=best if accepted else None,
        prompts_tried=["<llm box>"],
        count=count,
        instances=instances if accepted else [],
        all_candidates=cands[: cfg.max_candidates_kept],
        rejected=(best or (cands[0] if cands else None)) if not accepted else None,
    )
