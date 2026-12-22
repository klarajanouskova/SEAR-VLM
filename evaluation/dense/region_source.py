"""Pluggable region source for region-pooled tasks (region_recognition,
region_multilabel via ``region_patch_indices`` in
:mod:`evaluation.dense.region_recognition.runner`).

Today those tasks pool the GT annotation itself (mask or box, per the
``source`` option). ``region_source`` adds PREDICTED alternatives — useful for
asking "how much of the region_recognition/multilabel score is GT-geometry for
free vs. what a real detector would hand you".

Each predicted source is three orthogonal choices, named
``<detector>_<prompt>_<geometry>`` (see :data:`_REGION_SOURCE_SPECS`):

- **detector** — ``sam3`` | ``owlv2``.
- **prompt** — how the detector was asked to localise this instance:
  ``gtbox`` (SAM3 box-prompted with the instance's OWN GT box — a geometric
  prompt, so never a localization miss, only a segmentation shortfall that
  falls back to the GT region); ``gtlabel`` (text-prompted with ONLY this
  instance's GT class name — oracle label, predicted geometry); ``vocab``
  (text-prompted with the FULL candidate vocabulary — the SAME per-image sweep
  ``detector_recognition`` grades).
- **geometry** — what gets pooled once a detection is matched to the GT box:
  ``box`` (the detection's own box), ``mask`` (its own mask; SAM3 segments
  natively), ``sam3_mask`` (OWLv2 has no mask, so refine its box with a SAM3
  box-prompt).

``gt`` is the unchanged original behaviour (``source: mask|box``, no localizer).

SELECTION IS DETECTOR-RANKED, NOT ORACLE. For ``gtlabel``/``vocab`` the winning
detection is the detector's OWN highest-scoring one clearing ``match_iou``
(:func:`~evaluation.dense.detector_recognition.runner.match_gt_detection`),
identically for SAM3 and OWLv2. (An earlier version selected the OWLv2 proposal
with the best IoU *against the GT box* — a choice that needs the GT to make and
ignores the detector's scores; that oracle selection is gone.) The IoU bar still
uses the GT, as it must to attribute a detection to a GT instance; what is no
longer oracle is *which* qualifying detection wins. So an ``owlv2_*`` vs
``sam3_*`` gap is now detector quality, not selection policy — directly readable.

Because ``vocab`` sources run the EXACT per-image sweep ``detector_recognition``
grades (shared via :func:`~evaluation.dense.detector_recognition.runner.
cached_sam3_detections` / ``cached_owlv2_detections`` — one detect step, one
matcher), a ``*_vocab_*`` source's ``region_top1_among_localized`` is scored on
the IDENTICAL localized subset as ``detector_recognition``'s
``acc_among_localized``. ``gtlabel`` prompts a single label, so it is its own
subset, not comparable to ``detector_recognition``.

Caching (predicted regions are expensive — a SAM3 box-prompt forward, a text
sweep over every candidate label, or an OWLv2 grounding forward, per image):

- :class:`PredictedRegionCache` memoizes each text sweep per
  ``(image, candidates, thresholds)`` — one call serves ``detector_recognition``
  and every ``*_vocab_*`` region source (~1000 prompts/image on ReImageNet, so
  re-running it per instance would be ruinous). ``gtlabel`` keys the same way on
  its one-element candidate list.
- It also memoizes the fully-resolved ``(box, mask, miss)`` result per
  ``(sample uid, instance index, resolution_key)`` — encoder-independent, but
  ``region_patch_indices`` is called once per ``(encoder, instance)`` pair, so
  without this every encoder column would re-run SAM3/OWLv2 for the same
  instance.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from localization import boxes_iou
from evaluation.dense.localizers import Localizers
from evaluation.dense.samples import EvalSample, GTInstance

# A predicted region source is three orthogonal choices, encoded in its name as
# ``<detector>_<prompt>_<geometry>``:
#
#   detector  sam3 | owlv2      — which localizer produces the region.
#   prompt    how the detector was asked to localise this instance:
#     gtbox   — SAM3 box-prompted with the instance's OWN GT box (a GEOMETRIC
#               prompt, SAM3 only). The geometry is exactly the GT box, so this
#               is never a localization miss — only a segmentation shortfall,
#               which falls back to the GT region. Isolates "given the exact box,
#               how good is the predicted mask?".
#     gtlabel — the detector text-prompted with ONLY this instance's GT class
#               name. Oracle LABEL, PREDICTED geometry: "if you knew what it was,
#               could the detector find it?". A per-instance prompt, so it is NOT
#               the sweep detector_recognition grades.
#     vocab   — the detector text-prompted with the FULL candidate vocabulary —
#               the SAME per-image sweep detector_recognition runs (shared via
#               cached_{sam3,owlv2}_detections), so a vocab source's
#               region_top1_among_localized is scored on the IDENTICAL localized
#               subset as detector_recognition's acc_among_localized. True
#               zero-shot detection.
#   geometry  what gets pooled once the detection is matched to the GT box:
#     box       — the matched detection's own box.
#     mask      — the matched detection's own mask (SAM3 segments natively).
#     sam3_mask — OWLv2 has no mask, so refine the matched OWLv2 box with a SAM3
#                 box-prompt and pool that mask (the OWLv2->SAM3 cascade).
#
# For gtlabel/vocab both detectors match the GT box with the SAME rule —
# match_gt_detection, the detector's OWN highest score clearing match_iou. There
# is deliberately no oracle best-IoU-to-GT selection any more (it required the GT
# to pick the box and ignored the detector's scores): so an owlv2_* vs sam3_*
# gap is now DETECTOR QUALITY, not selection policy.
_REGION_SOURCE_SPECS: dict[str, tuple[str, str, str]] = {
    # name                       (detector, prompt,    geometry)
    "sam3_gtbox_mask":           ("sam3",  "gtbox",   "mask"),
    "sam3_gtlabel_box":          ("sam3",  "gtlabel", "box"),
    "sam3_gtlabel_mask":         ("sam3",  "gtlabel", "mask"),
    "sam3_vocab_box":            ("sam3",  "vocab",   "box"),
    "sam3_vocab_mask":           ("sam3",  "vocab",   "mask"),
    "owlv2_gtlabel_box":         ("owlv2", "gtlabel", "box"),
    "owlv2_gtlabel_sam3_mask":   ("owlv2", "gtlabel", "sam3_mask"),
    "owlv2_vocab_box":           ("owlv2", "vocab",   "box"),
    "owlv2_vocab_sam3_mask":     ("owlv2", "vocab",   "sam3_mask"),
}
REGION_SOURCES = frozenset({"gt"} | set(_REGION_SOURCE_SPECS))

# Which localizers a source needs — DERIVED from the specs so they can never
# drift (imported lazily by evaluation.dense.localizers to avoid a cycle).
SAM3_REGION_SOURCES = frozenset(
    n for n, (det, prompt, geom) in _REGION_SOURCE_SPECS.items()
    if det == "sam3" or prompt == "gtbox" or geom == "sam3_mask"
)
OWLV2_REGION_SOURCES = frozenset(
    n for n, (det, _prompt, _geom) in _REGION_SOURCE_SPECS.items() if det == "owlv2"
)
# Sources with a genuine detector-vs-encoder story — a real localizer stood in
# for the GT geometry AND could miss. gtbox never misses (exact GT box), so it is
# excluded like "gt".
FAILURE_ELIGIBLE_REGION_SOURCES = frozenset(
    n for n, (_det, prompt, _geom) in _REGION_SOURCE_SPECS.items() if prompt != "gtbox"
)
# Sources scored on detector_recognition's EXACT localized subset (they share its
# per-image vocabulary sweep). gtlabel prompts a single label -> its own subset.
VOCAB_REGION_SOURCES = frozenset(
    n for n, (_det, prompt, _geom) in _REGION_SOURCE_SPECS.items() if prompt == "vocab"
)


def region_source_spec(name: str) -> tuple[str, str, str]:
    """``(detector, prompt, geometry)`` for a predicted region_source name.

    Public accessor over the spec registry (used e.g. by the detector
    precompute to decide which text-prompted detector work a task actually
    requests), so consumers never parse names.
    """
    return _REGION_SOURCE_SPECS[name]

# SAM3 box-prompt acceptance score (NOT the mask-binarization threshold — that
# one is `sam_mask_threshold`, see the module docstring's CRITICAL note in the
# task runners). We are prompting with a strong geometric hint (an actual GT or
# matched-detector box), so the default acceptance bar is appropriate here and
# not worth a further config knob.
_SAM3_BOX_PROMPT_SCORE_THRESHOLD = 0.5


@dataclass
class RegionSourceOptions:
    """Bundles a ``region_recognition``/``region_multilabel`` task's
    ``region_source`` knobs + the (optional) backends/caches it needs.

    ``region_source="gt"`` (the default) never touches ``localizers``/
    ``predicted_cache``/``global_vocab``/``image_cache`` — they may all be left
    ``None``, so every existing call site keeps working unchanged.
    """

    region_source: str = "gt"
    match_iou: float = 0.5
    sam_mask_threshold: float = 0.5
    # SAM3 text-prompt knobs — only consulted by sam3_vocab_box/sam3_vocab_mask
    # (the candidate-label sweep detector_recognition also runs), but declared
    # unconditionally like match_iou/sam_mask_threshold above (fail-fast: every
    # knob explicit, no branch-conditional option schema).
    sam_score_threshold: float = 0.5
    sam_chunk_size: int = 32
    localizers: Localizers | None = None
    predicted_cache: "PredictedRegionCache | None" = None
    global_vocab: list[str] | None = None
    image_cache: object | None = None          # evaluation.dense.cache.FeatureCache

    def __post_init__(self) -> None:
        if self.region_source not in REGION_SOURCES:
            raise ValueError(
                f"region_source={self.region_source!r} invalid; choose one of "
                f"{sorted(REGION_SOURCES)}."
            )

    def resolution_key(self) -> tuple:
        """Every knob that changes what :func:`resolve_region` returns.

        The cache is shared across benchmark entries (see
        :class:`PredictedRegionCache`), and two entries of the same dataset may
        differ in ``match_iou`` / the SAM3 thresholds — so the resolved region
        MUST be keyed by them, not by ``region_source`` alone, or entry B would
        silently read back entry A's geometry.
        """
        return (self.region_source, self.match_iou, self.sam_mask_threshold,
                self.sam_score_threshold, self.sam_chunk_size)

    def sam3_detect_key(self) -> tuple:
        """The knobs that change the SAM3 text-prompted candidate sweep."""
        return (self.sam_score_threshold, self.sam_mask_threshold, self.sam_chunk_size)


# Resolved region: (box_xywh_norm, mask_or_None, localization_miss).
ResolvedRegion = tuple[tuple[float, float, float, float], np.ndarray | None, bool]

#: Entry cap for the two mask-holding caches below. Sized to hold well over one
#: image's instances (the actual working set — regions are resolved image by
#: image) while capping the decoded-pixel term at a couple of GB. Raising it
#: trades RAM for repeat mask decodes; it never trades away a detector forward.
_MASK_CACHE_MAX = 1024


def _lru_get(store: OrderedDict, key):
    """Read through an OrderedDict-as-LRU, refreshing recency on a hit."""
    if key not in store:
        return None
    store.move_to_end(key)
    return store[key]


def _lru_put(store: OrderedDict, key, value) -> None:
    store[key] = value
    store.move_to_end(key)
    while len(store) > _MASK_CACHE_MAX:
        store.popitem(last=False)


class PredictedRegionCache:
    """Cache for predicted region_source resolution, shared across the WHOLE run.

    Three layers (see module docstring): the whole-image OWLv2 grounding forward,
    the whole-image SAM3 text-prompted candidate sweep, and the final per-instance
    resolved region.

    Built once per run in :func:`evaluation.dense.runner.run_benchmarks` — NOT per
    benchmark entry like :class:`~evaluation.dense.cache.FeatureCache`. That is
    deliberate and it is what makes the region-source ladder affordable: the
    natural way to write the ladder config is one benchmark entry per
    ``(dataset, region_source)``, so a per-entry cache would share nothing between
    them and the dominant cost — SAM3's text sweep, which re-runs its decoder once
    per prompt and so costs ~9.7 s/image at 1000-way on ReImageNet — would be paid
    once for ``detector_recognition``, again for ``sam3_vocab_box`` and a third time
    for ``sam3_vocab_mask``. Sharing run-wide pays it ONCE.
    (``FeatureCache`` stays per-entry for the opposite reason: it holds decoded
    pixels and encoder tokens, and hoisting *those* would blow RAM.)

    Sharing run-wide is only safe because every key is complete:

    * ``uid`` is the image PATH (see :attr:`~evaluation.dense.samples.EvalSample.uid`),
      so it is unique across datasets — same file => same pixels.
    * the OWLv2 / SAM3 layers additionally key on the **candidate label set**: the
      same image under a different vocabulary is a different detection problem.
    * the SAM3 layer and the resolved layer additionally key on the **thresholds**
      (:meth:`RegionSourceOptions.sam3_detect_key` /
      :meth:`~RegionSourceOptions.resolution_key`), so two benchmark entries that
      differ only in ``match_iou`` cannot read back each other's geometry.

    ``store`` (optional) is the persistent, shareable
    :class:`localization.detection_store.DetectionStore` BEHIND the RAM layers:
    ``cached_{sam3,owlv2}_detections`` consult it on a RAM miss and write every
    computed sweep through to it, so the detector forwards also survive across
    runs and users. It is validated by candidate-set hash + the result-affecting
    thresholds (see that module), so it shares exactly when the RAM layers would.
    """

    def __init__(self, store=None) -> None:
        # localization.detection_store.DetectionStore | None (duck-typed here so
        # constructing a bare RAM cache never imports the store module).
        self.store = store
        self._owlv2: dict[tuple, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        self._owlv2_detections: dict[tuple, list] = {}
        self._sam3_detections: dict[tuple, list] = {}
        # Both of these memoize a DECODED mask ndarray, so they are bounded LRUs,
        # not plain dicts: unbounded, ObjectNet's 18,574 resolved regions held
        # ~52 GB of decoded pixels for the whole run and were a third of the
        # OOM that killed the eval at --mem=250G. Eviction is cheap by
        # construction — a miss re-reads `_sam3_detections`, which holds only the
        # COMPRESSED RLE (StoredDetection.mask decodes per access and memoizes
        # nothing), so the recompute is a mask decode, never a detector forward.
        # The working set is one image's instances, far below the cap.
        self._resolved: OrderedDict[tuple, ResolvedRegion] = OrderedDict()
        self._box_masks: OrderedDict[tuple, tuple] = OrderedDict()  # (uid, box key, mask_thr) -> (mask|None,)

    @staticmethod
    def _box_mask_key(uid: str, box_px, mask_threshold: float) -> tuple:
        # Same 0.1px quantisation as the persistent store's filename, so RAM and
        # disk agree on what "the same prompt box" means.
        return (uid, tuple(round(float(v), 1) for v in box_px), float(mask_threshold))

    def box_mask(self, uid: str, box_px, mask_threshold: float) -> tuple | None:
        """RAM copy of one SAM3 box-prompt outcome, or ``None`` on a miss.

        The value is a 1-tuple ``(mask_or_None,)`` — "SAM3 found nothing to
        segment" is a real, memoizable outcome, distinct from "never asked".
        """
        return _lru_get(self._box_masks, self._box_mask_key(uid, box_px, mask_threshold))

    def set_box_mask(self, uid: str, box_px, mask_threshold: float, value: tuple) -> None:
        _lru_put(self._box_masks, self._box_mask_key(uid, box_px, mask_threshold), value)

    def owlv2_grounding(
        self, uid: str, candidates: list[str],
    ) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
        return self._owlv2.get((uid, tuple(candidates)))

    def set_owlv2_grounding(
        self, uid: str, boxes_xyxy: np.ndarray, scores: np.ndarray, candidates: list[str],
    ) -> None:
        self._owlv2[(uid, tuple(candidates))] = (boxes_xyxy, scores, candidates)

    def owlv2_detections(self, uid: str, candidates: list[str]) -> list | None:
        """RAM copy of a STORE-served OWLv2 detection list.

        The persistent store keeps only the per-box argmax detections, not the
        full box×query score matrix (a locked decision), so a store hit cannot
        repopulate the :meth:`owlv2_grounding` layer — it lands here instead,
        under the same ``(uid, candidates)`` key, serving the same consumers.
        """
        return self._owlv2_detections.get((uid, tuple(candidates)))

    def set_owlv2_detections(self, uid: str, candidates: list[str], detections: list) -> None:
        self._owlv2_detections[(uid, tuple(candidates))] = detections

    def sam3_detections(self, uid: str, candidates: list[str], detect_key: tuple) -> list | None:
        """Cached SAM3 text-prompted candidate-label sweep for one image (see
        :func:`evaluation.dense.detector_recognition.runner.sam3_candidate_detections`).

        Keyed by the candidate set AND the SAM3 thresholds, so this ONE entry is
        what ``detector_recognition``'s ``sam3`` column and the ``sam3_vocab_box`` /
        ``sam3_vocab_mask`` region sources all read — they share the sweep instead of
        each paying for it. That sharing is the whole reason the two can be
        compared: they are graded on literally the same detections.
        """
        return self._sam3_detections.get((uid, tuple(candidates), detect_key))

    def set_sam3_detections(
        self, uid: str, candidates: list[str], detect_key: tuple, detections: list,
    ) -> None:
        self._sam3_detections[(uid, tuple(candidates), detect_key)] = detections

    def resolved(self, uid: str, instance_idx: int, resolution_key: tuple) -> ResolvedRegion | None:
        return _lru_get(self._resolved, (uid, instance_idx, resolution_key))

    def set_resolved(
        self, uid: str, instance_idx: int, resolution_key: tuple, value: ResolvedRegion,
    ) -> None:
        _lru_put(self._resolved, (uid, instance_idx, resolution_key), value)


# --------------------------------------------------------------------------- #
# Geometry (pixel xyxy <-> normalised xywh) — plain floats, no torch needed.
# --------------------------------------------------------------------------- #

def _gt_box_xyxy_px(instance: GTInstance, width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = instance.box_xywh_norm
    return (x * width, y * height, (x + w) * width, (y + h) * height)


def _pixel_xyxy_to_xywh_norm(
    box_px: tuple[float, float, float, float], width: int, height: int,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box_px
    return (x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height)


def _image_for(sample: EvalSample, opts: RegionSourceOptions):
    """PIL image, sharing the task's FeatureCache decode when one is given."""
    if opts.image_cache is not None:
        return opts.image_cache.image(sample)
    return sample.load_image()


def _localizers_or_empty(opts: RegionSourceOptions) -> Localizers:
    """``opts.localizers`` normalised to a (possibly empty) Localizers, so a
    predicted region_source with none configured fails with the clear
    ``require_*`` message instead of an ``AttributeError`` on ``None``."""
    return opts.localizers if opts.localizers is not None else Localizers()


# --------------------------------------------------------------------------- #
# One orthogonal resolver for every predicted source (detector x prompt x
# geometry — see _REGION_SOURCE_SPECS). SAM3 and OWLv2 text detections are
# obtained through the SAME cached entry points detector_recognition uses and
# matched with the SAME rule, so the two can never diverge and a vocab source is
# graded on detector_recognition's exact localized subset.
# --------------------------------------------------------------------------- #

def _text_detections(sample: EvalSample, opts: RegionSourceOptions, detector: str, candidates: list[str]) -> list:
    """Text-prompted detections for one image over ``candidates`` — cached and
    shared with ``detector_recognition`` (same function, same key)."""
    from evaluation.dense.detector_recognition.runner import (
        cached_owlv2_detections,
        cached_sam3_detections,
    )

    loc = _localizers_or_empty(opts)
    image = _image_for(sample, opts)
    ctx = f"region_source={opts.region_source!r}"
    if detector == "sam3":
        return cached_sam3_detections(
            loc, image, sample.uid, candidates, cache=opts.predicted_cache,
            sam_score_threshold=opts.sam_score_threshold,
            sam_mask_threshold=opts.sam_mask_threshold,
            sam_chunk_size=opts.sam_chunk_size, context=ctx,
        )
    return cached_owlv2_detections(
        loc, image, sample.uid, candidates, cache=opts.predicted_cache, context=ctx,
    )


def sam3_box_detect_config(localizers: Localizers, *, mask_threshold: float) -> dict:
    """The RESULT-AFFECTING SAM3 box-prompt knobs, as the persistent store's
    validation dict (the acceptance bar is the fixed module constant)."""
    return {
        "model_id": localizers.sam3_model_id,
        "box_score_threshold": float(_SAM3_BOX_PROMPT_SCORE_THRESHOLD),
        "mask_threshold": float(mask_threshold),
    }


def _sam3_box_prompt_mask(
    sample: EvalSample, opts: RegionSourceOptions, box_px: tuple[float, float, float, float],
) -> np.ndarray | None:
    """SAM3 box-prompted with ``box_px`` -> its top segment's mask, or None.

    Memoized like the text sweeps: RAM (this run's ``predicted_cache``) ->
    persistent store (``cache.store``; keyed by the prompt box + thresholds,
    "SAM3 found nothing" is stored too so a genuine no-segment outcome is not
    recomputed) -> live ``run_sam3_box``, written through. The detector
    precompute drives this same function via
    :func:`resolve_region`, so offline and eval box prompts cannot diverge.
    """
    loc = _localizers_or_empty(opts)
    cache = opts.predicted_cache
    detect_config = None
    if cache is not None:
        hit = cache.box_mask(sample.uid, box_px, opts.sam_mask_threshold)
        if hit is not None:
            return hit[0]
        if cache.store is not None:
            detect_config = sam3_box_detect_config(loc, mask_threshold=opts.sam_mask_threshold)
            stored = cache.store.lookup_box_mask(sample.uid, box_px, detect_config=detect_config)
            if stored is not None:
                cache.set_box_mask(sample.uid, box_px, opts.sam_mask_threshold, stored)
                return stored[0]

    loc.require_sam3(f"region_source={opts.region_source!r}")
    from localization.sam3 import run_sam3_box

    segments = run_sam3_box(
        loc.sam3_processor, loc.sam3_model, _image_for(sample, opts), box_px, loc.sam3_device,
        threshold=_SAM3_BOX_PROMPT_SCORE_THRESHOLD, mask_threshold=opts.sam_mask_threshold,
    )
    mask = segments[0]["mask"] if segments else None
    if cache is not None:
        cache.set_box_mask(sample.uid, box_px, opts.sam_mask_threshold, (mask,))
        if cache.store is not None:
            cache.store.write_box_mask(
                sample.uid, (sample.width, sample.height), box_px,
                detect_config=detect_config, mask=mask,
            )
    return mask


def _resolve_predicted(sample: EvalSample, instance: GTInstance, opts: RegionSourceOptions) -> ResolvedRegion:
    detector, prompt, geometry = _REGION_SOURCE_SPECS[opts.region_source]
    gt_box_px = _gt_box_xyxy_px(instance, sample.width, sample.height)

    if prompt == "gtbox":
        # SAM3 box-prompted with the EXACT GT box: the geometry IS the GT box, so
        # this can never be a localization miss — only a segmentation shortfall,
        # which falls back to the GT region untouched.
        mask = _sam3_box_prompt_mask(sample, opts, gt_box_px)
        if mask is None:
            return instance.box_xywh_norm, instance.mask, False
        return instance.box_xywh_norm, mask, False

    # gtlabel / vocab: text-prompted detection, selected by the detector's OWN
    # score clearing match_iou (match_gt_detection) — identical selection for SAM3
    # and OWLv2, so an owlv2_* vs sam3_* gap is detector quality, not policy.
    from evaluation.dense.detector_recognition.runner import match_gt_detection

    candidates = ([instance.label] if prompt == "gtlabel"
                  else sample.candidate_labels(opts.global_vocab or []))
    detections = _text_detections(sample, opts, detector, candidates)
    det, matched = match_gt_detection(detections, gt_box_px, opts.match_iou)
    if not matched:
        return instance.box_xywh_norm, None, True  # localization miss -> GT box fallback

    box_xywh_norm = _pixel_xyxy_to_xywh_norm(det.box_xyxy, sample.width, sample.height)
    if geometry == "box":
        return box_xywh_norm, None, False
    if geometry == "mask":
        # SAM3's own segmentation for the matched detection (may be None if the
        # detection carried no mask — still a localization win, so not a miss).
        return box_xywh_norm, det.mask, False
    # geometry == "sam3_mask": OWLv2 gives boxes only, so refine the matched box
    # with a SAM3 box-prompt. The box DID match (localization win); a SAM3
    # shortfall just yields no mask, not a miss.
    return box_xywh_norm, _sam3_box_prompt_mask(sample, opts, det.box_xyxy), False


def resolve_region(
    sample: EvalSample, instance_idx: int, instance: GTInstance, opts: RegionSourceOptions,
) -> ResolvedRegion:
    """Resolve one GT instance's region under ``opts.region_source``.

    Returns ``(box_xywh_norm, mask_or_None, localization_miss)``. Cached per
    ``(sample.uid, instance_idx, region_source)`` when ``opts.predicted_cache``
    is given (always for ``region_source="gt"``, whose result never needs
    caching — it does zero backend work).
    """
    if opts.region_source == "gt":
        return instance.box_xywh_norm, instance.mask, False

    cache = opts.predicted_cache
    key = opts.resolution_key()
    if cache is not None:
        hit = cache.resolved(sample.uid, instance_idx, key)
        if hit is not None:
            return hit

    result = _resolve_predicted(sample, instance, opts)

    if cache is not None:
        cache.set_resolved(sample.uid, instance_idx, key, result)
    return result
