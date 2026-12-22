"""Benchmark-matrix schema: which task runs on which dataset, with what options.

The eval config declares an explicit ``benchmarks`` list — one entry per
dataset, each naming the tasks to run and every task's options::

    benchmarks:
      - dataset: saco_gold
        split: metaclip_a
        max_negatives: 20
        tasks:
          region_recognition:    {source: mask, mask_threshold: 0.25}
          detection:             {top_k: 100, iou_thr: 0.5, detection_score: class_x_objectness}
          zeroshot_segmentation: {modes: [perpatch, window3], n_thresholds: 21}
          region_multilabel:     {source: mask, mask_threshold: 0.25, thresholds: [0.3, 0.5, 0.7]}
          multilabel:            {}

Everything the matrix needs is declared **once**, in two registries:

- :data:`TASKS` — a :class:`TaskSpec` per task (its option schema, the encoder
  capability it needs, whether it consumes GT masks).
- :data:`DATASETS` — a :class:`DatasetSpec` per dataset (its required benchmark
  keys, the tasks it supports, and how it labels/keys a benchmark entry).

Adding a task/dataset means adding ONE registry entry (plus its runner/loader);
the flat views below (:data:`SUPPORTED_TASKS`, :data:`TASK_OPTION_KEYS`,
:data:`TASK_CAPABILITY`, :data:`DATASET_REQUIRED_KEYS`) are derived, and
:func:`_validate_registry` (run at import) fails fast on any internal drift —
a task in a dataset's ``supported_tasks`` with no spec, a capability/option-key
mismatch, etc.

:func:`validate_eval_config` fails fast (per the repo rule: no silent default
injection) on an unknown dataset, a task the dataset does not support, and on
missing or unknown task/dataset option keys — every knob is explicit in YAML.
Encoder *capability* (can this model even run this task?) is a runtime property
of the built encoders, checked by the runner via :data:`TASK_CAPABILITY`. The
four readout-axis tasks carry a second, finer version of that question — can
this column serve this READOUT — declared here in :data:`READOUT_AXIS`, answered
by :func:`evaluation.dense.region_embedders.supports`, and enforced over a whole
config by :func:`check_encoder_readout_support` the moment the encoders exist.

See ``docs/evaluation.md`` for the evaluation guide.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

# Module level, unlike this module's other region_embedders imports (which are
# deferred inside functions to keep the Alpha-CLIP / MaskInversion backbone chain
# off the import path of configs that never ask for them): READOUT_AXIS is built
# at import time and needs the names. Safe — region_embedders imports nothing
# from this module, and defers its own runner import for the same reason.
from evaluation.dense.region_embedders import REGION_EMBEDDERS

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Capability predicates: does a built encoder expose the surface a task needs?
# (The full encoder surface is the ``DenseEncoder`` Protocol in
# ``evaluation.dense.encoders``; these probe the individual members it declares.)
# --------------------------------------------------------------------------- #

def _has(attr: str) -> Callable[[object], bool]:
    """Encoder supports the task iff it has a callable ``attr`` method."""
    return lambda enc: callable(getattr(enc, attr, None))


def _flag(attr: str) -> Callable[[object], bool]:
    """Encoder supports the task iff its boolean ``attr`` field is truthy."""
    return lambda enc: bool(getattr(enc, attr, False))


def _can_region_readout(enc: object) -> bool:
    """Capability predicate for the readout-axis tasks (refexp / LVIS / FG-OVD).

    Those tasks carry a ``readouts`` axis that now includes model-native region
    conditioning (Alpha-CLIP's alpha channel, MaskInversion), so the question is
    no longer "does this column have ``region_pool``" but "can it produce a
    region embedding by SOME readout" — and, crucially, ``Encoder.region_pool``
    is a plain method, so the old ``_has("region_pool")`` said yes even for a
    backbone whose adapter implements no region path and only failed at the
    first forward. :func:`~evaluation.dense.region_embedders.serves_any_region_readout`
    answers both halves; the per-``(encoder, readout)`` check is
    :func:`check_encoder_readout_support` below (run-wide, before the first
    dataset load) and the task runners' own per-column filters. Deferred import:
    this module is otherwise stdlib-only, and the predicate runs at RUNTIME
    (config validation never calls it).
    """
    from evaluation.dense.region_embedders import serves_any_region_readout

    return serves_any_region_readout(enc)


def _no_encoder_needed(_enc: object) -> bool:
    """Capability predicate for ``detector_recognition``: it needs no encoder
    surface at all — the "detector" is SAM3/OWLv2 grounding
    (:mod:`evaluation.dense.localizers`), not a ``DenseEncoder`` column. It is
    always-true so the runner's per-task capability filter (``capable = [e for
    e in encoders if TASK_CAPABILITY[name](e)]``, which RAISES if no encoder
    can serve a requested task) never blocks this task; the task's own runner
    (``detector_recognition/runner.py``) never reads ``ctx.encoders`` at all —
    see ``runner._run_detector_recognition``.
    """
    return True


# --------------------------------------------------------------------------- #
# The registries (single source of truth)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TaskSpec:
    """One evaluation task's schema (its runner lives in ``<task>/runner.py``).

    Args:
        name: task key, as used in the YAML ``tasks:`` block.
        option_keys: the EXACT set of per-task option keys — every knob explicit
            in YAML, nothing injected (fail-fast).
        capability: predicate over a built encoder — ``True`` iff that encoder
            exposes the inference surface this task needs.
        consumes_masks: whether the task reads GT instance masks (drives whether
            the loader decodes RLE masks for a benchmark that includes it).
        optional_option_keys: knobs a config MAY set but need not — accepted by the
            validator, defaulted by the runner. Mirrors ``DatasetSpec.optional_keys``.
            Use this (not ``option_keys``) for a knob added AFTER configs exist, so
            adding it does not invalidate every config in the repo; the fail-fast
            "every knob explicit" rule still governs ``option_keys``.
    """

    name: str
    option_keys: frozenset[str]
    capability: Callable[[object], bool]
    consumes_masks: bool = False
    optional_option_keys: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DatasetSpec:
    """One benchmark dataset's schema (its loader lives in ``samples.py``).

    Args:
        name: dataset key, as used in a benchmark entry's ``dataset:``.
        required_keys: benchmark-entry keys this dataset requires (besides
            ``dataset`` + ``tasks``).
        optional_keys: keys this dataset ACCEPTS but does not require — the loader
            defaults them when absent (like the global ``limit``, but per-dataset).
            Used for backward-compatible extensions: e.g. ReImageNet's
            ``min_distinct_classes`` / ``expand_equivalents``, which a plain entry
            may omit.
        supported_tasks: the task names runnable on this dataset.
        display_label: ``bench -> "SACo-Gold (metaclip_a)"`` (report/table label).
        key: ``bench -> "saco_gold_metaclip_a"`` (stable dict key / filename stem).
    """

    name: str
    required_keys: frozenset[str]
    supported_tasks: frozenset[str]
    display_label: Callable[[object], str]
    key: Callable[[object], str]
    allowed_values: dict[str, frozenset[str]] = field(default_factory=dict)
    optional_keys: frozenset[str] = field(default_factory=frozenset)


# region_recognition / region_multilabel share the "pluggable region source"
# option keys (see evaluation.dense.region_source): `region_source` picks
# gt (today's source: mask|box behaviour, unchanged) | sam3_gtbox_mask |
# owlv2_vocab_box | owlv2_vocab_sam3_mask | sam3_vocab_box | sam3_vocab_mask;
# `match_iou` / `sam_mask_threshold` are only consulted by the predicted sources,
# and `sam_score_threshold` / `sam_chunk_size` (the SAM3 text-prompt score bar and
# candidate-label batch size — the SAME knobs `detector_recognition` takes) are
# only consulted by sam3_vocab_box/sam3_vocab_mask, but all are declared
# unconditionally (fail-fast: every knob explicit, no branch-conditional
# option schema).
_REGION_SOURCE_OPTION_KEYS = frozenset({
    "region_source", "match_iou", "sam_mask_threshold",
    "sam_score_threshold", "sam_chunk_size",
})

TASKS: dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        # Order here is the canonical execution/report order (dict-insertion).
        TaskSpec("region_recognition",
                 frozenset({"source", "mask_threshold"}) | _REGION_SOURCE_OPTION_KEYS,
                 _has("region_pool"), consumes_masks=True,
                 # readout: "pool" (MAP head over the region's patch bag; the default
                 # and what every pre-existing config means), "crop" (cut the
                 # region's box out of the pixels and run the ordinary GLOBAL encode
                 # — the input-side baseline an untuned backbone can do with no
                 # region-aware readout), or a TextRegion variant ("textregion" /
                 # "textregion_plain"; textregion/engine.py — one per-image forward,
                 # every region read out of the assembled grid). readout_options is
                 # the block those model-native readouts parse fail-fast (the
                 # faithful "textregion" row needs readout_options.textregion.{scale,
                 # global_patch_threshold}; textregion_plain / pool / crop need
                 # none). All OPTIONAL so adding them did not invalidate every
                 # region_recognition config in the repo.
                 optional_option_keys=frozenset({
                     "readout", "readout_options", "crop_batch_size"})),
        TaskSpec("detection", frozenset({"top_k", "iou_thr", "detection_score"}),
                 _flag("has_detection")),
        TaskSpec("zeroshot_segmentation",
                 frozenset({"modes", "n_thresholds", "threshold_split"}),
                 _has("dense_patch_features"), consumes_masks=True),
        TaskSpec("region_multilabel",
                 frozenset({"source", "mask_threshold", "thresholds"}) | _REGION_SOURCE_OPTION_KEYS,
                 _has("region_pool"), consumes_masks=True),
        TaskSpec("multilabel", frozenset(), _has("global_image_features")),
        # No encoder surface at all (see _no_encoder_needed) — SAM3/OWLv2
        # grounding as a per-object recognizer, scored against the GT label
        # directly. `detectors` is the subset of {"sam3", "owlv2"} to run (one
        # TaskResult per detector); `sam_*` options only matter when "sam3" is
        # requested, `match_iou` matters for both.
        TaskSpec("detector_recognition",
                 frozenset({"detectors", "match_iou", "sam_score_threshold",
                            "sam_mask_threshold", "sam_chunk_size"}),
                 _no_encoder_needed),
    )
}

# saco_gold/coco support every task; parameterised so a dataset that can't
# serve one can restrict its set by passing a subset here (e.g. reimagenet
# below, which ships no masks and no true image-level multilabel target).
_ALL_TASKS: frozenset[str] = frozenset(TASKS)

# ReImageNet has boxes but no masks (-> no zeroshot_segmentation, which scores
# against GT masks) and no true image-level multilabel target: its GT
# `positive_labels` are derived from box labels (evaluation.dense.samples.
# load_reimagenet), which is a SUBSET of the richer image-level
# `reannotated_labels` field the dataset actually ships — enabling `multilabel`
# here would grade against an incomplete label set, so it is deliberately
# excluded rather than silently under-reporting recall.
_REIMAGENET_TASKS: frozenset[str] = frozenset({
    "region_recognition", "region_multilabel", "detection", "detector_recognition",
})

# ImageNet-A / ObjectNet: image-classification robustness benches — ONE label
# per image, no GT boxes or masks whatsoever (evaluation.dense.samples.
# load_imagenet_robustness treats the whole image as a single instance,
# box_xywh_norm=(0, 0, 1, 1)). No zeroshot_segmentation/detection (nothing to
# score localisation against) and no region_multilabel/multilabel (a single
# label is not a multi-label target) — only whole-image recognition tasks
# that a single full-image "region" can meaningfully serve.
_IMAGENET_ROBUSTNESS_TASKS: frozenset[str] = frozenset({
    "region_recognition", "detector_recognition",
})

DATASETS: dict[str, DatasetSpec] = {
    "saco_gold": DatasetSpec(
        "saco_gold", frozenset({"split", "max_negatives"}), _ALL_TASKS,
        display_label=lambda b: f"SACo-Gold ({b['split']})",
        key=lambda b: f"saco_gold_{b['split']}",
    ),
    "coco": DatasetSpec(
        "coco", frozenset({"split", "year"}), _ALL_TASKS,
        display_label=lambda b: f"COCO ({b['split']}{b['year']})",
        key=lambda b: f"coco_{b['split']}{b['year']}",
    ),
    # Panoptic *segments* (non-overlapping, crowds merged) with the CLIPSelf /
    # SFF-CLIP region protocol baked into the loader options: 133-class
    # candidate vocabulary, 1.5x-enlarged thing boxes, 8..1024 px size filter.
    # `things_only` filters the scored regions, never the vocabulary. The
    # headline numbers are region_top1_macro/region_top5_macro (per-class mAcc),
    # not the micro top-1 the other datasets quote.
    "coco_panoptic": DatasetSpec(
        "coco_panoptic",
        frozenset({"split", "year", "things_only", "thing_box_scale",
                   "min_region_size", "max_region_size"}),
        _ALL_TASKS,
        display_label=lambda b: (
            f"COCO-Panoptic ({b['split']}{b['year']}, "
            f"{'things' if b['things_only'] else 'all segments'})"),
        key=lambda b: (f"coco_panoptic_{b['split']}{b['year']}"
                       + ("_things" if b["things_only"] else "")),
    ),
    "imagenet_a": DatasetSpec(
        "imagenet_a", frozenset({"split"}), _IMAGENET_ROBUSTNESS_TASKS,
        display_label=lambda b: f"ImageNet-A ({b['split']})",
        key=lambda b: f"imagenet_a_{b['split']}",
    ),
    "objectnet": DatasetSpec(
        "objectnet", frozenset({"split"}), _IMAGENET_ROBUSTNESS_TASKS,
        display_label=lambda b: f"ObjectNet ({b['split']})",
        key=lambda b: f"objectnet_{b['split']}",
    ),
}

# --------------------------------------------------------------------------- #
# ImageNet-S masked classification (Alpha-CLIP Table-3 head-to-head; loader/
# runner in evaluation/dense/imagenet_s/). Registered AFTER the ``_ALL_TASKS``
# snapshot so the task stays ImageNet-S-only: it needs the 919-class ImageNet-S
# layout (wnid-keyed image ids + the image's own-class merged foreground mask)
# that saco_gold/coco samples cannot provide, and runs only on its own dataset.
# --------------------------------------------------------------------------- #
TASKS["masked_classification"] = TaskSpec(
    "masked_classification",
    frozenset({"methods", "mask_threshold", "prompt_template", "batch_size",
               "dump_per_class", "dump_predictions"}),
    # Was `_has("region_pool")`, for the same reason the readout-axis tasks
    # moved off it: this task's `methods` list now carries a MODEL-NATIVE row
    # (`alpha`) beside the patch-bag ones, so the question is no longer "does
    # this column have region_pool" but "can it produce a region embedding by
    # SOME route". ``Encoder.region_pool`` is a plain method, so the old
    # predicate said yes even for Alpha-CLIP, whose adapter implements no
    # patch-bag path at all — it was admitted here and would have died at the
    # first forward. The runner's own per-method guard is what refuses an
    # individual row a column cannot serve.
    _can_region_readout,
    consumes_masks=True,
)
DATASETS["imagenet_s"] = DatasetSpec(
    "imagenet_s",
    frozenset({"split", "classnames"}),
    # masked_classification is the Alpha-CLIP ablation matrix; region_recognition
    # is the SAME map-head mask pooling the rest of the suite uses (ImageNet-S
    # ships one merged GT foreground per image, so it is a 1-region-per-image
    # region dataset exactly like COCO/SACo -- and unlike imagenet_a/objectnet it
    # needs NO SAM3 prompt, the mask is ground truth).
    frozenset({"masked_classification", "region_recognition"}),
    display_label=lambda b: f"ImageNet-S919 ({b['split']}, {b['classnames']} names)",
    key=lambda b: f"imagenet_s_{b['split']}_{b['classnames']}",
    # Only validation has public masks (test masks live on the eval server;
    # training masks are deliberately not installed) — fail fast on a typo.
    # `classnames` picks the text vocabulary (datasets/prompts/imagenet/):
    # openai = CLIP's prompt-engineered names (the Alpha-CLIP protocol),
    # categories = the repo's concise names,
    # typeof = verbose "…, a type of …" names. In label AND key so two
    # vocabularies can coexist in one config without colliding.
    allowed_values={
        "split": frozenset({"validation"}),
        "classnames": frozenset({"categories", "typeof", "openai"}),
    },
)

# --------------------------------------------------------------------------- #
# ReImageNet box-level region recognition (loader in
# evaluation/dense/reimagenet_boxes/). Plugs into the existing generic
# region_recognition task rather than a bespoke task — ReImageNet boxes carry
# at most a handful of admissible labels each (no vocabulary object needed), so
# GTInstance's multi-label ``extra_labels`` field is enough. ReImageNet ships no
# pixels of its own — its images live in the ImageNet-1k val tree, a different dataset
# root than the annotation file — so ``images_root`` is a required,
# explicit bench-entry key. Only one split exists: reannotation.jsonl
# reannotates the ImageNet-1k *validation* set.
#
# Union of the registration (images_root / exclude_crowd_boxes /
# test_reimagenet, region_recognition) and the detect->refine extensions:
# ``min_distinct_classes`` (the hard multi-class subset) and
# ``expand_equivalents`` (credit ImageNet's duplicate-id siblings) are OPTIONAL
# keys, defaulted by the loader, so a plain entry that omits them still
# validates; and the ladder's extra tasks (detector_recognition et al.) are in
# the supported set, capability-gated by the runner.
# --------------------------------------------------------------------------- #
DATASETS["reimagenet"] = DatasetSpec(
    "reimagenet",
    frozenset({"split", "images_root", "exclude_crowd_boxes"}),
    _REIMAGENET_TASKS,
    display_label=lambda b: (
        f"ReImageNet ({b['split']}"
        + (f", min_distinct_classes={b['min_distinct_classes']}" if b.get("min_distinct_classes") else "")
        + ")"
    ),
    key=lambda b: (
        f"reimagenet_{b['split']}"
        + (f"_mdc{b['min_distinct_classes']}" if b.get("min_distinct_classes") else "")
    ),
    allowed_values={"split": frozenset({"test_reimagenet"})},
    optional_keys=frozenset({"min_distinct_classes", "expand_equivalents", "stratified"}),
)

# --------------------------------------------------------------------------- #
# Visual Genome dev-val (loader/runners in evaluation/dense/visual_genome/).
#
# VG is the *development* half of the dense eval: the set you may select
# checkpoints on. It supports the shared ``region_recognition`` task — on purpose,
# so the dev metric and the reported test metric are the same code path — plus two
# probes only VG can express:
#
#   attribute_recognition — the adjective ranked against its family siblings with
#       the noun held fixed ("a red car" vs "a blue car"). Nothing else in the
#       matrix tests attribute grounding, which is what region pooling should buy.
#   region_caption        — within-image region↔phrase retrieval over VG's human
#       region descriptions. Needs no vocabulary; the negatives are the other
#       regions of the same scene.
#
# VG ships **boxes only** — no masks — so the three mask-consuming tasks
# (zeroshot_segmentation, and the mask ``source`` of region_recognition /
# region_multilabel) are excluded, and the loader refuses ``load_masks=True``.
# The benchmark entry requires ``shard`` + ``images_root``: the eval reads a
# frozen shard built once by evaluation/dense/visual_genome/build.py, never the 2.3 GB
# of raw VG JSON (see evaluation/dense/visual_genome/schema.py).
# --------------------------------------------------------------------------- #
TASKS["attribute_recognition"] = TaskSpec(
    "attribute_recognition",
    frozenset({"families", "template"}),
    _has("region_pool"),
    consumes_masks=False,
)
TASKS["region_caption"] = TaskSpec(
    "region_caption",
    frozenset(),
    _has("region_pool"),
    consumes_masks=False,
)
DATASETS["visual_genome"] = DatasetSpec(
    "visual_genome",
    frozenset({"shard", "images_root"}),
    frozenset({"region_recognition", "attribute_recognition", "region_caption",
               "region_multilabel"}),
    display_label=lambda b: f"Visual Genome ({Path(str(b['shard'])).stem})",
    key=lambda b: f"visual_genome_{Path(str(b['shard'])).stem}",
)

# --------------------------------------------------------------------------- #
# Referring-expression benchmarks (loaders/runners in evaluation/dense/refexp/).
# Registered AFTER the ``_ALL_TASKS`` snapshot so each task stays scoped to the
# refexp datasets whose loader produces the RefExpSample structure it needs
# (candidate boxes/masks + expression sentences) — the saco_gold/coco loaders
# cannot provide these. Protocol A (``refexp_rec``) ranks candidate boxes for an
# expression; Protocol B (``refexp_mask_cls``) ranks candidate masks (consumes
# GT masks). RefCOCOg has no mask-cls track (its regions are box-only in this
# suite); PhraseCut is mask-cls only.
# --------------------------------------------------------------------------- #
#: Hyperparameters for the model-native readouts (Alpha-CLIP's alpha channel,
#: MaskInversion) — see :class:`evaluation.dense.region_embedders.RegionEmbedOptions`.
#: OPTIONAL on every readout-axis task so adding the axis did not invalidate a
#: single shipped config; the block is REQUIRED (fail-fast, inside the parser)
#: the moment a ``mask_inversion`` readout is actually requested.
_READOUT_OPTIONS_KEY = frozenset({"readout_options"})

TASKS["refexp_rec"] = TaskSpec(                     # Protocol A (zero-shot REC)
    "refexp_rec",
    frozenset({"candidate_sources", "readouts", "iou_thr", "min_overlap"}),
    _can_region_readout,
    optional_option_keys=_READOUT_OPTIONS_KEY,
)
TASKS["refexp_mask_cls"] = TaskSpec(                 # Protocol B (MaskInversion)
    "refexp_mask_cls",
    frozenset({"readouts", "mask_threshold"}),
    _can_region_readout,
    consumes_masks=True,
    optional_option_keys=_READOUT_OPTIONS_KEY,
)

_REFEXP_DISPLAY = {
    "refcoco": "RefCOCO",
    "refcoco+": "RefCOCO+",
    "refcocog": "RefCOCOg (UMD)",
    "phrasecut": "PhraseCut",
}

# Config-time split enum, enforced via ``DatasetSpec.allowed_values`` in
# ``validate_benchmark_datasets`` (additive — the loaders keep their own
# fail-fast). These MIRROR the loaders' provisioning, which is the source of
# truth: ``refer_parser.REFEXP_VARIANTS`` (RefCOCO/+/g use the UNC ``unc``/``umd``
# splits — RefCOCOg's UMD release provisions only train/val/test, no testA/testB)
# and ``phrasecut_parser.PHRASECUT_SPLITS`` (adds its own ``miniv``). Kept as
# literals here (not imported) to match the reimagenet idiom and to
# avoid pulling the refexp runtime into this module's import.
_REFEXP_SPLITS = {
    "refcoco": frozenset({"train", "val", "testA", "testB"}),
    "refcoco+": frozenset({"train", "val", "testA", "testB"}),
    "refcocog": frozenset({"train", "val", "test"}),
    "phrasecut": frozenset({"train", "val", "test", "miniv"}),
}


def _refexp_dataset_spec(name: str, tasks: frozenset[str]) -> DatasetSpec:
    return DatasetSpec(
        name, frozenset({"split"}), tasks,
        display_label=lambda b, _n=name: f"{_REFEXP_DISPLAY[_n]} ({b['split']})",
        # '+' would leak into filenames via the key — normalise it.
        key=lambda b, _n=name: f"{_n.replace('+', 'plus')}_{b['split']}",
        allowed_values={"split": _REFEXP_SPLITS[name]},
    )


DATASETS["refcoco"] = _refexp_dataset_spec(
    "refcoco", frozenset({"refexp_rec", "refexp_mask_cls"}))
DATASETS["refcoco+"] = _refexp_dataset_spec(
    "refcoco+", frozenset({"refexp_rec", "refexp_mask_cls"}))
DATASETS["refcocog"] = _refexp_dataset_spec(
    "refcocog", frozenset({"refexp_rec"}))
DATASETS["phrasecut"] = _refexp_dataset_spec(
    "phrasecut", frozenset({"refexp_mask_cls"}))

# --------------------------------------------------------------------------- #
# LVIS v1 macro region-recognition (CLOC Table-2 protocol; loader/runner in
# evaluation/dense/lvis/). Registered AFTER the ``_ALL_TASKS`` snapshot so the
# task stays scoped to the LvisVocabulary its loader returns (per-class
# synonyms/frequency metadata the text pipeline and macro/rare-common-frequent
# bands need) — the saco_gold/coco loaders cannot provide this. LVIS ships no
# images of its own — its ``coco_url`` resolves into the existing COCO
# train2017/val2017 trees — so no ``images_root`` key is needed (unlike
# ReImageNet).
# --------------------------------------------------------------------------- #
TASKS["lvis_region_recognition"] = TaskSpec(
    "lvis_region_recognition",
    frozenset({"sources", "mask_threshold", "keep_parenthetical", "template",
               "baselines"}),
    _can_region_readout,
    consumes_masks=True,
    # `baselines` already IS this task's readout axis (region_pool is implicit),
    # so "alpha"/"mask_inversion" join it as values rather than a new key.
    optional_option_keys=_READOUT_OPTIONS_KEY,
)
DATASETS["lvis"] = DatasetSpec(
    "lvis",
    frozenset({"split"}),
    frozenset({"lvis_region_recognition"}),
    display_label=lambda b: f"LVIS v1 ({b['split']})",
    key=lambda b: f"lvis_{b['split']}",
    # Only lvis_v1_val.json is provisioned — load_lvis raises "not provisioned"
    # for anything else, but that only fires deep inside the loader; mirroring
    # ReImageNet's single-value allowed_values idiom fails the same case fast,
    # at config-validation time, before any model/data build.
    allowed_values={"split": frozenset({"val"})},
)

# --------------------------------------------------------------------------- #
# FG-OVD fine-grained caption ranking (Bianchi et al., CVPR 2024; loader/runner
# in evaluation/dense/fg_ovd/). Registered AFTER the ``_ALL_TASKS`` snapshot so
# the task stays scoped to the FgOvdSample structure its loader returns (a
# per-object positive caption + its own hard-negative captions, grouped by
# ``track``) — the saco_gold/coco loaders cannot provide this. Like LVIS,
# FG-OVD ships no images of its own — its ``file_name``/``coco_url`` resolve
# into the existing COCO train2017/val2017 trees. ``tracks`` (a list, not a
# scalar) has a closed value set — the loader itself fails fast on an unknown
# track (see ``evaluation.dense.fg_ovd.loader.load_fg_ovd``) — but the
# ``DatasetSpec.allowed_values`` mechanism only enum-checks a single scalar
# key (see ``validate_benchmark_datasets`` below), so it does not extend to a
# list-valued key like this one without changing that mechanism; unlike LVIS's
# ``split`` there is no scalar closed-value key here to attach it to.
# --------------------------------------------------------------------------- #
TASKS["fg_ovd_ranking"] = TaskSpec(
    "fg_ovd_ranking",
    frozenset({"sources", "mask_threshold", "template"}),
    _can_region_readout,
    consumes_masks=True,
    # Unlike refexp/LVIS this task had NO readout axis — the region readout was
    # hardwired to region_pool. `readouts` is therefore optional and defaults to
    # exactly that, so every shipped fg_ovd config keeps its current numbers AND
    # its current metrics.json / prediction-store keys (see the runner's
    # ``_variant``).
    optional_option_keys=_READOUT_OPTIONS_KEY | frozenset({"readouts"}),
)
DATASETS["fg_ovd"] = DatasetSpec(
    "fg_ovd",
    frozenset({"tracks", "min_negatives"}),
    frozenset({"fg_ovd_ranking"}),
    display_label=lambda b: f"FG-OVD ({len(b['tracks'])} tracks)",
    key=lambda b: "fg_ovd",
)

# --------------------------------------------------------------------------- #
# The readout axis
#
# The four tasks above (refexp_rec / refexp_mask_cls / lvis_region_recognition /
# fg_ovd_ranking) each score a region under several READOUTS, and a readout is a
# demand on the backbone: `gap` needs a per-patch projection accepting a `head`,
# `map_global` needs a gradable attention pool head, `region_pool` needs an
# adapter with a region path. Whether a column HAS that surface is answered by
# `evaluation.dense.region_embedders.supports` (one probe per readout — the
# single source of truth); what this registry adds is the config half: WHERE each
# task declares its readouts and which names it accepts, so
# `check_encoder_readout_support` can cross the two the moment the encoders exist
# — before the first dataset load, let alone the first forward.
#
# This exists because the alternative is a mid-run crash: an encoder column used
# to accept any readout the config named and only die at the first region, after
# the models were loaded and images were being scored (a CLIP-L column requesting
# `map_global` raised NotImplementedError; one requesting `gap` raised TypeError
# on the `head` kwarg). Both cost a multi-hour GPU allocation each.
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ReadoutAxis:
    """Where one task declares its readouts, and which names it accepts.

    Args:
        option_key: the task option holding the readout list (``readouts``, or
            LVIS's ``baselines``).
        declarable: the readout names this task's ``option_key`` accepts — the
            per-task SUBSET of ``region_embedders.REGION_READOUTS`` (a refexp
            table has no ``map_global`` row; an FG-OVD one only ``region_pool``
            plus the model-native pair). Mirrors the runner's own tuple; the
            tests assert the two agree.
        default: readouts the runner uses when ``option_key`` is ABSENT. Promised
            exactly like a declared one (fg_ovd's runner raises if no column can
            serve its default), so they join the promised set.
        implicit: readouts the runner ALWAYS adds, whether or not the config asks
            (LVIS's built-in ``region_pool`` headline row). Never a config
            promise — a column that cannot serve one simply has no such row, and
            that is logged, not fatal (the precedent set in the LVIS runner).
    """

    option_key: str
    declarable: frozenset[str]
    default: frozenset[str] = frozenset()
    implicit: frozenset[str] = frozenset()


#: The model-native readouts, taken from their one owner rather than respelled
#: here: each of the three runner tuples below builds its own axis as
#: ``(<its token readouts>, *REGION_EMBEDDERS)``, so a new member (the
#: MaskInversion variants and ``key_bias_pool`` joined ``alpha`` /
#: ``mask_inversion`` this way) has to reach the declarable sets too or every
#: config naming it fails validation while the runner would have served it.
#: tests/test_region_embedders.py::TestReadoutAxisRegistry pins the agreement.
_EMBEDDER_READOUTS = frozenset(REGION_EMBEDDERS)

#: Readout names shared by the two refexp protocols (see
#: ``evaluation.dense.refexp.readouts.READOUTS``).
_REFEXP_READOUTS = (
    frozenset({"region_pool", "gap", "crop", "value_pool"}) | _EMBEDDER_READOUTS
)

READOUT_AXIS: dict[str, ReadoutAxis] = {
    "refexp_rec": ReadoutAxis("readouts", _REFEXP_READOUTS),
    "refexp_mask_cls": ReadoutAxis("readouts", _REFEXP_READOUTS),
    # `baselines` is LVIS's readout list; `region_pool` is the task's built-in
    # headline row and is deliberately NOT declarable there (see the runner's
    # `_BASELINES`).
    "lvis_region_recognition": ReadoutAxis(
        "baselines",
        frozenset({"crop", "map_global", "gap", "value_pool"}) | _EMBEDDER_READOUTS,
        implicit=frozenset({"region_pool"}),
    ),
    # This task's axis was added late: with no `readouts` key it is the historical
    # single conditioned-MAP readout (see the runner's `_DEFAULT_READOUT`).
    # `crop` joined late, so it is NOT in `default`: a shipped config that names
    # no readouts keeps its historical single conditioned-MAP row rather than
    # silently gaining a second one (and a second full pass over the tracks).
    # `value_pool` joined for the same reason `crop` did: the paper table's
    # MaskCLIP value-pooling row is a READOUT of the frozen base column and had
    # no way to reach this benchmark, so its FG-OVD cell was blank while its
    # region-grid and LVIS cells were filled. Not in `default` — a config that
    # names no readouts keeps its historical single conditioned-MAP row.
    "fg_ovd_ranking": ReadoutAxis(
        "readouts",
        frozenset({"region_pool", "crop", "value_pool"}) | _EMBEDDER_READOUTS,
        default=frozenset({"region_pool"}),
    ),
    # Protocol B joined the axis for the same reason FG-OVD did: the paper
    # table's `crop` and Alpha-CLIP `alpha` rows had no way to reach these two
    # columns. `value_pool` joined later on the same argument — and it is the
    # readout with the strongest claim to this benchmark of all of them, since
    # MaskCLIP/CLIPSelf value pooling was designed for exactly this open-vocab
    # segmentation setting. `default` keeps a config that names no readouts on
    # the historical single conditioned-MAP row.
    "seg_gtmask_retrieval": ReadoutAxis(
        "readouts",
        frozenset({"region_pool", "crop", "value_pool"}) | _EMBEDDER_READOUTS,
        default=frozenset({"region_pool"}),
    ),
}


def readouts_of(task_name: str, opts) -> tuple[list[str], list[str]]:
    """Split one task entry's readouts into ``(promised, implicit)``.

    ``promised`` are the rows the CONFIG asked for (its ``option_key`` list, or
    the task's ``default`` when the key is absent) — a promise of a result
    column, so one no encoder can serve is an error. ``implicit`` are the rows
    the runner adds on its own; a column that cannot serve one just has no such
    row. Both lists are de-duplicated in declaration order. Returns two empty
    lists for a task with no readout axis.
    """
    axis = READOUT_AXIS.get(str(task_name))
    if axis is None:
        return [], []
    keys = set(opts.keys()) if opts is not None and len(opts) else set()
    if axis.option_key in keys:
        declared = [str(r) for r in opts[axis.option_key]]
    else:
        declared = sorted(axis.default)
    return list(dict.fromkeys(declared)), sorted(axis.implicit)


#: Values of the top-level ``unsupported_readouts`` key: what to do with a
#: promised readout that none of the loaded columns can serve. ``error`` refuses
#: the run; ``skip`` drops that readout for the run with one log line. The key is
#: required in every config that has a readout-axis task (it is declared in
#: ``conf/eval/dense_bench.yaml``); there is no default in code.
UNSUPPORTED_READOUT_POLICIES: frozenset[str] = frozenset({"error", "skip"})

#: Every readout name some readout-axis task accepts or always adds — the names
#: the optional top-level ``readouts_filter`` list may contain.
KNOWN_AXIS_READOUTS: frozenset[str] = frozenset().union(
    *(axis.declarable | axis.implicit | axis.default for axis in READOUT_AXIS.values())
)


def _axis_tasks(cfg) -> list[tuple[int, str, object]]:
    """``(benchmark index, task name, task options)`` for every readout-axis task."""
    out = []
    for i, bench in enumerate(cfg.benchmarks):
        tasks = bench.get("tasks") or {}
        for task_name in tasks:
            if str(task_name) in READOUT_AXIS:
                out.append((i, str(task_name), tasks[task_name]))
    return out


def unsupported_readout_policy(cfg) -> str:
    """The config's ``unsupported_readouts`` value, validated (required key)."""
    if "unsupported_readouts" not in cfg:
        raise ValueError(
            "eval config: missing `unsupported_readouts` — required when a benchmark "
            "has a readout-axis task (refexp_rec, refexp_mask_cls, "
            "lvis_region_recognition, fg_ovd_ranking, seg_gtmask_retrieval). Set it "
            f"to one of {sorted(UNSUPPORTED_READOUT_POLICIES)} "
            "(conf/eval/dense_bench.yaml declares `error`)."
        )
    policy = str(cfg.unsupported_readouts)
    if policy not in UNSUPPORTED_READOUT_POLICIES:
        raise ValueError(
            f"eval config: unsupported_readouts={policy!r} is not valid; "
            f"allowed: {sorted(UNSUPPORTED_READOUT_POLICIES)}."
        )
    return policy


def readouts_filter_of(cfg) -> frozenset[str] | None:
    """The optional top-level ``readouts_filter`` as a set (``None`` = no filter)."""
    filt = cfg.get("readouts_filter")
    if filt is None:
        return None
    return frozenset(str(r) for r in filt)


def filtered_readouts(task_name: str, opts, readouts_filter) -> tuple[list[str], list[str]]:
    """:func:`readouts_of`, with the promised list narrowed by ``readouts_filter``.

    The filter keeps the promised readouts it names, in declaration order. It
    never removes an implicit readout: the runner computes those whether or not
    they are asked for, so :func:`validate_eval_config` requires a filter to name
    them (see there) rather than pretend to drop them.
    """
    promised, implicit = readouts_of(task_name, opts)
    if readouts_filter is not None:
        promised = [r for r in promised if r in readouts_filter]
    return promised, implicit


def _validate_readout_controls(cfg) -> None:
    """Check ``unsupported_readouts`` and ``readouts_filter`` (config-only half)."""
    axis_tasks = _axis_tasks(cfg)
    if axis_tasks or "unsupported_readouts" in cfg:
        unsupported_readout_policy(cfg)
    filt = readouts_filter_of(cfg)
    if filt is None:
        return
    unknown = filt - KNOWN_AXIS_READOUTS
    if unknown:
        raise ValueError(
            f"readouts_filter: unknown readout(s) {sorted(unknown)}; "
            f"allowed: {sorted(KNOWN_AXIS_READOUTS)}."
        )
    if not filt:
        raise ValueError("readouts_filter is empty — use null for no restriction.")
    matched: set[str] = set()
    for i, tname, opts in axis_tasks:
        where = f"benchmarks[{i}] ({cfg.benchmarks[i]['dataset']}).tasks.{tname}"
        declared, implicit = readouts_of(tname, opts)
        promised, _ = filtered_readouts(tname, opts, filt)
        matched |= set(promised) | (set(implicit) & filt)
        missing_implicit = [r for r in implicit if r not in filt]
        if missing_implicit:
            raise ValueError(
                f"{where}: readouts_filter={sorted(filt)} omits {missing_implicit}, "
                "which this task always reports (its built-in row). Add "
                f"{missing_implicit} to the filter."
            )
        if not promised and not implicit:
            raise ValueError(
                f"{where}: readouts_filter={sorted(filt)} leaves this task no readout "
                f"(it declares {declared})."
            )
    unmatched = filt - matched
    if unmatched:
        raise ValueError(
            f"readouts_filter: {sorted(unmatched)} matched no readout of any task in "
            "this config."
        )

# --------------------------------------------------------------------------- #
# Open-vocabulary semantic segmentation (TextRegion suite; loaders/runners in
# evaluation/dense/ovseg/). Registered AFTER the ``_ALL_TASKS`` snapshot so the
# three protocols stay scoped to the SegSample structure the ``semseg`` loader
# returns (a per-image derived label map + the benchmark's vendored vocabulary)
# — the saco_gold/coco loaders cannot provide these. Protocol B
# (``seg_gtmask_retrieval``) ranks each GT-mask region against the vocabulary;
# Protocol C (``patchtext_seg``) is per-patch argmax mIoU; Protocol A
# (``ovseg_regions``) is the SAM2.1 region-token segmentation pipeline. semseg
# ships no COCO images of its own — its label maps derive from the COCO-Stuff
# pixelmaps / instances JSON under the shared COCO tree (see ovseg/data.py).
# None of the three consume GT *instance* masks (they read per-pixel label
# maps, decoded lazily by the loader), so all default consumes_masks=False.
# --------------------------------------------------------------------------- #
TASKS["seg_gtmask_retrieval"] = TaskSpec(          # Protocol B (MaskInversion)
    "seg_gtmask_retrieval",
    frozenset({"mask_threshold"}),
    # Was `_has("region_pool")`: with a readout axis the question is no longer
    # "does this column have region_pool" but "can it produce a region embedding
    # by SOME readout" — an Alpha-CLIP column implements no patch-bag path at all
    # and would previously have been admitted here and failed at the first
    # forward. Same predicate the other three readout-axis tasks use.
    _can_region_readout,
    # Like fg_ovd, this task had NO readout axis — the region readout was
    # hardwired to region_pool — so `readouts` is optional and defaults to
    # exactly that. Every shipped ovseg config therefore keeps its current
    # numbers AND its current metrics.json keys (the runner's `_metric_key`
    # leaves the default readout's spelling bare).
    optional_option_keys=_READOUT_OPTIONS_KEY | frozenset({"readouts"}),
)
TASKS["patchtext_seg"] = TaskSpec(                 # Protocol C (TCL argmax mIoU)
    "patchtext_seg",
    frozenset({"sliding_window", "prob_thd"}),
    _has("dense_patch_features"),
)
TASKS["ovseg_regions"] = TaskSpec(                 # Protocol A (TextRegion suite)
    "ovseg_regions",
    frozenset({"sam", "conditioning", "mask_threshold", "region_logit_scale",
               "prob_thd", "multi_resolution", "global_patch_filter",
               "global_patch_threshold"}),
    _has("region_pool"),
)

_SEMSEG_DISPLAY = {
    "cocostuff": "COCO-Stuff-171", "coco_object": "COCO-Object-81",
}
DATASETS["semseg"] = DatasetSpec(
    "semseg",
    frozenset({"name", "split"}),
    frozenset({"seg_gtmask_retrieval", "patchtext_seg", "ovseg_regions"}),
    display_label=lambda b: f"{_SEMSEG_DISPLAY[str(b['name'])]} ({b['split']})",
    key=lambda b: f"semseg_{b['name']}_{b['split']}",
    # ``name`` selects the vendored vocabulary + derived-label flavour and is a
    # scalar closed value set: the loader fails fast on anything else (``load_semseg``
    # raises "unknown semseg benchmark" — evaluation/dense/ovseg/data.py, the
    # ``if name not in _LOADERS`` guard), and the display_label above would KeyError
    # on an unknown name. Mirroring the LVIS/refexp idiom, the closed set is
    # enum-checked at config-validation time so a typo fails before any model/data
    # build. ``split`` stays open (the loader maps it straight to the COCO
    # ``{split}2017`` image dir — no closed set to pin, so it is loader-enforced).
    allowed_values={"name": frozenset({"cocostuff", "coco_object"})},
)

# Optional per-benchmark keys (override the top-level value for one dataset).
BENCHMARK_OPTIONAL_KEYS: frozenset[str] = frozenset({"limit"})

# --------------------------------------------------------------------------- #
# Flat views derived from the registries (public API; consumed by the runner,
# the report, and the tests). Do not hand-edit — add a registry entry instead.
# --------------------------------------------------------------------------- #

SUPPORTED_TASKS: dict[str, frozenset[str]] = {
    d.name: d.supported_tasks for d in DATASETS.values()
}
DATASET_REQUIRED_KEYS: dict[str, frozenset[str]] = {
    d.name: d.required_keys for d in DATASETS.values()
}
TASK_OPTION_KEYS: dict[str, frozenset[str]] = {
    t.name: t.option_keys for t in TASKS.values()
}
TASK_CAPABILITY: dict[str, Callable[[object], bool]] = {
    t.name: t.capability for t in TASKS.values()
}


def _validate_registry() -> None:
    """Fail fast at import on internal registry drift.

    Guards the invariants the old hand-kept parallel dicts could violate
    silently: every task has exactly one spec; every dataset only claims tasks
    that exist. (A missing capability/option key used to surface as a bare
    ``KeyError`` deep in the runner — now it can't.)
    """
    names = set(TASKS)
    assert set(TASK_OPTION_KEYS) == names == set(TASK_CAPABILITY), (
        "task registry drift: option-keys/capability/name sets disagree"
    )
    for d in DATASETS.values():
        unknown = d.supported_tasks - names
        assert not unknown, (
            f"dataset {d.name!r} lists unsupported task(s) {sorted(unknown)}; "
            f"known tasks: {sorted(names)}"
        )
    # Readout axis: every axis task exists and actually HAS the option its
    # readouts are declared in. (That the readout NAMES all have a capability
    # probe is asserted in tests/test_region_embedders.py — checking it here
    # would drag torch into importing this otherwise stdlib-only module.)
    for name, axis in READOUT_AXIS.items():
        assert name in TASKS, f"readout axis names unknown task {name!r}"
        spec = TASKS[name]
        assert axis.option_key in (spec.option_keys | spec.optional_option_keys), (
            f"task {name!r} declares no option {axis.option_key!r} to hold its readouts"
        )


_validate_registry()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def _entry_keys(entry) -> set[str]:
    """Keys of one benchmark entry (works for DictConfig and plain dicts)."""
    return set(entry.keys())


def validate_benchmark_datasets(benchmarks: Iterable) -> None:
    """Validate the dataset side of a ``benchmarks`` list (no tasks required).

    Used by single-purpose entry points that share the
    benchmark-entry shape but hard-wire their task. Checks: non-empty list,
    known dataset names, exact per-dataset key sets.
    """
    entries = list(benchmarks) if benchmarks is not None else []
    if not entries:
        raise ValueError("eval config: `benchmarks` is empty — declare at least one dataset entry.")
    for i, bench in enumerate(entries):
        keys = _entry_keys(bench)
        if "dataset" not in keys:
            raise ValueError(f"benchmarks[{i}]: missing required key `dataset`.")
        ds = str(bench["dataset"])
        if ds not in DATASETS:
            raise ValueError(
                f"benchmarks[{i}]: unknown dataset {ds!r}; known: {sorted(DATASETS)}."
            )
        required = DATASETS[ds].required_keys
        optional = DATASETS[ds].optional_keys
        present = keys - {"dataset", "tasks"}
        missing = required - present
        if missing:
            raise ValueError(f"benchmarks[{i}] ({ds}): missing dataset key(s) {sorted(missing)}.")
        unknown = present - required - optional - BENCHMARK_OPTIONAL_KEYS
        if unknown:
            raise ValueError(
                f"benchmarks[{i}] ({ds}): unknown key(s) {sorted(unknown)}; "
                f"allowed: {sorted(required | optional | BENCHMARK_OPTIONAL_KEYS)}."
            )
        # Value-validate enum keys (e.g. lvis.split) here so a typo fails
        # fast, before any model/data build — not deep in dispatch.
        for vkey, allowed in DATASETS[ds].allowed_values.items():
            if vkey in keys and str(bench[vkey]) not in allowed:
                raise ValueError(
                    f"benchmarks[{i}] ({ds}): {vkey}={bench[vkey]!r} is not valid; "
                    f"allowed: {sorted(allowed)}."
                )


def validate_eval_config(cfg) -> None:
    """Fail-fast validation of a dense-bench eval config (call before any model
    is built). Raises ``ValueError`` with an actionable message on the first
    violation; returns ``None`` when the config is well-formed.
    """
    if "benchmarks" not in cfg:
        raise ValueError("eval config: missing `benchmarks` — the task×dataset matrix.")
    validate_benchmark_datasets(cfg.benchmarks)
    for i, bench in enumerate(cfg.benchmarks):
        ds = str(bench["dataset"])
        supported = DATASETS[ds].supported_tasks
        tasks = bench.get("tasks")
        if not tasks or not len(tasks):
            raise ValueError(
                f"benchmarks[{i}] ({ds}): `tasks` is empty — name at least one of "
                f"{sorted(supported)}."
            )
        for task_name in tasks:
            tname = str(task_name)
            if tname not in TASKS:
                raise ValueError(
                    f"benchmarks[{i}] ({ds}): unknown task {tname!r}; "
                    f"known: {sorted(TASKS)}."
                )
            if tname not in supported:
                raise ValueError(
                    f"benchmarks[{i}]: task {tname!r} is not supported on {ds!r} "
                    f"(supported: {sorted(supported)})."
                )
            opts = tasks[task_name]
            opt_keys = set(opts.keys()) if opts is not None and len(opts) else set()
            expected = TASKS[tname].option_keys
            missing = expected - opt_keys
            if missing:
                raise ValueError(
                    f"benchmarks[{i}] ({ds}).tasks.{tname}: missing option(s) "
                    f"{sorted(missing)} — every task knob is explicit (fail-fast, "
                    f"no hidden defaults)."
                )
            unknown = opt_keys - (expected | TASKS[tname].optional_option_keys)
            if unknown:
                raise ValueError(
                    f"benchmarks[{i}] ({ds}).tasks.{tname}: unknown option(s) "
                    f"{sorted(unknown)}; expected {sorted(expected)}"
                    + (f" (+ optional {sorted(TASKS[tname].optional_option_keys)})"
                       if TASKS[tname].optional_option_keys else "")
                )
            # Readout NAMES are config-only knowledge, so they are checked here
            # (seconds, before any model builds); whether a loaded ENCODER can
            # serve them needs the built columns — see
            # :func:`check_encoder_readout_support`.
            axis = READOUT_AXIS.get(tname)
            if axis is not None:
                promised, _implicit = readouts_of(tname, opts)
                bad = [r for r in promised if r not in axis.declarable]
                if bad:
                    raise ValueError(
                        f"benchmarks[{i}] ({ds}).tasks.{tname}.{axis.option_key}: "
                        f"unknown readout(s) {sorted(bad)}; allowed: "
                        f"{sorted(axis.declarable)}."
                    )

    _validate_readout_controls(cfg)

    enc = cfg.get("encoders")
    if enc is None:
        raise ValueError("eval config: missing `encoders` block (base/finetuned/owlv2_*).")
    n_sources = (
        len(enc.get("base") or [])
        + len(enc.get("finetuned") or [])
        + int(bool((enc.get("owlv2_seg") or {}).get("enabled", False)))
    )
    if n_sources == 0:
        raise ValueError(
            "eval config: no encoders — `encoders.base`/`encoders.finetuned` are "
            "empty and `encoders.owlv2_seg` is disabled."
        )


def check_encoder_readout_support(cfg, encoders: Iterable) -> dict[tuple[int, str], list[str]]:
    """Cross the config's readout axis with what the BUILT columns can serve.

    Returns the readouts each readout-axis task runs for THIS run, keyed by
    ``(benchmark index, task name)``: the declared (or default) readouts, narrowed
    by ``readouts_filter`` and, under ``unsupported_readouts: skip``, by what the
    loaded columns can serve. :func:`evaluation.dense.runner.run_benchmarks`
    hands each task runner exactly this list (see :func:`effective_task_options`),
    so a skipped readout is neither computed nor reported.

    Called by ``run_benchmarks`` before the first dataset is loaded — the earliest
    moment both halves exist. It cannot move into :func:`validate_eval_config`
    (which runs before anything is built) because capability is a property of the
    loaded column: the probes in :mod:`evaluation.dense.region_embedders`
    interrogate the adapter, the backbone's self-report and a method signature,
    never a backbone name. What validation-time does catch is the readout NAMES,
    the policy value and the filter (see :func:`validate_eval_config`).

    Policy:

    - a **promised** readout (declared in the config, or the task's default, and
      kept by ``readouts_filter``) that NO capable column can serve: under
      ``unsupported_readouts: error`` → ``ValueError`` (a requested row is a
      promise of a result column); under ``skip`` → dropped from this run's list
      for that task, with one WARNING line naming the readout, the columns and
      what they lack.
    - a promised readout only SOME columns can serve → those columns are skipped
      for that readout, with an INFO line naming them and what they lack (the
      mixed table the axis exists for, e.g. an Alpha-CLIP column beside a
      SigLIP2 one). The task runners apply this per column.
    - an **implicit** readout (LVIS's built-in ``region_pool``) a column cannot
      serve → INFO only, never fatal.
    - a column left with NO row at all → ``ValueError`` under either policy: it
      would occupy a loaded model's worth of GPU and contribute nothing.

    Columns are pre-filtered by the task's own capability predicate, exactly as
    ``run_benchmarks`` does, so a column that is not in the task's table at all
    (e.g. the OWLv2 seg encoder) is not held to its readouts. A task with no
    capable column keeps its readouts — ``run_benchmarks`` owns that error.
    """
    from evaluation.dense.region_embedders import requirement_of, supports

    columns = list(encoders)
    axis_tasks = _axis_tasks(cfg)
    if not axis_tasks:
        return {}
    policy = unsupported_readout_policy(cfg)
    readouts_filter = readouts_filter_of(cfg)
    plan: dict[tuple[int, str], list[str]] = {}
    for i, tname, opts in axis_tasks:
        promised, implicit = filtered_readouts(tname, opts, readouts_filter)
        capable = [e for e in columns if TASK_CAPABILITY[tname](e)]
        if not capable:
            plan[(i, tname)] = promised
            continue
        where = f"benchmarks[{i}] ({cfg.benchmarks[i]['dataset']}).tasks.{tname}"
        kept: list[str] = []
        for readout in promised:
            serving = [e for e in capable if supports(e, readout)]
            if not serving:
                # Name the encoders, the readout AND the missing surface —
                # that is the difference between this and a mid-run
                # NotImplementedError/TypeError.
                if policy == "error":
                    raise ValueError(
                        f"{where}: readout {readout!r} was requested but none of "
                        f"the loaded encoders can serve it "
                        f"({[_enc_name(e) for e in capable]}) — {readout!r} needs "
                        f"{requirement_of(readout)}. Drop it from "
                        f"`{READOUT_AXIS[tname].option_key}` or with "
                        "`readouts_filter`, set `unsupported_readouts: skip`, or "
                        "add an encoder that provides it."
                    )
                logger.warning(
                    "%s: readout %r skipped for this run (unsupported_readouts=skip): "
                    "none of the loaded encoders (%s) can serve it — it needs %s",
                    where, readout, ", ".join(_enc_name(e) for e in capable),
                    requirement_of(readout))
                continue
            kept.append(readout)
            if len(serving) < len(capable):
                _log_skipped(where, readout, capable, serving)
        for readout in implicit:
            serving = [e for e in capable if supports(e, readout)]
            if len(serving) < len(capable):
                _log_skipped(where, readout, capable, serving)
        for enc in capable:
            if not any(supports(enc, r) for r in (*kept, *implicit)):
                raise ValueError(
                    f"{where}: encoder {_enc_name(enc)!r} can serve none of the "
                    f"readouts {sorted({*kept, *implicit})} — it would be a "
                    "column with no rows. Drop the encoder, or give the task a "
                    "readout it can serve."
                )
        plan[(i, tname)] = kept
    return plan


def effective_task_options(task_name: str, opts, readouts: list[str]):
    """``opts`` with its readout list replaced by ``readouts`` (this run's list).

    Returns ``opts`` itself when the list is unchanged, so a task whose readouts
    were not narrowed sees exactly its configured options (and a task that relies
    on its default readouts keeps the option absent). Otherwise returns a resolved
    copy with the task's readout option set to ``readouts``.
    """
    from omegaconf import OmegaConf

    axis = READOUT_AXIS[str(task_name)]
    declared, _implicit = readouts_of(task_name, opts)
    if list(readouts) == declared:
        return opts
    out = OmegaConf.to_container(opts, resolve=True)
    out[axis.option_key] = list(readouts)
    return OmegaConf.create(out)


def _enc_name(enc) -> str:
    return str(getattr(enc, "name", type(enc).__name__))


def _log_skipped(where: str, readout: str, capable: list, serving: list) -> None:
    """INFO line for a readout only some columns can serve (never fatal)."""
    from evaluation.dense.region_embedders import requirement_of

    names = {id(e) for e in serving}
    skipped = [e for e in capable if id(e) not in names]
    logger.info("%s: readout %r skipped for %d/%d column(s) (%s) — it needs %s",
                where, readout, len(skipped), len(capable),
                ", ".join(_enc_name(e) for e in skipped), requirement_of(readout))
