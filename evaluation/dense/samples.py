"""Benchmark-entry → samples: the ONE loader dispatch for the dense benchmarks.

The GT sample shapes and the per-dataset geometry loaders live dataset-side now
— the shared :class:`~datasets.instances.EvalSample` /
:class:`~datasets.instances.GTInstance` dataclasses in :mod:`datasets.instances`,
and one loader per dataset registered as an ``"instances"`` view in
``datasets.factory`` (``get_dataset_view("saco_gold", "instances")`` etc.). This
module keeps the benchmark-facing surface: re-exports of the sample shapes, and
:func:`load_benchmark_dataset`, which decodes a validated benchmark entry
(``split`` / ``year`` / ``max_negatives`` / ``images_root`` / …) into a loader
call. Every benchmark entry point routes through here, so the decoding cannot
drift between entry points.

Not every dense benchmark is a per-instance geometry dataset. The
image-classification robustness benches (ImageNet-A / ObjectNet) have no boxes
or masks — one label per whole image — so their loader stays here rather than in
a geometry ``"instances"`` view: it reads image paths + label ids through the
standard :func:`datasets.factory.get_dataset` entry point and wraps each image
in a single whole-image :class:`GTInstance`. The remaining region datasets
(ImageNet-S, ReImageNet, Visual Genome) keep their loaders in
``evaluation/dense/<dataset>/`` and are imported lazily below (they import the
sample shapes back from THIS module, so a top-level import would be circular).
"""

from __future__ import annotations

import logging
from pathlib import Path

from omegaconf import OmegaConf
from PIL import Image

from datasets.coco_instances.instances import load_coco_instances  # noqa: F401
from datasets.coco_instances.panoptic import load_coco_panoptic  # noqa: F401
from datasets.factory import get_dataset
from datasets.imagenet.imagenet_prompts import get_imagenet_classnames
from datasets.instances import (  # noqa: F401 — canonical home; re-exported
    EvalSample,
    GTInstance,
    decode_segmentation,
)
from datasets.sampling import (  # noqa: F401 — canonical home; re-exported
    deterministic_subset as _take,
    stratified_subset_indices,
)
from datasets.saco_gold.instances import load_saco_gold  # noqa: F401

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ImageNet-A / ObjectNet (classification robustness benches)
# ---------------------------------------------------------------------------

# dataset key (as used in a benchmark entry's `dataset:`) -> the ImageNet1k
# split it maps to (datasets.imagenet.imagenet1k.ImageNet1k).
_ROBUSTNESS_SPLITS: dict[str, str] = {
    "imagenet_a": "test_a",
    "objectnet": "test_object_net",
}


def _robustness_label_id(label: int | list[int]) -> int:
    """ObjectNet merges some ImageNet classes onto one folder (e.g. "Alarm
    clock" -> the analog-clock and digital-clock ImageNet classes), so
    ImageNet1k hands back a LIST of mapped ids for those folders (see
    ``get_object_net_metadata``); ImageNet-A's folders map 1:1, so its labels
    are plain ints. Either way take the first mapped class — the same
    convention ImageNet1k's own module docstring documents ("we return labels
    [409, 530]").
    """
    return int(label[0]) if isinstance(label, list) else int(label)


def _robustness_dataset(root: Path, dataset: str, split: str):
    """Build the ImageNet1k dataset for an ImageNet-A / ObjectNet bench and
    return ``(base_dataset, classnames)`` — the shared front half of
    :func:`load_imagenet_robustness` and :func:`robustness_subset_classnames`
    (split-name validation + the ``get_dataset`` handle + the full 1000-class
    vocab), so the two never diverge on how the bench is opened.
    """
    expected_split = _ROBUSTNESS_SPLITS.get(dataset)
    if expected_split is None:
        raise ValueError(
            f"unknown imagenet-robustness dataset {dataset!r}; "
            f"expected one of {sorted(_ROBUSTNESS_SPLITS)}."
        )
    if split != expected_split:
        raise ValueError(
            f"{dataset}: expected split={expected_split!r} (ImageNet1k's own "
            f"split name for this bench), got split={split!r}."
        )

    classnames = get_imagenet_classnames("categories")
    if len(classnames) != 1000:
        raise ValueError(f"expected 1000 ImageNet class names, got {len(classnames)}")

    ds_cfg = OmegaConf.create({
        "path": {"data": str(root)},
        "data": {
            "dataset": "ImageNet1k",
            "dataset_folder": "ImageNet",
            "split": split,
            "api_annotations_root": None,
            "api_annotations_required": False,
            "api_annotations_only_annotated": False,
        },
    })
    return get_dataset(ds_cfg), list(classnames)


def robustness_subset_classnames(root: Path, dataset: str, split: str) -> list[str]:
    """The benchmark's OWN present classes as classnames — 200 for ImageNet-A,
    113 for ObjectNet — sorted by ImageNet class id.

    :func:`load_imagenet_robustness` deliberately scores against the full
    1000-way vocab (see its docstring), but the STANDARD ImageNet-A/ObjectNet
    protocol restricts candidates to the classes the benchmark actually covers.
    This exposes that subset as a SECOND candidate set for the detector
    precompute to warm (its ``subset_candidate_variant``),
    so a later eval run at the restricted vocab reads its SAM3/OWLv2 detections
    back from the store instead of re-running the sweep. Not used by the default
    (1000-way) eval path.
    """
    base, classnames = _robustness_dataset(root, dataset, split)
    present = sorted({_robustness_label_id(lab) for lab in base.labels})
    return [classnames[i] for i in present]


def load_imagenet_robustness(
    root: Path,
    dataset: str,
    split: str,
    *,
    limit: int = 10,
    seed: int = 0,
) -> tuple[list[EvalSample], list[str]]:
    """Load ImageNet-A or ObjectNet as whole-image recognition samples.

    Both are image-classification robustness benches: one label per image,
    no bounding boxes or masks at all. Routed through the standard
    :func:`datasets.factory.get_dataset` entry point
    (``datasets.imagenet.imagenet1k.ImageNet1k``, splits ``test_a`` /
    ``test_object_net``) rather than a bespoke reader — unlike
    SACo-Gold/COCO/ReImageNet there is no dataset-specific geometry to parse
    here, just image paths and label ids.

    Each image becomes one :class:`EvalSample` with a SINGLE
    :class:`GTInstance` spanning the whole image (``box_xywh_norm=(0, 0, 1,
    1)``, ``mask=None``) — the region-pooled pipeline then pools over the
    entire image, i.e. "region" recognition degenerates to plain zero-shot
    classification for these two datasets.

    ``root`` is the TOP-LEVEL data root (``cfg.path.data``) — ``ImageNet1k``
    resolves its own ``<root>/ImageNet/...`` subtree internally.

    The subset is drawn with :func:`datasets.sampling.stratified_subset_indices`
    (class-stratified, never a head-slice — the ``feedback_stratified_sampling``
    lineage).

    Returns ``(samples, vocab)`` where ``vocab`` is the full 1000-class
    ImageNet vocabulary (:func:`datasets.imagenet.imagenet_prompts.get_imagenet_classnames`),
    NOT just the classes these benches cover (200 for ImageNet-A, 113 for
    ObjectNet): with no hard negatives, :meth:`EvalSample.candidate_labels`
    returns the vocab verbatim, so a subset-derived vocab would silently turn
    recognition into an easier few-way task than the real 1000-way problem.
    """
    base, classnames = _robustness_dataset(root, dataset, split)

    label_ids = [_robustness_label_id(lab) for lab in base.labels]
    keep = stratified_subset_indices(label_ids, limit, seed)

    samples: list[EvalSample] = []
    for i in keep:
        img_path = Path(base.paths[i])
        with Image.open(img_path) as im:
            w, h = im.size
        samples.append(
            EvalSample(
                image_id=img_path.stem,
                image_path=str(img_path),
                width=w,
                height=h,
                instances=[
                    GTInstance(
                        label=classnames[label_ids[i]],
                        box_xywh_norm=(0.0, 0.0, 1.0, 1.0),
                        mask=None,
                    )
                ],
            )
        )
    return samples, list(classnames)


# --------------------------------------------------------------------------- #
# Benchmark-entry → samples: the ONE loader dispatch, shared by the dense-bench
# runner and the multilabel-bench entry point (each used to decode
# split/year/max_negatives and call the loaders itself — two copies that drifted).
# --------------------------------------------------------------------------- #

def _load_saco_bench(bench, data_root: Path, *, limit, seed, load_masks):
    return load_saco_gold(
        data_root / "SACoGold", str(bench["split"]),
        limit=limit, seed=seed, load_masks=load_masks,
        max_negatives=int(bench["max_negatives"]),
    )


def _load_coco_bench(bench, data_root: Path, *, limit, seed, load_masks):
    return load_coco_instances(
        data_root / "COCO", split=str(bench["split"]), year=int(bench["year"]),
        limit=limit, seed=seed, load_masks=load_masks,
    )


def _load_coco_panoptic_bench(bench, data_root: Path, *, limit, seed, load_masks):
    return load_coco_panoptic(
        data_root / "COCO", split=str(bench["split"]), year=int(bench["year"]),
        limit=limit, seed=seed, load_masks=load_masks,
        things_only=bool(bench["things_only"]),
        thing_box_scale=float(bench["thing_box_scale"]),
        min_region_size=int(bench["min_region_size"]),
        max_region_size=int(bench["max_region_size"]),
    )


def _load_imagenet_robustness_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # No masks to decode either way (no GT geometry at all) — like
    # ReImageNet, load_masks is accepted only for _BENCH_LOADERS signature
    # parity, it is a no-op here.
    return load_imagenet_robustness(
        data_root, str(bench["dataset"]), str(bench["split"]), limit=limit, seed=seed,
    )


# name → loader-adapter (mirrors evaluation.dense.config.DATASETS keys).
_BENCH_LOADERS = {
    "saco_gold": _load_saco_bench,
    "coco": _load_coco_bench,
    "coco_panoptic": _load_coco_panoptic_bench,
    "imagenet_a": _load_imagenet_robustness_bench,
    "objectnet": _load_imagenet_robustness_bench,
}


def _load_imagenet_s_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: evaluation.dense.imagenet_s.samples imports EvalSample from
    # THIS module, so a top-level import here would be circular. Images are not
    # copied — each mask resolves through the official (non-identity) mapping
    # into the existing ImageNet val tree next to the ImageNet-S annotations.
    from evaluation.dense.imagenet_s.samples import load_imagenet_s

    return load_imagenet_s(
        data_root / "ImageNet-S", split=str(bench["split"]),
        classnames=str(bench["classnames"]),
        limit=limit, seed=seed, load_masks=load_masks,
    )


_BENCH_LOADERS["imagenet_s"] = _load_imagenet_s_bench


def _load_reimagenet_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: the loader imports EvalSample/GTInstance from this module, so
    # a top-level import would be circular. ReImageNet ships no masks, so
    # ``load_masks`` is accepted (dispatch calls every adapter with the same
    # signature) but unused. ReImageNet's images live in a different dataset
    # tree than its annotations, so the bench entry supplies ``images_root``
    # explicitly rather than us guessing the ImageNet-1k val layout.
    from evaluation.dense.reimagenet_boxes.loader import load_reimagenet_boxes

    # min_distinct_classes / expand_equivalents are optional extensions
    # (default 0 / False = the plain behaviour): the hard multi-class subset, and
    # ImageNet eq-class credit. Both are optional
    # bench keys, so a plain reimagenet entry that omits them is unchanged.
    return load_reimagenet_boxes(
        data_root / "ReImageNet", Path(str(bench["images_root"])),
        split=str(bench["split"]), limit=limit, seed=seed,
        exclude_crowd_boxes=bool(bench["exclude_crowd_boxes"]),
        min_distinct_classes=int(bench.get("min_distinct_classes", 0)),
        expand_equivalents=bool(bench.get("expand_equivalents", False)),
        stratified=bool(bench.get("stratified", False)),
    )


_BENCH_LOADERS["reimagenet"] = _load_reimagenet_bench


def _load_vg_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: the VG loader imports EvalSample/GTInstance from THIS module,
    # so a top-level import would be circular.
    from evaluation.dense.visual_genome.loader import load_visual_genome

    # VG ships boxes only. A task asking to pool from masks would silently fall
    # back to the box path (``region_patch_indices`` checks ``mask is not None``)
    # and the report would then claim mask-conditioned numbers that are really
    # box-conditioned. Refuse at load time, before any model is built.
    for task in ("region_recognition", "region_multilabel"):
        opts = (bench.get("tasks") or {}).get(task)
        if opts is not None and str(opts.get("source", "")) == "mask":
            raise ValueError(
                f"visual_genome.tasks.{task}.source=mask: Visual Genome has no "
                "segmentation masks — only boxes. Set source=box (the VG regions "
                "are boxes, and a silent box fallback would mislabel the results)."
            )
    return load_visual_genome(
        Path(str(bench["shard"])), Path(str(bench["images_root"])),
        limit=limit, seed=seed, load_masks=False,   # VG has no masks, ever
    )


_BENCH_LOADERS["visual_genome"] = _load_vg_bench


def _load_refexp_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: evaluation.dense.refexp.samples_refexp imports _take /
    # decode_segmentation from THIS module, so a top-level import here would be
    # circular. One adapter serves all four refexp dataset keys; the returned
    # samples are RefExpSample (duck-compatible with EvalSample for the cache).
    from evaluation.dense.refexp.samples_refexp import load_refexp_benchmark

    return load_refexp_benchmark(bench, data_root, limit=limit, seed=seed, load_masks=load_masks)


_BENCH_LOADERS.update({
    name: _load_refexp_bench for name in ("refcoco", "refcoco+", "refcocog", "phrasecut")
})


def _load_lvis_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: evaluation.dense.lvis.loader imports EvalSample from THIS
    # module, so a top-level import here would be circular. LVIS images are
    # COCO images (val spans BOTH train2017 and val2017) — no LVIS image tree.
    from evaluation.dense.lvis.loader import load_lvis

    return load_lvis(
        data_root / "LVIS", coco_root=data_root / "COCO", split=str(bench["split"]),
        limit=limit, seed=seed, load_masks=load_masks,
    )


_BENCH_LOADERS["lvis"] = _load_lvis_bench


def _load_fg_ovd_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: evaluation.dense.fg_ovd.loader imports EvalSample/_take from
    # THIS module, so a top-level import here would be circular. FG-OVD images
    # are PACO-LVIS = COCO images (spanning train2017 and val2017), resolved via
    # each image's split-prefixed file_name — no FG-OVD image tree.
    from evaluation.dense.fg_ovd.loader import load_fg_ovd

    return load_fg_ovd(
        data_root / "FG-OVD", coco_root=data_root / "COCO",
        tracks=[str(t) for t in bench["tracks"]],
        limit=limit, seed=seed, load_masks=load_masks,
        min_negatives=int(bench["min_negatives"]),
    )


_BENCH_LOADERS["fg_ovd"] = _load_fg_ovd_bench


def _load_semseg_bench(bench, data_root: Path, *, limit, seed, load_masks):
    # Lazy import: evaluation.dense.ovseg.data imports _take /
    # decode_segmentation from THIS module, so a top-level import here would be
    # circular. One adapter serves all semantic-seg benchmarks (selected by
    # the entry's ``name``); the returned samples are label-map SegSamples
    # (duck-compatible with EvalSample for the feature cache), so ``load_masks``
    # does not apply — GT label maps are always decoded lazily per image.
    from evaluation.dense.ovseg.data import load_semseg

    return load_semseg(
        data_root, str(bench["name"]), str(bench["split"]), limit=limit, seed=seed,
    )


_BENCH_LOADERS["semseg"] = _load_semseg_bench


def load_benchmark_dataset(
    bench, data_root: Path, *, limit: int, seed: int, load_masks: bool,
) -> tuple[list[EvalSample], list[str]]:
    """Load one validated benchmark entry's dataset → ``(samples, vocab)``.

    The single source for "given a benchmark entry, produce samples".
    :func:`evaluation.dense.runner.run_benchmarks` and the other benchmark entry
    points route through here, so the split/year/max_negatives decoding cannot
    drift between them.
    ``bench["dataset"]`` is already validated against
    :data:`evaluation.dense.config.DATASETS`.
    """
    return _BENCH_LOADERS[str(bench["dataset"])](
        bench, data_root, limit=limit, seed=seed, load_masks=load_masks,
    )
