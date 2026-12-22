"""Dataset factory.

Single entry-point that reads a Hydra ``cfg`` and instantiates the right
dataset class, wiring API annotations automatically.

Usage::

    from datasets.factory import get_dataset

    ds = get_dataset(cfg)                  # cfg.data.dataset selects the class
    ds = get_dataset(cfg, transform=t)     # optional torchvision transform
    ds = get_dataset(cfg, split="train")   # override cfg.data.split

Config keys consumed from ``cfg.data``
--------------------------------------
All keys are defined in ``conf/data/base.yaml`` and its per-dataset
overrides.

=============================================  =============================
Key                                            Effect
=============================================  =============================
``dataset``                                    Class name string (required)
``dataset_folder``                             Subdirectory under ``cfg.path.data``
``split``                                      Split name passed to constructor
                                               (overridable via the ``split=``
                                               argument)
``api_annotations_root``                       Path to annotation dir; ``null``
                                               disables annotations
``api_annotations_required``                   If true, fail when annotations are
                                               disabled or no files were found
``api_annotations_only_annotated``             Filter to annotated images only
``api_annotations_schema``                     Schema name for parsing; default
                                               ``"objects_parts_structured"``.
                                               Set to ``"classify_ow"`` to use
                                               :class:`ClassifyOwAnnotationSource`
``api_annotations_key_index``                  Optional frozen key-index file
                                               (one key per line) pinning the
                                               annotation source to a snapshot
                                               of a still-growing store; see
                                               ``scripts/preprocess/freeze_annot_index.py``
``index_path``                                 DataComp / LaionMini only:
                                               explicit manifest path; overrides
                                               ``root + split`` resolution
``prompt_name``                                VisualGenome / CC3M: prompt
                                               subdirectory embedded in the
                                               annotation key
``year``                                       CocoCaptions only: annotation /
                                               image year (e.g. ``2017``)
``view``                                       Optional ``conf/data/view`` group
                                               (``view.name`` + that view's own
                                               knobs). Non-null wraps the base
                                               dataset in a derived-dataset view
                                               from ``_VIEWS`` (e.g.
                                               ``hierarchy_crops``); null = none
=============================================  =============================
"""
from __future__ import annotations

from importlib import import_module
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from datasets.annotations import AnnotationSource
from datasets.api_annotations import ApiAnnotationSource, ClassifyOwAnnotationSource
from datasets.aokvqa.aokvqa import AOKVQA
from datasets.cc3m.cc3m import CC3M
from datasets.cc3m_wds.cc3m_grounded import CC3MGroundedWebDataset
from datasets.cc3m_wds.cc3m_recap import CC3MReCaptionWebDataset
from datasets.cc3m_wds.cc3m_wds import CC3MWebDataset
from datasets.datacomp.recap_datacomp import RecapDataCompWebDataset
from datasets.coco_captions.coco_captions import CocoCaptions
from datasets.coco_instances.coco_instances import CocoInstances
from datasets.coco_semantic.coco_semantic import CocoSemantic
from datasets.datacomp.datacomp import DataComp
from datasets.hierarchy_crops import HierarchyConfig, HierarchyCrops
from datasets.imagenet.imagenet1k import ImageNet1k
from datasets.imagenet.imagenet_f import ImageNetF
from datasets.imagenet.imagenet_hier_multi import ImageNetHier
from datasets.laion.laion_mini import LaionMini
from datasets.saco_gold.saco_gold import SACoGold
from datasets.visual_genome.visual_genome import VisualGenome
from datasets.vqav2.vqav2 import VQAv2

# Image-level datasets, instantiable directly by name.
_REGISTRY: dict[str, type] = {
    "AOKVQA": AOKVQA,
    "CC3M": CC3M,
    "CocoCaptions": CocoCaptions,
    "CocoInstances": CocoInstances,
    "CocoSemantic": CocoSemantic,
    "ImageNet1k": ImageNet1k,
    "ImageNetF": ImageNetF,
    "ImageNetHier": ImageNetHier,
    "DataComp": DataComp,
    # Recap-DataComp images extracted to a CC3M-style <shard>/<stem>.jpg tree
    # (scripts/preprocess/extract_wds_annotated.py). The CC3M *class* is the
    # right loader for that layout; the DataComp class is NOT — it is bound to
    # the tar-shard subset layout whose index files hold absolute tar paths with
    # an incompatible stem→image mapping. Aliased (not `dataset: CC3M`) so
    # configs and W&B don't claim a DataComp run trained on CC3M.
    "RecapDataComp": CC3M,
    "LaionMini": LaionMini,
    "SACoGold": SACoGold,
    "VisualGenome": VisualGenome,
    "VQAv2": VQAv2,
}

# Streaming (IterableDataset) datasets: read sequentially from WebDataset tar
# shards and yield ``{"image", "text"}`` items — no map-style index, no API
# annotations, no views. Built by a dedicated branch in get_dataset, not via the
# map-style _REGISTRY / _build_image_dataset path.
_STREAMING_REGISTRY: dict[str, type] = {
    "CC3MWebDataset": CC3MWebDataset,
    "CC3MReCaptionWebDataset": CC3MReCaptionWebDataset,
    "CC3MGroundedWebDataset": CC3MGroundedWebDataset,
    "RecapDataCompWebDataset": RecapDataCompWebDataset,
}

# Derived-dataset "views": each wraps a base image dataset (the one named by
# cfg.data.dataset) into a new dataset — e.g. region crops over an annotated
# image set. Selected via the conf/data/view config group (cfg.data.view.name);
# null = no wrapping. Each entry maps a view name to (wrapper class, config
# dataclass). The contract is uniform: the factory builds the config from the
# remaining cfg.data.view keys and calls cls(base, config, transform=transform).
# Views are intentionally base-agnostic and may have wholly different config
# shapes, so adding one is a single line here plus a conf/data/view/<name>.yaml.
_VIEWS: dict[str, tuple[type, type]] = {
    "hierarchy_crops": (HierarchyCrops, HierarchyConfig),
}

# Dataset views keyed (dataset, kind): alternate read contracts a dataset
# offers BESIDE its BaseDataset ``(path, label)`` loader — per-instance
# geometry ("instances": boxes + masks + candidate vocab, returning
# ``(list[datasets.instances.EvalSample], vocab)``), per-image candidate sets
# ("multilabel_candidates"), etc. Entries are lazy dotted paths so importing
# the factory never pays for pycocotools/torch; resolve via
# :func:`get_dataset_view`. This keeps the "one entry point" rule for GT
# access without forcing geometry into the BaseDataset tuple contract.
_DATASET_VIEWS: dict[tuple[str, str], str] = {
    ("saco_gold", "instances"): "datasets.saco_gold.instances:load_saco_gold",
    ("coco", "instances"): "datasets.coco_instances.instances:load_coco_instances",
    # SACo-Gold per-image multilabel candidate sets (present + verified-absent
    # phrases), consumed by evaluation/tasks/multilabel.py.
    ("saco_gold", "multilabel_candidates"): (
        "datasets.saco_gold.multilabel:saco_gold_multilabel_samples"
    ),
}


def get_dataset_view(dataset: str, kind: str):
    """Resolve the loader callable for one ``(dataset, kind)`` view.

    Fail-fast on unknown keys — a view is a promise of a loading contract,
    not a hint. The import happens here (lazily), so heavy per-view deps
    (pycocotools, torch) are only paid by consumers that use the view.
    """
    key = (str(dataset), str(kind))
    if key not in _DATASET_VIEWS:
        available = sorted(f"{d}/{k}" for d, k in _DATASET_VIEWS)
        raise ValueError(
            f"Unknown dataset view {dataset!r}/{kind!r}. Available: {available}"
        )
    module_path, func_name = _DATASET_VIEWS[key].split(":")
    module = import_module(module_path)
    return getattr(module, func_name)


def _build_annotation_source(
    cfg: DictConfig,
    *,
    root_override: str | None = None,
    required_override: bool | None = None,
) -> AnnotationSource | None:
    """Construct an annotation source from config, or return None if disabled.

    ``cfg.data.api_annotations_root`` and ``cfg.data.api_annotations_schema``
    must be present (defined in ``conf/data/base.yaml``); ``api_annotations_root``
    may be ``null`` to disable annotations.

    ``root_override`` / ``required_override`` let a caller substitute the
    annotation root or required flag without mutating the underlying cfg —
    used by the contrastive tasks so train and val can read from different
    classify_ow directories with one shared data config.
    """
    root = root_override if root_override is not None else cfg.data.api_annotations_root
    required = (
        bool(required_override)
        if required_override is not None
        else bool(cfg.data.api_annotations_required)
    )
    if not root:
        if required:
            raise ValueError("cfg.data.api_annotations_required=True but api_annotations_root is not set")
        return None
    schema = cfg.data.api_annotations_schema
    # Optional frozen key-index: pin a still-growing annotation store to a snapshot
    # (one key per line). Declared in conf/data/base.yaml; null = disabled.
    key_index = cfg.data.api_annotations_key_index
    # Optional stem allowlist: restrict indexing to images whose stem (the basename
    # of the annotation key, i.e. the CC3M image id) appears in this file, one per
    # line. Used to train two runs on the SAME images from two DIFFERENT annotation
    # stores whose key structures differ — point both at the shared intersection file,
    # so the only difference between the runs is the caption source, not the images.
    stem_index = OmegaConf.select(cfg, "data.api_annotations_stem_index", default=None)
    include_stems = None
    if stem_index:
        stem_path = Path(str(stem_index))
        if not stem_path.is_file():
            raise FileNotFoundError(
                f"data.api_annotations_stem_index not found: {stem_path}"
            )
        include_stems = frozenset(
            line.strip() for line in stem_path.read_text().splitlines() if line.strip()
        )
        if not include_stems:
            raise ValueError(f"api_annotations_stem_index is empty: {stem_path}")
    if schema == "classify_ow":
        if include_stems is not None:
            raise ValueError("api_annotations_stem_index is not supported for classify_ow.")
        src = ClassifyOwAnnotationSource(root, key_index=key_index)
    else:
        src = ApiAnnotationSource(root, schema_name=schema, include_stems=include_stems, key_index=key_index)
    if required and not src.annotated_keys:
        raise ValueError(f"cfg.data.api_annotations_required=True but no annotations were found under {root!r}")
    return src


def _build_refinement_source(cfg: DictConfig):
    """Construct a :class:`~datasets.refinement.RefinementSource`, or None.

    Enabled by ``cfg.data.refinement_root`` (null = disabled). When
    ``cfg.data.refinement_required`` is true, an unset root or an empty tree is
    an error rather than a silent no-op. Keys defined in ``conf/data/base.yaml``.
    """
    root = OmegaConf.select(cfg, "data.refinement_root", default=None)
    required = bool(OmegaConf.select(cfg, "data.refinement_required", default=False))
    if not root:
        if required:
            raise ValueError("cfg.data.refinement_required=True but refinement_root is not set")
        return None
    from datasets.refinement import RefinementSource

    src = RefinementSource(root)
    if required and not src.refined_keys:
        raise ValueError(f"cfg.data.refinement_required=True but no refinements were found under {root!r}")
    return src


def get_dataset(
    cfg: DictConfig,
    transform=None,
    split: str | None = None,
    *,
    api_annotations_root: str | None = None,
    api_annotations_required: bool | None = None,
):
    """Instantiate the dataset described by ``cfg.data``.

    Reads dataset name, split, folder, and annotation settings from
    ``cfg.data``.  ``cfg.path.data`` must be set (call
    ``util.path_config.setup(cfg, ...)`` before this function).

    Args:
        cfg:       Hydra DictConfig with ``path`` and ``data`` sub-trees.
        transform: Optional torchvision-style transform applied to each image.
        split:     Optional split override; falls back to ``cfg.data.split``.
        api_annotations_root: Override ``cfg.data.api_annotations_root`` for
            this call only (e.g. point train and val at different classify_ow
            roots without mutating cfg).
        api_annotations_required: Override
            ``cfg.data.api_annotations_required`` for this call only.

    Returns:
        An instance of the registered dataset class.

    Raises:
        ValueError: When ``cfg.data.dataset`` is not in the registry.
    """
    name = cfg.data.dataset

    # Streaming datasets bypass the annotation/view machinery entirely: they
    # carry no annotations and own their own (image, caption) streaming.
    if name in _STREAMING_REGISTRY:
        resolved_split = split if split is not None else cfg.data.split
        return _build_streaming_dataset(cfg, name, transform=transform, split=resolved_split)

    ann_src = _build_annotation_source(
        cfg,
        root_override=api_annotations_root,
        required_override=api_annotations_required,
    )
    refinement = _build_refinement_source(cfg)
    split = split if split is not None else cfg.data.split

    view = cfg.data.get("view")
    view_name = view.get("name") if view is not None else None
    if view_name:
        # A view wraps the chosen base dataset (cfg.data.dataset) into a derived
        # dataset. Views own the transform — crops/regions are taken from raw
        # pixels — so the base is built with transform=None and the user
        # transform is handed to the view. Folder, split, prompt and annotations
        # all come from the base leaf; the view config holds only its own knobs.
        if view_name not in _VIEWS:
            raise ValueError(f"Unknown data view {view_name!r}. Available: {sorted(_VIEWS)}")
        view_cls, view_config_cls = _VIEWS[view_name]
        view_params = OmegaConf.to_container(view, resolve=True)
        view_params.pop("name")
        base = _build_image_dataset(
            cfg, name, transform=None, ann_src=ann_src, split=split, refinement=refinement
        )
        return view_cls(base, view_config_cls(**view_params), transform=transform)

    # A view block that carries knobs but omits the `name` *key* entirely is a
    # silent no-op trap: the whole view config is ignored and the base used
    # as-is. Fail fast on that (fail-fast: no silently-dropped config). An
    # explicit `name: null` is allowed — that's how `conf/data/view/none.yaml`
    # disables a view (and how the overview tools strip a crops view to show the
    # base images), so a null name with leftover merged knobs is intentional.
    if view is not None and "name" not in view:
        knobs = list(view)
        if knobs:
            raise ValueError(
                f"data.view sets {sorted(knobs)} but has no `name` key; set "
                f"data.view.name (one of {sorted(_VIEWS)}) or remove the view block."
            )

    return _build_image_dataset(
        cfg, name, transform=transform, ann_src=ann_src, split=split, refinement=refinement
    )


def _build_streaming_dataset(
    cfg: DictConfig,
    name: str,
    *,
    transform,
    split: str | None,
):
    """Instantiate one streaming (IterableDataset) dataset from ``_STREAMING_REGISTRY``.

    ``cfg.data.dataset_size`` is read directly (not ``.get``) so a missing value
    fails loudly — streaming can't infer the split size, and a silent default
    would miscalibrate the LR schedule.
    """
    cls = _STREAMING_REGISTRY[name]
    root = Path(cfg.path.data) / cfg.data.dataset_folder
    kwargs: dict = dict(
        root=str(root),
        split=split,
        dataset_size=int(cfg.data.dataset_size),
        transform=transform,
        buffer_size=int(cfg.data.get("buffer_size", 1)),
        shuffle_seed=int(cfg.data.get("shuffle_seed", 0)),
    )
    if name == "CC3MReCaptionWebDataset":
        # Required keys read directly (fail-fast, no silent defaults).
        kwargs["caption_sources"] = list(cfg.data.caption_sources)
        kwargs["recap_dreamlip_dirname"] = cfg.data.recap_dreamlip_dirname
        kwargs["on_missing_caption"] = cfg.data.on_missing_caption
    if name == "RecapDataCompWebDataset":
        # Required keys read directly (fail-fast, no silent defaults).
        kwargs["caption_sources"] = list(cfg.data.caption_sources)
        kwargs["caption_field_map"] = OmegaConf.to_container(
            cfg.data.caption_field_map, resolve=True)
        kwargs["shards_subdir"] = str(cfg.data.shards_subdir)
        kwargs["shard_glob"] = str(cfg.data.shard_glob)
        kwargs["on_missing_caption"] = str(cfg.data.on_missing_caption)
    if name == "CC3MGroundedWebDataset":
        # Required keys read directly (fail-fast, no silent defaults); ``role``
        # alone defaults to "train" — the finetune tasks flip it to build the
        # tar-holdout val instance from the same data node.
        kwargs["grounding_root"] = str(cfg.data.grounding_root)
        kwargs["emit"] = str(cfg.data.emit)
        kwargs["min_score"] = float(cfg.data.min_score)
        kwargs["ngram_min"] = int(cfg.data.ngram_min)
        kwargs["ngram_max"] = int(cfg.data.ngram_max)
        kwargs["min_box_norm_area"] = float(cfg.data.min_box_norm_area)
        kwargs["dedup_iou"] = float(cfg.data.dedup_iou)
        kwargs["max_regions"] = int(cfg.data.max_regions)
        kwargs["crop_expand"] = float(cfg.data.crop_expand)
        kwargs["include_global"] = bool(cfg.data.include_global)
        kwargs["role"] = str(cfg.data.get("role", "train"))
        kwargs["val_shards"] = int(cfg.data.val_shards)
    return cls(**kwargs)


def _build_image_dataset(
    cfg: DictConfig,
    name: str,
    *,
    transform,
    ann_src: AnnotationSource | None,
    split: str | None,
    refinement=None,
):
    """Instantiate one image-level dataset from ``_REGISTRY`` by name."""
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown dataset {name!r}. Available: {sorted(_REGISTRY)}")

    root = Path(cfg.path.data) / cfg.data.dataset_folder
    kwargs: dict = dict(
        root=str(root),
        split=split,
        transform=transform,
        api_annotations=ann_src,
        only_annotated=bool(cfg.data.api_annotations_only_annotated),
        refinement=refinement,
    )

    if name in ("DataComp", "LaionMini"):
        kwargs["index_path"] = cfg.data.index_path

    if name == "DataComp":
        # Read pre-extracted ``<root>/<shard>/<stem>.jpg`` files instead of
        # random-seeking into the NFS tar shards (one open/image vs one tar
        # scan/image). null = read from tars.
        kwargs["extracted_root"] = cfg.data.get("extracted_root")
        # Optional: tolerate shard members with no JSON/text caption sidecar
        # (the refine pipeline doesn't use captions). Default False preserves
        # the fail-fast behaviour for caption-dependent tasks.
        kwargs["allow_missing_sidecars"] = bool(
            OmegaConf.select(cfg, "data.allow_missing_sidecars", default=False)
        )

    if name in ("VisualGenome", "CC3M", "RecapDataComp"):
        kwargs["prompt_name"] = cfg.data.prompt_name

    if name in ("CocoCaptions", "CocoInstances", "CocoSemantic"):
        kwargs["year"] = cfg.data.year

    if name == "ImageNetHier":
        # Multi-level ImageNet val: the named-split levels to expose come from
        # the data config (imagenet_hier = WordNet levels; breeds = BREEDS tasks).
        kwargs["levels"] = list(cfg.data.levels)

    if name == "ImageNet1k":
        # test_reimagenet only: where the gated annotation files live when the
        # shared ImageNet mount is read-only (null = the dataset dir).
        kwargs["reimagenet_annotations_dir"] = cfg.data.get("reimagenet_annotations_dir")

    return cls(**kwargs)
