"""Evaluation task contract + shared helpers.

An :class:`EvalTask` evaluates one (model, dataset) pair for one task kind
(classification, multilabel, hierarchy, …): it builds the dataset from the
dataset spec's ``data`` node via ``datasets.factory.get_dataset``, scores the
model, feeds ``evaluation.metrics`` objects, and returns a result dict.
Everything dataset-specific comes from the spec (split, class names, prompt
template, per-task options) — task code stays generic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from omegaconf import DictConfig
from torch.utils.data import Subset

from datasets.factory import get_dataset
from datasets.imagenet.imagenet_prompts import get_imagenet_classnames
from evaluation.metrics import build_metrics
from evaluation.scoring import subset_indices

if TYPE_CHECKING:
    from evaluation.model_loading import EvalModel


class EvalTask(ABC):
    """One task kind. Subclasses implement :meth:`run`."""

    name: str
    # Spec-level option keys this task understands, beyond the metric-list
    # keys (``metrics``/``metrics_extra``) every task shares. The runner
    # rejects unknown keys (see :func:`validate_task_options`).
    OPTION_KEYS: frozenset[str] = frozenset()

    # Whether ``run(records=[...])`` populates the per-image prediction store.
    # Off by default; single-vocab recognition tasks (classification, multilabel)
    # opt in. Per-level tasks (hierarchy) have no single (scores, target) per image
    # and are not stored yet.
    SUPPORTS_PREDICTIONS: bool = False

    # ``kind`` stamped on the prediction store's meta (evaluation/predictions.py) —
    # groups a store by eval system for cross-store readers. Dense EvalTasks
    # override to "dense".
    PREDICTIONS_KIND: str = "task_based"

    def supports(self, model: "EvalModel") -> bool:
        """Whether this task can evaluate ``model``.

        Today every task consumes the same ``EvalModel`` surface (batched
        image/text encoders + calibration), so the default is ``True``.
        Heterogeneous model surfaces (detection heads, dense features)
        override this; the runner fails fast on a mismatch.
        """
        return True

    @abstractmethod
    def run(
        self, model: "EvalModel", ds_name: str, spec: DictConfig, cfg: DictConfig,
        *, records: list | None = None,
    ) -> dict:
        """Evaluate ``model`` on the dataset described by ``spec``.

        Returns the :func:`make_result` dict. When ``records`` is a list, the task
        appends one :class:`evaluation.predictions.PredictionRecord` per image to
        it (top-k scores + target + id) for the per-image store — a no-op cost
        when ``records`` is ``None``.
        """


# Metric-list keys every task accepts (consumed by task_metrics).
_SHARED_OPTION_KEYS = frozenset({"metrics", "metrics_extra"})


def validate_task_options(
    task_cls: type[EvalTask], spec: DictConfig, ds_name: str, task_name: str
) -> None:
    """Reject unknown keys in ``spec.tasks.<task>`` — a typo'd option
    (e.g. ``max_negativs``) must fail at config validation, not be silently
    ignored."""
    opts = spec.tasks[task_name] or {}
    allowed = _SHARED_OPTION_KEYS | task_cls.OPTION_KEYS
    unknown = sorted(set(opts.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown option key(s) {unknown} in dataset spec {ds_name!r} for "
            f"task {task_name!r}; allowed: {sorted(allowed)}."
        )


# Bump when the results.json shape changes incompatibly (keys renamed/moved).
RESULTS_SCHEMA_VERSION = 1


def make_result(
    task: EvalTask, ds_name: str, model, spec: DictConfig, cfg: DictConfig,
    *, n_images: int, score_space: str, metrics: dict[str, float],
) -> dict:
    """The one result shape every task emits (and results.json records).

    ``limit``/``seed`` make every results file self-describing: a limited
    smoke is identifiable without its run context (the runner also isolates
    it under a ``limit<N>/`` subdir).
    """
    return {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "task": task.name,
        "dataset": ds_name,
        "model": model.label,
        "split": str(spec.split),
        "n_images": n_images,
        "limit": int(cfg.limit),
        "seed": int(cfg.seed),
        "score_space": score_space,
        "metrics": metrics,
    }


def limit_indices(n_total: int, cfg: DictConfig, labels=None) -> list[int]:
    """The run-level ``limit`` policy: a deterministic ``cfg.seed``-ed subset
    of ``cfg.limit`` items; ``limit=0`` keeps everything.

    With ``cfg.stratified`` (default ``false``) the subset is drawn
    class-balanced via :func:`datasets.sampling.stratified_subset_indices` — the
    repo rule for subsampling a classification dataset (a random draw over a
    class-sorted set is only *approximately* balanced). ``labels`` must then be
    the ``n_total`` per-sample integer labels; the runner fails fast if the
    dataset exposes none rather than silently head-slicing an unbalanced subset.
    """
    limit = int(cfg.limit)
    if limit <= 0 or limit >= n_total:
        return list(range(n_total))
    if bool(cfg.get("stratified", False)):
        if labels is None or len(labels) != n_total:
            raise ValueError(
                "cfg.stratified=true needs per-sample integer labels "
                f"(got {None if labels is None else len(labels)} for {n_total} "
                "items); use stratified=false or a single-label dataset."
            )
        from datasets.sampling import stratified_subset_indices

        return stratified_subset_indices(list(labels), limit, int(cfg.seed))
    return subset_indices(n_total, limit, int(cfg.seed))


def build_spec_dataset(spec: DictConfig, cfg: DictConfig, transform):
    """Dataset from the spec's ``data`` node, subset by ``cfg.limit``."""
    from omegaconf import OmegaConf

    sub_cfg = OmegaConf.create({"data": spec.data, "path": cfg.path})
    dataset = get_dataset(sub_cfg, split=str(spec.split), transform=transform)
    # BaseDataset exposes per-sample ``labels`` — pass them so cfg.stratified can
    # draw a class-balanced subset (no-op for the default random policy).
    indices = limit_indices(len(dataset), cfg, labels=getattr(dataset, "labels", None))
    if len(indices) < len(dataset):
        dataset = Subset(dataset, indices)
    return dataset


def unwrap_subset(dataset) -> tuple[object, list[int]]:
    """``(base_dataset, base-order indices)`` for a possibly-Subset dataset.

    ``build_spec_dataset`` is the only wrapper source, so one level suffices.
    """
    if isinstance(dataset, Subset):
        return dataset.dataset, list(dataset.indices)
    return dataset, list(range(len(dataset)))


def ordered_ids(dataset) -> list[str]:
    """Stable per-image ids in dataset (i.e. eval-loader, ``shuffle=False``) order
    — the image path when the loader exposes one (``BaseDataset.paths``), else a
    positional ``idx:<n>`` fallback. Used to key the per-image prediction store."""
    base, idxs = unwrap_subset(dataset)
    paths = getattr(base, "paths", None)
    if paths is not None:
        return [str(paths[i]) for i in idxs]
    return [f"idx:{i}" for i in idxs]


def recompute_task_metrics(records, meta, spec: DictConfig, cfg: DictConfig,
                           *, subset=None) -> tuple[dict, int]:
    """Re-run this task's metric objects over a stored top-k WITHOUT the model —
    the engine behind ``predictions.fresh: false`` reuse and the subset-eval
    utility. ``subset`` (ids) restricts the recompute; ``None`` uses every record.

    EXACT only when the store is lossless (``topk >= n_candidates``); a truncated
    top-k reconstructs un-stored class scores as ``-inf``, so only rank / top-k
    metrics stay correct (the caller gates on :func:`evaluation.predictions.is_lossless`).
    """
    import torch

    from evaluation.metrics import compute_all, update_all
    from evaluation.predictions import (
        reconstruct_scores, select_by_ids, targets_int, targets_multihot,
    )

    recs = select_by_ids(records, subset) if subset is not None else list(records)
    per_image = bool(recs) and recs[0].candidates is not None
    if per_image:
        metrics = task_metrics(spec, cfg, meta.task)
        for rec in recs:
            n = rec.n_candidates
            scores = reconstruct_scores([rec], n)
            pos = rec.target if isinstance(rec.target, list) else [rec.target]
            target = torch.zeros((1, n), dtype=torch.bool)
            if pos:
                target[0, torch.tensor(pos, dtype=torch.long)] = True
            update_all(metrics, scores, target)
    else:
        n = meta.n_candidates
        metrics = task_metrics(spec, cfg, meta.task, num_classes=n)
        scores = reconstruct_scores(recs, n)
        target = (targets_int(recs) if meta.target_kind == "single"
                  else targets_multihot(recs, n))
        update_all(metrics, scores, target)
    return compute_all(metrics), len(recs)


def resolve_classnames(spec: DictConfig, dataset) -> list[str]:
    """Class vocabulary for a dataset spec, index-aligned with its labels.

    ``spec.classnames`` selects the source:

    * ``"dataset"`` — the loader's own ``class_names`` list (CocoInstances).
    * ``"imagenet:<source>"`` — ``get_imagenet_classnames(<source>)``
      (``openai`` (default), ``categories`` (ReImageNet's own vocabulary),
      or ``typeof``).

    When the loader declares ``n_classes`` the vocabulary size is checked
    against it — a mismatched or reordered name list would silently score
    every image against the wrong prompts.
    """
    base, _ = unwrap_subset(dataset)
    source = str(spec.classnames)
    if source == "dataset":
        names = getattr(base, "class_names", None)
        if not names:
            raise ValueError(
                f"classnames='dataset' but {type(base).__name__} exposes no class_names"
            )
        names = list(names)
    elif source.startswith("imagenet:"):
        names = get_imagenet_classnames(source.split(":", 1)[1])
    else:
        raise ValueError(
            f"Unknown classnames source {source!r}; use 'dataset' or 'imagenet:<source>'."
        )
    n_classes = getattr(base, "n_classes", None)
    if n_classes is not None and len(names) != int(n_classes):
        raise ValueError(
            f"classnames source {source!r} yields {len(names)} names but "
            f"{type(base).__name__} has n_classes={n_classes} — the label "
            "space and the prompt vocabulary would be misaligned."
        )
    return names


def task_metrics(spec: DictConfig, cfg: DictConfig, task_name: str, **context):
    """Instantiate the task's metric set for one dataset spec.

    The task config (``cfg.tasks_cfg.<task>.metrics``) is the default; a spec
    may extend it with ``spec.tasks.<task>.metrics_extra`` or replace it
    entirely with ``spec.tasks.<task>.metrics``.
    """
    task_opts = spec.tasks[task_name] or {}
    specs = task_opts.get("metrics")
    if specs is None:
        specs = list(cfg.tasks_cfg[task_name].metrics) + list(
            task_opts.get("metrics_extra") or []
        )
    return build_metrics(list(specs), **context)
