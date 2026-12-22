"""Shared data plumbing for the finetune tasks.

Everything here used to be copy-pasted (2–4×) across ``crop_contrastive``,
``owl_detection``, ``global_multilabel`` and ``region_contrastive``: the
skip-bad-samples dataset wrapper, the deterministic val splits, the
"parts / val_base / split" dataset-assembly block, and the
``global_loss_weight`` config parsing.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

logger = logging.getLogger(__name__)


def apply_monitor_override(task, cfg) -> None:
    """Let ``cfg.monitor`` / ``cfg.monitor_mode`` override a task's class defaults.

    Every task should call this from ``from_config``. ``RegionContrastiveTask`` did
    not — its ``monitor = "val/loss"`` class attribute was therefore final, and a
    config that *said* it selected on region retrieval was silently ignored. The
    configs even documented a metric key (``val/region_i2t_top1``) that no code
    emits.

    A monitor set without an explicit mode raises rather than defaulting: the class
    default is ``"max"``, so ``monitor=val/loss`` with no mode would checkpoint the
    *worst* model — and would look like it was working.
    """
    monitor = cfg.get("monitor")
    if monitor is None:
        return
    if cfg.get("monitor_mode") is None:
        raise ValueError(
            f"monitor={monitor!r} is set but monitor_mode is not — set it explicitly "
            "(max|min). Defaulting to 'max' would silently checkpoint the worst "
            "model whenever the monitored metric is a loss."
        )
    task.monitor = str(monitor)
    task.monitor_mode = str(cfg.get("monitor_mode"))


class SkipBadSamples(Dataset):
    """Wrap a dataset so a per-sample load failure yields a sentinel instead of
    killing a DataLoader worker.

    The task's collator must drop the sentinel (crop/OWL collates drop
    ``make_skipped_sample``; the region collator drops samples with no
    annotation in meta). ``__len__`` is preserved so deterministic val carves
    (``Subset`` over image indices) are unaffected.

    Args:
        base: the wrapped dataset.
        exceptions: exception types that mean "skip this sample" — anything
            else propagates (targeted handling, not a blanket catch).
        sentinel: zero-arg factory producing the skipped-sample marker.
        log_label: dataset family name for the warning line.
    """

    def __init__(self, base: Dataset, *, exceptions: tuple, sentinel, log_label: str):
        self.base = base
        self._exceptions = tuple(exceptions)
        self._sentinel = sentinel
        self._log_label = log_label

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        try:
            return self.base[idx]
        except self._exceptions as exc:
            logger.warning("%s: skipping unreadable sample %d (%s)",
                           self._log_label, idx, str(exc)[:140])
            return self._sentinel()


def holdout_indices(
    n: int,
    *,
    num_images: int | None = None,
    fraction: float | None = None,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Deterministic image-level split → ``(val_idx, train_idx)``.

    Validation size is set by **exactly one** of:

    - ``num_images`` — an absolute count, clamped to ``n`` (so asking for more
      than available holds out everything and leaves an empty training
      remainder);
    - ``fraction`` — a fraction of ``n``, floored at 1 image.

    Passing both or neither raises ``ValueError`` (fail-fast; no silent default).
    Returns ``([], [])`` when ``n == 0``. Seeded so the split is reproducible
    across ranks/runs.
    """
    if (num_images is None) == (fraction is None):
        raise ValueError(
            "holdout_indices needs exactly one of num_images / fraction "
            f"(got num_images={num_images!r}, fraction={fraction!r})."
        )
    if n == 0:
        return [], []
    if num_images is not None:
        n_val = min(int(num_images), n)
    else:
        n_val = max(1, int(fraction * n))
    perm = np.random.default_rng(seed).permutation(n)
    return perm[:n_val].tolist(), perm[n_val:].tolist()


def resolve_split_seed(cfg) -> int:
    """Seed for the deterministic train/val hold-out (:func:`holdout_indices`).

    Defaults to the run seed ``cfg.seed`` so existing configs are unchanged. A
    run may instead PIN the split independently of the run seed via
    ``cfg.val.split_seed`` — the hold-out then depends only on the frozen sample
    set, not on ``cfg.seed``. This is what keeps the train/val data subset
    IDENTICAL across a seed-only variance sweep: fix ``val.split_seed`` and vary
    ``seed`` and only the LoRA init + batch shuffle change, never which samples
    are trained/validated on.

    ``null`` (the default) means "use the run seed"; ``0`` is a valid pin and is
    honored (not treated as falsey).
    """
    val = cfg.get("val", {}) or {}
    split_seed = val.get("split_seed", None)
    if split_seed is None:
        return int(cfg.get("seed", 0))
    return int(split_seed)


def split_train_val(
    parts: dict,
    val_base,
    *,
    source: str | None,
    num_images: int | None,
    fraction: float | None,
    seed: int,
):
    """Assemble ``(train_set, val_set)`` from already-built datasets.

    Exactly one of ``val_base`` / ``source`` must be set (fail-fast otherwise):

    - ``val_base`` given (held-out ``data.val.dataset`` mode): a seeded
      ``num_images``/``fraction`` slice of ``val_base`` is the val set; its
      remainder is discarded — never trained. Train is the ``ConcatDataset`` of
      every ``parts`` member in full.
    - ``source`` given (legacy ``data.val.source`` carve): the named node is
      split image-level into a val slice + a train remainder; the remainder
      rejoins the other parts in training.
    """
    from torch.utils.data import ConcatDataset

    if (val_base is None) == (source is None):
        raise ValueError(
            "data.val needs exactly one of `dataset` (held-out val set) or "
            f"`source` (carve from a train dataset); got "
            f"dataset={val_base is not None}, source={source!r}."
        )
    ni = None if num_images is None else int(num_images)
    fr = None if fraction is None else float(fraction)

    if val_base is not None:
        val_idx, _ = holdout_indices(len(val_base), num_images=ni, fraction=fr, seed=seed)
        train_set = ConcatDataset(list(parts.values()))
        return train_set, Subset(val_base, val_idx)

    if source not in parts:
        raise ValueError(
            f"data.val.source={source!r} not in train_datasets {list(parts)}"
        )
    src = parts[source]
    val_idx, src_train_idx = holdout_indices(len(src), num_images=ni, fraction=fr, seed=seed)
    if not src_train_idx and len(parts) == 1:
        raise ValueError(
            f"data.val carve from {source!r} holds out all {len(src)} images "
            "(num_images >= dataset size) and no other train dataset remains — "
            "the training set would be empty."
        )
    train_members = [ds for k, ds in parts.items() if k != source]
    train_members.append(Subset(src, src_train_idx))
    return ConcatDataset(train_members), Subset(src, val_idx)


def build_train_val_sets(cfg, dataset_of):
    """The "parts / val_base / split" block shared by the multi-dataset tasks.

    Builds one dataset per ``cfg.train_datasets`` node through ``dataset_of``
    (the task owns the transform + skip-wrapper choice), builds the optional
    held-out ``cfg.data.val.dataset`` node through the same builder, and
    resolves the split via :func:`split_train_val`.

    Args:
        cfg: the full task config (``train_datasets``, ``data.val``, ``seed``).
        dataset_of: ``callable(node) -> Dataset`` for one data node.
    """
    from omegaconf import OmegaConf

    parts: dict = {}
    for key, node in cfg.train_datasets.items():
        parts[key] = dataset_of(node)

    val_cfg = cfg.data.val
    val_ds_node = val_cfg.get("dataset")
    source = val_cfg.get("source")
    val_base = None if val_ds_node is None else dataset_of(val_ds_node)
    return split_train_val(
        parts,
        val_base,
        source=None if source is None else str(source),
        num_images=val_cfg.get("num_images"),
        fraction=val_cfg.get("fraction"),
        seed=int(cfg.get("seed", 0)),
    )


def resolve_global_loss_weight(cfg) -> float:
    """Read + validate ``cfg.data.global_loss_weight`` (range [0, 1]).

    Required (fail-fast) when ``data.include_global`` is set: the weight
    materially changes the objective (e.g. the global-only recipe needs 1.0), so
    a missing key must error rather than silently default. When
    ``include_global`` is off the returned value is unused by every caller
    (their forwards only blend when the global term runs).
    """
    data = cfg.get("data", {}) or {}
    include_global = bool(data.get("include_global", False))
    w_raw = data.get("global_loss_weight")
    if w_raw is None:
        if include_global:
            raise ValueError(
                "data.include_global=true requires data.global_loss_weight to be "
                "set explicitly (no silent default); pick a value in 0.0..1.0."
            )
        return 0.5  # unused when include_global is off
    w = float(w_raw)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"data.global_loss_weight={w} invalid; expected 0.0..1.0")
    return w
