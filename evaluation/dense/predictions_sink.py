"""Per-image prediction persistence for the ``dense_bench`` driver.

``scripts/eval/run.py`` gives every task-based eval a
:class:`~evaluation.predictions.PredictionsStore` for free
(``evaluation/runner.py`` owns one output dir per ``(task, dataset, model)``
and hands the task a ``records`` list). The ``dense_bench`` driver had no such
hook: it runs a whole *matrix* — benchmark entry x task x variant x encoder —
in one process and wrote only the aggregate ``metrics.json``, so everything
below the mean was lost the moment the job exited.

This module is that hook. A run-wide :class:`DenseBenchPredictions` hands each
runner a plain list to append to, keyed by the cell it is currently scoring,
and flushes each cell to its own store at the end of the run::

    <out_dir>/predictions/<task>/<dataset>/<variant>/<encoder>/predictions.jsonl
                                                             /predictions_meta.json

Two record shapes, because the tasks genuinely have two shapes:

* **classification-like** (``refexp_rec``, ``refexp_mask_cls``,
  ``lvis_region_recognition``, ``fg_ovd_ranking``, ``seg_gtmask_retrieval``) —
  one :class:`~evaluation.predictions.PredictionRecord` per scored unit, built
  with :func:`~evaluation.predictions.topk_record`. Identical to what the
  task-based path writes, so ``scripts/eval/recompute.py`` reads these with no
  special-casing.

* **semantic segmentation** (``patchtext_seg``, ``ovseg_regions``) — there is no
  per-image "top-k over candidates + a target" to record; the unit of truth is a
  per-pixel label map. Storing the maps would be enormous, and storing only a
  per-image mIoU would be *wrong*: mIoU is a dataset-level ratio and per-image
  values do not average back to it. So each image contributes its **sparse
  confusion rows** (:func:`seg_confusion_record`) — the non-zero
  ``(pred_class, gt_class, count)`` triplets. Confusion matrices are additive,
  so summing the per-image rows reproduces the run's matrix *exactly*, and
  mIoU/mAcc/aAcc recompute bit-exact offline (see
  :meth:`~evaluation.dense.ovseg.miou.ConfusionAccumulator.compute`) — on any
  subset of images, which is the whole point.

Off by default (``save_predictions``); the classification stores are small, but
a 171-class seg run writes a few hundred triplets per image.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.predictions import (
    PredictionRecord,
    PredictionsMeta,
    PredictionsStore,
    model_fingerprint,
    stable_hash,
)

logger = logging.getLogger(__name__)

#: JSONL basename for the segmentation (sparse-confusion) record kind. Deliberately
#: NOT ``predictions.jsonl``: these are not top-k records, and a reader that found
#: them under that name would mis-parse them.
SEG_CONFUSION_JSONL = "per_image_confusion.jsonl"


def _slug(text: str) -> str:
    """Filesystem-safe path segment (the report/failure sidecars use the same rule)."""
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in str(text)]
    return "".join(keep).strip("_") or "unnamed"


def seg_confusion_record(
    image_id: str, pred: np.ndarray, gt: np.ndarray, *, ignore: int = 255,
    extra: dict[str, Any] | None = None,
) -> dict:
    """One image's sparse confusion rows, in the same convention as
    :class:`~evaluation.dense.ovseg.miou.ConfusionAccumulator`.

    ``pred`` is ``-1..C-1`` (``-1`` = "no prediction", stored as the sentinel
    ``-1`` so a reader can route it to the accumulator's row ``C``); ``gt`` is
    ``0..C-1`` plus ``ignore``, whose pixels are dropped exactly as the
    accumulator drops them. ``rows`` is a list of ``[pred, gt, count]``; summing
    every image's rows reconstructs the run's confusion matrix exactly.
    """
    valid = gt != ignore
    g = gt[valid].astype(np.int64).ravel()
    p = pred[valid].astype(np.int64).ravel()
    if g.size == 0:
        rows: list[list[int]] = []
    else:
        # One pass: encode the (pred, gt) pair as a single integer, count uniques.
        # -1 ("no prediction") is shifted to 0 so the key stays non-negative.
        n_gt = int(g.max()) + 1
        key = (p + 1) * n_gt + g
        uniq, counts = np.unique(key, return_counts=True)
        rows = [[int(k // n_gt) - 1, int(k % n_gt), int(c)]
                for k, c in zip(uniq.tolist(), counts.tolist())]
    rec = {"id": str(image_id), "rows": rows, "n_pixels": int(valid.sum())}
    if extra:
        rec["extra"] = extra
    return rec


class _Cell:
    """One ``(task, dataset, variant, encoder)`` output cell: its record list and
    the meta needed to write a valid store."""

    def __init__(self, key: tuple[str, ...], out_dir: Path, *, kind: str,
                 vocab: list[str] | None, split: str, dataset_key: str):
        self.key = key
        self.out_dir = out_dir
        self.kind = kind          # "topk" | "seg_confusion"
        self.vocab = vocab
        self.split = split
        self.dataset_key = dataset_key
        self.records: list = []


class DenseBenchPredictions:
    """Run-wide per-image sink for :func:`evaluation.dense.runner.run_benchmarks`.

    Runners call :meth:`open` for the cell they are about to score and append to
    the returned list (``None`` when persistence is off — the call site stays a
    single ``if recs is not None`` guard, and costs nothing when disabled).
    :meth:`flush` writes every cell at the end of the run.
    """

    def __init__(self, root: Path, *, topk: int, limit: int, seed: int,
                 config_fingerprint: str = ""):
        self.root = Path(root)
        self.topk = int(topk)
        self.limit = int(limit)
        self.seed = int(seed)
        self.config_fingerprint = config_fingerprint
        self._cells: dict[tuple, _Cell] = {}

    def open(
        self, *, task: str, dataset: str, encoder: str, variant: str = "default",
        vocab: list[str] | None = None, kind: str = "topk",
        split: str = "", dataset_key: str = "",
    ) -> list | None:
        """The record list for one cell, created on first use.

        ``vocab`` is the global class list (stored in the meta so ``topk_idx``
        is resolvable); pass ``None`` when the task scores a per-image candidate
        set — the records then carry their own ``candidates``.
        """
        if kind not in ("topk", "seg_confusion"):
            raise ValueError(f"unknown prediction record kind {kind!r}")
        key = (task, dataset, variant, encoder)
        cell = self._cells.get(key)
        if cell is None:
            out_dir = self.root / _slug(task) / _slug(dataset) / _slug(variant) / _slug(encoder)
            cell = _Cell(key, out_dir, kind=kind, vocab=list(vocab) if vocab else None,
                         split=split, dataset_key=dataset_key or dataset)
            self._cells[key] = cell
        elif cell.kind != kind:
            raise ValueError(
                f"prediction cell {key} already open as {cell.kind!r}, reopened as {kind!r}"
            )
        return cell.records

    def flush(self, *, model_desc: dict[str, dict] | None = None) -> list[Path]:
        """Write every opened cell; returns the paths written."""
        written: list[Path] = []
        for cell in self._cells.values():
            task, dataset, variant, encoder = cell.key
            if not cell.records:
                logger.info("predictions: %s/%s/%s/%s produced no records — skipping",
                            task, dataset, variant, encoder)
                continue
            desc = (model_desc or {}).get(encoder) or model_fingerprint(
                label=encoder, kind="dense_bench_encoder", content_hash=False,
            )
            meta = PredictionsMeta(
                kind="dense_bench",
                task=task, dataset=cell.dataset_key, split=cell.split,
                model=desc, topk=self.topk,
                n_candidates=len(cell.vocab) if cell.vocab else 0,
                limit=self.limit, seed=self.seed, vocab=cell.vocab,
                config_fingerprint=self.config_fingerprint,
            )
            if cell.kind == "topk":
                meta.target_kind = (
                    "multi" if cell.records and isinstance(cell.records[0].target, list)
                    else "single"
                )
                store = PredictionsStore(cell.out_dir)
                written.append(store.write(cell.records, meta))
            else:
                written.append(_write_seg_confusion(cell, meta))
        return written

    def summary(self) -> str:
        """One-line-per-cell record census, for the run log."""
        if not self._cells:
            return "predictions: nothing recorded"
        lines = [
            f"  {'/'.join(c.key)}: {len(c.records)} records ({c.kind})"
            for c in self._cells.values()
        ]
        return "predictions:\n" + "\n".join(lines)


def _write_seg_confusion(cell: _Cell, meta: PredictionsMeta) -> Path:
    """Write the sparse-confusion JSONL + its meta (same meta schema as a top-k
    store, so provenance/reuse checks are identical; only the record file
    differs)."""
    import json

    from evaluation.predictions import PREDICTIONS_META
    from util.git_provenance import git_provenance

    cell.out_dir.mkdir(parents=True, exist_ok=True)
    path = cell.out_dir / SEG_CONFUSION_JSONL
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in cell.records), encoding="utf-8",
    )
    meta.n_records = len(cell.records)
    if not meta.git:
        meta.git = git_provenance()
    payload = meta.to_json()
    payload["record_kind"] = "seg_confusion"
    payload["records_file"] = SEG_CONFUSION_JSONL
    (cell.out_dir / PREDICTIONS_META).write_text(json.dumps(payload, indent=2),
                                                 encoding="utf-8")
    logger.info("wrote %d per-image confusion records to %s", len(cell.records), path)
    return path


def load_seg_confusion(out_dir: str | Path) -> tuple[list[dict], dict]:
    """Read back a sparse-confusion store — the offline-recompute entry point."""
    import json

    from evaluation.predictions import PREDICTIONS_META

    out_dir = Path(out_dir)
    records = [
        json.loads(line)
        for line in (out_dir / SEG_CONFUSION_JSONL).read_text().splitlines()
        if line.strip()
    ]
    meta = json.loads((out_dir / PREDICTIONS_META).read_text())
    return records, meta


def confusion_from_records(records: list[dict], num_classes: int) -> np.ndarray:
    """Rebuild the ``(C+1, C)`` confusion matrix from per-image sparse rows.

    The inverse of :func:`seg_confusion_record`, matching
    :class:`~evaluation.dense.ovseg.miou.ConfusionAccumulator`'s layout (row
    ``C`` = "no prediction"), so
    ``ConfusionAccumulator``-equivalent metrics recompute exactly.
    """
    cm = np.zeros((num_classes + 1, num_classes), dtype=np.int64)
    for rec in records:
        for pred, gt, count in rec["rows"]:
            cm[num_classes if pred < 0 else pred, gt] += count
    return cm


def config_fingerprint(cfg) -> str:
    """Stable digest of the knobs that change what a dense_bench run scores."""
    from omegaconf import OmegaConf

    # `readouts_filter` narrows what a run scores, so a narrowed run must not
    # fingerprint like the full one. It is absent from the digest when unset,
    # which keeps the fingerprints of unfiltered runs unchanged.
    keys = ("limit", "seed", "benchmarks", "readouts_filter")
    payload = {}
    for k in keys:
        val = cfg.get(k, None) if hasattr(cfg, "get") else None
        if val is not None:
            payload[k] = OmegaConf.to_container(val, resolve=True) if hasattr(val, "_content") else val
    return stable_hash(payload)


__all__ = [
    "DenseBenchPredictions",
    "PredictionRecord",
    "SEG_CONFUSION_JSONL",
    "confusion_from_records",
    "config_fingerprint",
    "load_seg_confusion",
    "seg_confusion_record",
]
