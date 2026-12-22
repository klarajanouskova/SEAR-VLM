"""Post-hoc analysis helpers for the ImageNet-S masked-classification benchmark.

Pure, model-free functions for ImageNet-S reporting: foreground-ratio decoding (loader-identical),
ratio-bin accuracy stratification, base-vs-tuned failure selection, and reading a
``dense_bench`` run's ``metrics.json`` / per-class / prediction dumps. Everything
here is CPU-fast and unit-testable — no torch, no model load.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

# Foreground area ratio bin edges over (fg pixels / image pixels). Chosen so each
# bin holds >=~600 images on the full val split (the split is small-object-heavy).
DEFAULT_RATIO_EDGES: tuple[float, ...] = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.001)

_SEG_SUBDIR = Path("ImageNetS919") / "validation-segmentation"


# --------------------------------------------------------------------------- #
# Foreground-area ratios (decoded from the installed masks, loader-identical)
# --------------------------------------------------------------------------- #
def _one_ratio(args) -> tuple[str, float]:
    """Worker: (image_id, class_id, seg_dir) -> foreground/image area ratio.

    Local import keeps the worker picklable under spawn; the foreground rule is
    byte-identical to the loader (own class id, union fallback for the 16
    label/mask-disagreement masks).
    """
    image_id, class_id, seg_dir = args
    from evaluation.dense.imagenet_s.samples import (
        IGNORE_ID, OTHER_ID, decode_class_ids, foreground_mask,
    )

    ids = decode_class_ids(
        np.asarray(Image.open(Path(seg_dir) / f"{image_id}.png").convert("RGB"))
    )
    fg = foreground_mask(ids, class_id)
    if not fg.any():
        fg = (ids != OTHER_ID) & (ids != IGNORE_ID)
    return image_id, float(fg.mean())


def compute_ratios(
    image_ids: list[str], gt: list[int], seg_dir: Path, cache: Path, workers: int = 16
) -> np.ndarray:
    """Foreground ratios aligned to ``image_ids`` (JSON-cached by image_id)."""
    known: dict[str, float] = json.loads(cache.read_text()) if cache.is_file() else {}
    todo = [
        (iid, int(g) + 1, str(seg_dir))
        for iid, g in zip(image_ids, gt) if iid not in known
    ]
    if todo:
        with Pool(workers) as pool:
            known.update(pool.map(_one_ratio, todo, chunksize=64))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known))
    return np.array([known[iid] for iid in image_ids])


def binned_accuracy(ratios, gt, pred, edges) -> tuple[list[float], list[int]]:
    """Micro accuracy and count per ``[edges[i], edges[i+1])`` ratio bin."""
    r = np.asarray(ratios, dtype=float)
    correct = np.asarray(gt) == np.asarray(pred)
    accs, ns = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        ns.append(int(m.sum()))
        accs.append(float(correct[m].mean()) if m.any() else float("nan"))
    return accs, ns


# --------------------------------------------------------------------------- #
# Base-vs-tuned failure selection (from a prediction dump)
# --------------------------------------------------------------------------- #
def select_failures(gt, base_pred, tuned_pred) -> list[int]:
    """Indices where the baseline is correct and the tuned column is wrong."""
    gt = np.asarray(gt)
    b, t = np.asarray(base_pred), np.asarray(tuned_pred)
    return np.flatnonzero((b == gt) & (t != gt)).tolist()


def stratified_cap(indices: list[int], gt, limit: int, seed: int) -> list[int]:
    """Class-stratified subset of ``indices`` (never a head slice — repo rule)."""
    if not indices:
        return []
    from datasets.sampling import stratified_subset_indices

    labels = [int(np.asarray(gt)[i]) for i in indices]
    keep = stratified_subset_indices(labels, limit, seed)
    return [indices[k] for k in keep]


# --------------------------------------------------------------------------- #
# Reading a dense_bench run's dumps
# --------------------------------------------------------------------------- #
def load_metrics(metrics_path: Path) -> dict:
    """``metrics.json`` -> {variant: {encoder: {metric: value}}} for the
    masked_classification task, plus the ``_encoders``/``_variants`` order and
    the dataset label under reserved keys.
    """
    raw = json.loads(Path(metrics_path).read_text())
    out: dict = {}
    encoders: list[str] = []
    variants: list[str] = []
    label = ""
    for res in raw["results"]:
        if res["task"] != "masked_classification":
            continue
        v = res["variant"]
        variants.append(v)
        out[v] = res["metrics"]
        label = res["dataset"]
        if not encoders:
            encoders = list(res["metrics"].keys())
    out["_encoders"] = encoders
    out["_variants"] = variants
    out["_dataset"] = label
    return out


def per_class_accuracy(per_class_path: Path, encoder: str, method: str) -> np.ndarray:
    """Per-class accuracy vector (NaN where a class has no samples) from a
    ``imagenet_s_per_class.json`` dump.
    """
    d = json.loads(Path(per_class_path).read_text())
    r = d["results"][encoder][method]
    c, t = np.array(r["correct"], float), np.array(r["total"], float)
    return np.where(t > 0, c / np.maximum(t, 1), np.nan)
