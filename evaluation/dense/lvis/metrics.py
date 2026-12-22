"""LVIS region-classification scoring — pure metric math (no encoder / no I/O).

CLOC's Table-2 metric is **mAcc = macro mean of per-class top-1 accuracy** —
macro averaging is essential on a 1203-class long-tail vocabulary (micro would
be dominated by the frequent band). This module accumulates per-class tallies
for one result row and flattens them into:

- ``macc_top1`` (primary) / ``macc_top5`` (secondary — long-tail vocabularies
  are synonym-dense, top-1 alone understates alignment),
- the rare / common / frequent decomposition (per-category ``frequency``;
  the *rare* column is the headline),
- ``micro_top1`` for reference,
- COCO-style size bands (small < 32², medium < 96², large — thresholds on the
  annotation's mask ``area`` in original-image pixels) as the supplementary
  small-object stress-test table (micro within each band; the bands slice
  classes too thin for a stable macro),
- coverage counts (``n_regions``, ``n_classes_eval``, per-band class counts)
  so a subset run cannot masquerade as the full-split number.

Kept separate from ``runner.py`` (which owns the encoder forwards and the
readout variants), matching the ``<task>/metrics.py`` + ``<task>/runner.py``
split used across the package.
"""

from __future__ import annotations

import numpy as np
import torch

# COCO-convention area bands (pixels² in the original image frame).
AREA_SMALL_MAX = 32.0 ** 2
AREA_MEDIUM_MAX = 96.0 ** 2

_BANDS = ("rare", "common", "frequent")
_FREQ_TO_BAND = {"r": "rare", "c": "common", "f": "frequent"}
_SIZES = ("small", "medium", "large")


def area_size_band(area: float) -> str:
    """COCO-style size band for one instance's pixel area."""
    if area < AREA_SMALL_MAX:
        return "small"
    if area < AREA_MEDIUM_MAX:
        return "medium"
    return "large"


class LvisMacroMeter:
    """Accumulate fixed-vocabulary tallies for ONE result row across images.

    Args:
        class_frequencies: per-class ``"r"|"c"|"f"`` band, index-aligned with
            the classification vocabulary (``LvisVocabulary.frequencies``).
    """

    def __init__(self, class_frequencies: list[str]):
        unknown = set(class_frequencies) - set(_FREQ_TO_BAND)
        if unknown:
            raise ValueError(f"unknown LVIS frequency band(s): {sorted(unknown)}")
        self.bands = [_FREQ_TO_BAND[f] for f in class_frequencies]
        c = len(class_frequencies)
        self.n = np.zeros(c, dtype=np.int64)
        self.top1 = np.zeros(c, dtype=np.int64)
        self.top5 = np.zeros(c, dtype=np.int64)
        self.size_n = {s: 0 for s in _SIZES}
        self.size_top1 = {s: 0 for s in _SIZES}

    def update(
        self, logits: torch.Tensor, gt_idx: list[int], areas: list[float],
    ) -> list[int]:
        """Score one image's regions; returns per-region top-1 class columns.

        Args:
            logits: ``(R, C)`` region × full-vocabulary similarity logits.
            gt_idx: length-``R`` true class index per region.
            areas: length-``R`` instance pixel areas (size-band routing).
        """
        r = len(gt_idx)
        if r == 0:
            return []
        if logits.shape != (r, len(self.n)) or len(areas) != r:
            raise ValueError(
                f"meter shape mismatch: logits {tuple(logits.shape)} vs "
                f"{r} regions × {len(self.n)} classes ({len(areas)} areas)"
            )
        topk = logits.topk(min(5, logits.shape[-1]), dim=-1).indices.cpu()
        gt = torch.tensor(gt_idx, dtype=torch.long)
        hit1 = (topk[:, :1] == gt.unsqueeze(-1)).any(dim=-1).numpy()
        hit5 = (topk == gt.unsqueeze(-1)).any(dim=-1).numpy()
        np.add.at(self.n, gt_idx, 1)
        np.add.at(self.top1, gt_idx, hit1.astype(np.int64))
        np.add.at(self.top5, gt_idx, hit5.astype(np.int64))
        for i, area in enumerate(areas):
            band = area_size_band(float(area))
            self.size_n[band] += 1
            self.size_top1[band] += int(hit1[i])
        return topk[:, 0].tolist()

    def _macro(self, hits: np.ndarray, keep: np.ndarray) -> float | None:
        """Macro mean of per-class accuracy over ``keep`` classes with n ≥ 1."""
        mask = keep & (self.n > 0)
        if not mask.any():
            return None
        return float(np.mean(hits[mask] / self.n[mask]))

    def compute(self) -> dict[str, float]:
        """Flatten the tallies into the reported ``{metric: value}`` dict."""
        evaluated = self.n > 0
        band_arr = np.array(self.bands)
        m: dict[str, float] = {}

        for name, hits in (("top1", self.top1), ("top5", self.top5)):
            overall = self._macro(hits, np.ones_like(evaluated))
            if overall is not None:
                m[f"macc_{name}"] = overall
            for band in _BANDS:
                v = self._macro(hits, band_arr == band)
                if v is not None:
                    m[f"macc_{name}_{band}"] = v

        total = int(self.n.sum())
        if total:
            m["micro_top1"] = float(self.top1.sum() / total)
        for size in _SIZES:
            if self.size_n[size]:
                m[f"top1_{size}"] = self.size_top1[size] / self.size_n[size]
                m[f"n_{size}"] = float(self.size_n[size])

        m["n_regions"] = float(total)
        m["n_classes_eval"] = float(int(evaluated.sum()))
        for band in _BANDS:
            m[f"n_classes_{band}_eval"] = float(int((evaluated & (band_arr == band)).sum()))
        return m


def patch_bag_stats(bag_sizes: list[int]) -> dict[str, float]:
    """Summary stats of the patches-per-region distribution (sanity artifact).

    LVIS is small-object-heavy; a large mass at 1–2 patches means the
    box/mask→patch conversion, not the readout, is the binding constraint.
    """
    if not bag_sizes:
        raise ValueError("patch_bag_stats: empty bag-size list")
    arr = np.asarray(bag_sizes, dtype=np.int64)
    return {
        "n_regions": float(arr.size),
        "patches_mean": float(arr.mean()),
        "patches_p50": float(np.median(arr)),
        "frac_1patch": float((arr == 1).mean()),
        "frac_le2": float((arr <= 2).mean()),
        "frac_le4": float((arr <= 4).mean()),
        "patches_max": float(arr.max()),
    }
