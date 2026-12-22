"""FG-OVD caption-ranking metrics — pure metric math (no encoder / no I/O).

FG-OVD's leaderboard metric is COCO-detection **mAP**, but that measures a
detector that must *localize*. This task uses **GT boxes** ("GT-box caption
ranking"), and the benchmark's hard negatives are unique per object with
``instance_count == 0`` — never ground truth anywhere. Fed GT-box detections,
``torchmetrics``/``pycocotools`` mAP is therefore degenerate: each positive is a
lone true positive at its own box ⇒ AP≡1 ⇒ mAP≡1.0 regardless of how the model
scores the captions (verified empirically).

The score-sensitive signal in the GT-box setting is the **per-object rank of the
positive caption among its negatives** — exactly what FG-OVD's own ``ranks.py``
reports (median rank). For each object we rank the positive against its ``N``
hard negatives by region-embedding similarity and record

    rank = 1 + #{ negatives whose similarity ≥ the positive's similarity }

(ties count *against* the positive — the pessimistic convention, identical to
FG-OVD's ``sum(conf >= scores[0]) - 1`` with the positive at index 0). From the
accumulated ranks:

- ``median_rank`` — FG-OVD's headline (lower is better; 1 = perfect),
- ``rank@1`` — fraction of objects where the positive outranks every negative,
- ``mean_rank`` — the average rank,
- ``map`` — the per-object retrieval **Average Precision** with the positive as
  the single relevant item, averaged over objects. With one relevant item at
  rank ``r`` the AP is exactly ``1/r``, so this ``map`` equals the mean
  reciprocal rank — a legitimate, score-sensitive "mAP over the ranking" that
  honours the benchmark's headline-metric name without the GT-box degeneracy.

A benchmark reports these per track; :func:`macro_over_tracks` gives the
unweighted mean across the 8 tracks (FG-OVD's "mAP over tracks" aggregation).
"""

from __future__ import annotations

import numpy as np

# Keys the meter emits (also the keys :func:`macro_over_tracks` averages/sums).
_MEAN_KEYS = ("map", "rank@1", "median_rank", "mean_rank")
_SUM_KEYS = ("n_objects",)


def rank_of_positive(sims) -> int:
    """1-based pessimistic rank of the positive (index 0) among all candidates.

    ``sims`` is a 1-D sequence of candidate similarities with the **positive at
    index 0** and its hard negatives at ``1:``. Ties count against the positive,
    matching FG-OVD's ``ranks.py``.
    """
    arr = np.asarray(sims, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"sims must be a non-empty 1-D array, got shape {arr.shape}")
    pos = arr[0]
    return 1 + int(np.count_nonzero(arr[1:] >= pos))


class FgOvdRankMeter:
    """Accumulate per-object positive-vs-negatives ranks for ONE result row."""

    def __init__(self):
        self.ranks: list[int] = []
        self.n_neg: list[int] = []

    def add(self, rank: int, n_negatives: int) -> None:
        """Record one object's positive rank (1-based) and its negative count."""
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.ranks.append(int(rank))
        self.n_neg.append(int(n_negatives))

    def update_from_sims(self, sims) -> int:
        """Convenience: compute + record the rank from a candidate-similarity
        vector (positive at index 0); returns the rank."""
        rank = rank_of_positive(sims)
        # #candidates - 1 = #negatives.
        self.add(rank, int(np.asarray(sims).shape[-1]) - 1)
        return rank

    def compute(self) -> dict[str, float]:
        """Flatten the accumulated ranks into the reported ``{metric: value}``."""
        if not self.ranks:
            raise ValueError("FgOvdRankMeter.compute: no objects accumulated")
        r = np.asarray(self.ranks, dtype=np.float64)
        return {
            "map": float(np.mean(1.0 / r)),
            "rank@1": float(np.mean(r == 1)),
            "median_rank": float(np.median(r)),
            "mean_rank": float(r.mean()),
            "n_objects": float(r.size),
            "neg_per_obj_mean": float(np.mean(self.n_neg)) if self.n_neg else 0.0,
        }


def macro_over_tracks(per_track: dict[str, dict[str, float]]) -> dict[str, float]:
    """Aggregate per-track metric dicts into the macro-over-tracks summary row.

    The rank/`map` metrics are averaged **unweighted across tracks** (each track
    counts once — FG-OVD's "mAP over the 8 tracks"), object counts are summed,
    and ``n_tracks`` records how many tracks fed the macro so a partial run
    cannot masquerade as the full 8-track number.
    """
    if not per_track:
        raise ValueError("macro_over_tracks: no per-track metrics")
    rows = list(per_track.values())
    macro: dict[str, float] = {
        k: float(np.mean([row[k] for row in rows if k in row])) for k in _MEAN_KEYS
    }
    for k in _SUM_KEYS:
        macro[k] = float(np.sum([row.get(k, 0.0) for row in rows]))
    macro["n_tracks"] = float(len(rows))
    return macro
