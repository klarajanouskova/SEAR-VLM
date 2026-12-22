"""Deterministic class-stratified subsampling.

Project convention: never subsample a classification
dataset by head-slicing (``dataset[:n]`` / ``range(n)``) — class-sorted layouts
make the head a tiny, easy subset of classes (IN-1k first-1000 images score
~91% vs the true ~77%). Subsample *stratified by class* instead.

This module is the canonical helper; import it rather than re-implementing a
per-script shuffle.
"""

from __future__ import annotations

import random
from collections.abc import Sequence


def stratified_subset_indices(
    labels: Sequence[int], limit: int, seed: int = 0
) -> list[int]:
    """Pick ``limit`` indices covering the label classes as evenly as possible.

    Round-robin over the classes (each class's own indices in a seeded random
    order, class visiting order seeded too) until the budget is spent, so a
    small subset still touches ``min(limit, n_classes)`` distinct classes and
    a large one approaches uniform per-class allocation. Deterministic in
    ``(labels, limit, seed)``.

    Args:
        labels: per-sample integer class labels (any hashable works).
        limit: number of indices to keep; ``< 0`` or ``>= len(labels)`` keeps
            everything.
        seed: RNG seed for the within-class and class-order shuffles.

    Returns:
        Sorted list of selected indices into ``labels``.
    """
    n = len(labels)
    if limit < 0 or limit >= n:
        return list(range(n))

    rng = random.Random(seed)
    by_class: dict = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(i)
    # Stable base order (sorted by class key), then seeded shuffles.
    classes = sorted(by_class, key=repr)
    rng.shuffle(classes)
    for c in classes:
        rng.shuffle(by_class[c])

    chosen: list[int] = []
    round_i = 0
    while len(chosen) < limit:
        took_any = False
        for c in classes:
            bucket = by_class[c]
            if round_i < len(bucket):
                chosen.append(bucket[round_i])
                took_any = True
                if len(chosen) == limit:
                    break
        if not took_any:  # pragma: no cover — limit < n guarantees progress
            break
        round_i += 1
    return sorted(chosen)


def deterministic_subset(items: list, limit: int, seed: int) -> list:
    """Seeded shuffle-and-truncate of an *unlabelled* list (``limit < 0`` keeps all).

    The unstratified counterpart to :func:`stratified_subset_indices`, for the
    benchmark loaders that subsample a list of **images** (RefCOCO/PhraseCut
    referring expressions, FG-OVD objects, COCO-Stuff label maps) rather than a
    class-labelled sample list. There is no per-image class to stratify by
    there — each image carries a variable-length bag of regions — so the
    head-slicing hazard the stratified helper exists to prevent does not apply.
    Do **not** reach for this on a classification split; use
    :func:`stratified_subset_indices`.
    """
    if limit is not None and limit >= 0 and len(items) > limit:
        rng = random.Random(seed)
        items = list(items)
        rng.shuffle(items)
        items = items[:limit]
    return items
