"""Per-level statistics from a crop-vs-concept similarity matrix.

Pure numpy — no model, no WordNet. Consumes the precomputed ``label -> HierEntry``
table (see :mod:`resolve`) plus a similarity matrix ``sims[n_crops, n_concepts]``
in a fixed concept-bank order. Two complementary views:

- :func:`score_global_levels` — group the concept bank by WordNet depth; per
  level, softmax/argmax over that level's concepts. Answers "how well does the
  model discriminate at each granularity?".
- :func:`score_crop_paths` — per crop, softmax over its own (pruned) ancestor
  chain. Answers "which rung does the model prefer for this object?".

Crops whose label is unmapped (empty chain) are skipped everywhere.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from evaluation.hierarchy.open_vocab.hier_levels.resolve import HierEntry


@dataclass(frozen=True, slots=True)
class ConceptBank:
    """Fixed concept ordering shared by the similarity matrix.

    ``names`` are sorted by ``(depth, name)`` for determinism; ``index`` maps a
    synset name to its column; ``level_of`` maps it to its WordNet depth.
    """

    names: tuple[str, ...]
    index: dict[str, int]
    level_of: dict[str, int]

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(sorted({self.level_of[n] for n in self.names}))


def build_concept_bank(entries: dict[str, HierEntry]) -> ConceptBank:
    """Collect every (concept, depth) across all entries' chains.

    A synset always sits at the same WordNet depth, so the first depth seen for
    a concept is authoritative.
    """
    level_of: dict[str, int] = {}
    for e in entries.values():
        for c, d in zip(e.chain, e.depths):
            level_of.setdefault(c, d)
    names = tuple(sorted(level_of, key=lambda n: (level_of[n], n)))
    index = {n: i for i, n in enumerate(names)}
    return ConceptBank(names=names, index=index, level_of=level_of)


@dataclass(frozen=True, slots=True)
class LevelStats:
    level: int
    n: int                # crops with a GT concept at this level
    mean_gt_prob: float   # mean softmax prob of the GT concept within the level bank
    mean_gt_sim: float    # mean raw similarity of the GT concept
    top1_acc: float       # argmax over the level bank == GT concept


@dataclass(frozen=True, slots=True)
class PathStats:
    mean_expected_depth: float          # mean over crops of sum(depth * prob) along the path
    mean_prob_by_level: dict[int, float]  # avg path-softmax mass at each level


def _softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - np.max(v))
    return e / e.sum()


def score_global_levels(
    sims: np.ndarray,
    crop_labels: list[str],
    entries: dict[str, HierEntry],
    bank: ConceptBank,
) -> list[LevelStats]:
    """Per-level accuracy / GT-prob / GT-sim over the global concept bank."""
    sims = np.asarray(sims, dtype=np.float64)
    out: list[LevelStats] = []
    for level in bank.levels:
        level_names = [n for n in bank.names if bank.level_of[n] == level]
        cols = [bank.index[n] for n in level_names]
        n_correct = 0
        n = 0
        prob_sum = 0.0
        sim_sum = 0.0
        for i, label in enumerate(crop_labels):
            entry = entries.get(label)
            if entry is None:
                continue
            gt = entry.concept_at_depth(level)
            if gt is None:
                continue
            n += 1
            sub = sims[i, cols]
            sm = _softmax(sub)
            gt_pos = level_names.index(gt)
            prob_sum += float(sm[gt_pos])
            sim_sum += float(sims[i, bank.index[gt]])
            if level_names[int(np.argmax(sub))] == gt:
                n_correct += 1
        if n == 0:
            continue
        out.append(LevelStats(
            level=level,
            n=n,
            mean_gt_prob=prob_sum / n,
            mean_gt_sim=sim_sum / n,
            top1_acc=n_correct / n,
        ))
    return out


def score_crop_paths(
    sims: np.ndarray,
    crop_labels: list[str],
    entries: dict[str, HierEntry],
    bank: ConceptBank,
) -> PathStats:
    """Per-crop ancestor-path softmax: expected depth + mean prob mass per level."""
    sims = np.asarray(sims, dtype=np.float64)
    exp_depths: list[float] = []
    level_probs: dict[int, list[float]] = defaultdict(list)
    for i, label in enumerate(crop_labels):
        entry = entries.get(label)
        if entry is None or not entry.chain:
            continue
        cols = [bank.index[c] for c in entry.chain]
        sm = _softmax(sims[i, cols])
        exp_depths.append(float(np.dot(sm, np.asarray(entry.depths, dtype=np.float64))))
        for d, p in zip(entry.depths, sm):
            level_probs[d].append(float(p))
    mean_expected_depth = float(np.mean(exp_depths)) if exp_depths else 0.0
    mean_prob_by_level = {lvl: float(np.mean(ps)) for lvl, ps in sorted(level_probs.items())}
    return PathStats(
        mean_expected_depth=mean_expected_depth,
        mean_prob_by_level=mean_prob_by_level,
    )
