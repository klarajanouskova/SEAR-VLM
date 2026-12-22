"""Label vocabulary -> pruned WordNet ancestor chains (precomputed once).

The per-crop hierarchy metric is keyed by **label** (each crop already carries
its API ``brief_description``), so resolution is a pure function of the label
vocabulary — no images, no model, and crucially **no WordNet at validation
time** once this table is built.

Pipeline per label::

    label  --label_to_synset-->  synset  --hypernym_paths-->  root->leaf path
                                          --prune (min_depth / drop_synsets /
                                                    max_rungs)-->  chain

When a synset has several hypernym paths (WordNet nouns are a DAG), we take the
**longest** path — the deepest, most specific lineage — so the per-level
structure is as rich as possible. ``depth`` is the position in the *full* path
from the true root (``entity.n.01`` = 0); pruning shallow nodes does **not**
renumber depths, so a concept's level always reflects its real WordNet depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from evaluation.hierarchy.open_vocab.hier_levels.mapping import label_to_synset
from evaluation.hierarchy.open_vocab.wordnet_gt.wordnet import hypernym_paths


@dataclass(frozen=True, slots=True)
class HierEntry:
    """A label's resolved WordNet ancestor chain.

    ``chain`` is root-first (broad -> specific) synset names after pruning;
    ``depths`` is the aligned true-WordNet depth of each chain element.
    Unmapped labels have ``synset is None`` and empty ``chain``/``depths``.
    """

    label: str
    synset: str | None
    chain: tuple[str, ...]
    depths: tuple[int, ...]

    def concept_at_depth(self, depth: int) -> str | None:
        """The chain concept at a given WordNet depth, or ``None``."""
        for c, d in zip(self.chain, self.depths):
            if d == depth:
                return c
        return None


@dataclass(frozen=True, slots=True)
class ResolveStats:
    n_labels: int
    n_mapped: int
    n_unmapped: int
    unmapped_rate: float
    unmapped_labels: tuple[str, ...]


def resolve_label_hierarchy(
    labels: Iterable[str],
    *,
    min_depth: int = 0,
    drop_synsets: Iterable[str] = (),
    max_rungs: int | None = None,
) -> tuple[dict[str, HierEntry], ResolveStats]:
    """Build a ``label -> HierEntry`` table over the unique labels.

    Pruning controls (applied in this order, none renumber depths):

    - ``drop_synsets`` — explicit stoplist (e.g. ``entity.n.01``);
    - ``min_depth`` — drop concepts shallower than this WordNet depth;
    - ``max_rungs`` — keep only the ``max_rungs`` deepest surviving concepts.
    """
    drop = set(drop_synsets)
    # Unique labels, order-preserving (resolution is per-label, not per-crop).
    unique = list(dict.fromkeys(labels))

    entries: dict[str, HierEntry] = {}
    unmapped: list[str] = []
    for label in unique:
        synset = label_to_synset(label)
        if synset is None:
            entries[label] = HierEntry(label, None, (), ())
            unmapped.append(label)
            continue
        paths = hypernym_paths(synset)
        if not paths:
            # Valid synset with no path is not expected (a synset always has at
            # least the singleton path), but guard rather than crash.
            entries[label] = HierEntry(label, synset, (), ())
            continue
        full = max(paths, key=len)  # deepest lineage
        kept = [
            (c, d)
            for d, c in enumerate(full)
            if d >= min_depth and c not in drop
        ]
        if max_rungs is not None and len(kept) > max_rungs:
            kept = kept[-max_rungs:]
        entries[label] = HierEntry(
            label,
            synset,
            tuple(c for c, _ in kept),
            tuple(d for _, d in kept),
        )

    n = len(unique)
    n_unmapped = len(unmapped)
    stats = ResolveStats(
        n_labels=n,
        n_mapped=n - n_unmapped,
        n_unmapped=n_unmapped,
        unmapped_rate=(n_unmapped / n if n else 0.0),
        unmapped_labels=tuple(unmapped),
    )
    return entries, stats
