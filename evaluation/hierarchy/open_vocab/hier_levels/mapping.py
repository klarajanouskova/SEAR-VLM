"""Map an API free-text label to a WordNet synset name.

Lemma heuristic: most-frequent noun sense of the label (spaces -> underscores),
falling back to the head noun for multi-word labels. Intentionally simple and
transparent; an embedding-anchored mapper can replace this behind the same
interface later. Word-sense ambiguity is not resolved — callers should report
the unmapped/ambiguous rate.
"""
from __future__ import annotations

from functools import lru_cache

from nltk.corpus import wordnet as wn


@lru_cache(maxsize=None)
def label_to_synset(label: str) -> str | None:
    """Return a WordNet noun synset name (e.g. ``dog.n.01``) or ``None``."""
    if not label:
        return None
    norm = label.strip().lower()
    if not norm:
        return None
    cands = wn.synsets(norm.replace(" ", "_"), pos=wn.NOUN)
    if not cands and " " in norm:
        head = norm.split()[-1]
        cands = wn.synsets(head, pos=wn.NOUN)
    return cands[0].name() if cands else None
