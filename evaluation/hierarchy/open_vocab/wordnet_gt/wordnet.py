"""Map WordNet synset names to their full hypernym-path structure.

VG objects carry WordNet synset names (e.g. ``clock.n.01``). For ground-truth
hierarchy we expand each synset to *all* its hypernym paths up to the root
``entity.n.01`` (WordNet nouns form a DAG, so a synset can have several paths).
"""
from __future__ import annotations

from functools import lru_cache

from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError

ROOT_SYNSET = "entity.n.01"


class WordNetUnavailableError(RuntimeError):
    """Raised when the nltk WordNet corpus is not installed."""


def ensure_wordnet() -> None:
    """Verify the WordNet corpus is loadable; raise an actionable error if not."""
    try:
        wn.ensure_loaded()
    except LookupError as exc:  # corpus not downloaded
        raise WordNetUnavailableError(
            "nltk WordNet corpus not found. Install it with:\n"
            "  python -c \"import nltk; nltk.download('wordnet'); "
            "nltk.download('omw-1.4')\"\n"
            "(downloads into ~/nltk_data). "
            f"Original error: {exc}"
        ) from exc


@lru_cache(maxsize=None)
def hypernym_paths(synset_name: str) -> tuple[tuple[str, ...], ...]:
    """All root->synset hypernym paths for a WordNet synset name.

    Returns a tuple of paths, each a tuple of synset names ordered from
    ``entity.n.01`` down to ``synset_name``. Returns ``()`` when the name is
    not a valid WordNet synset (caller records it as unmapped).
    """
    try:
        syn = wn.synset(synset_name)
    except (WordNetError, ValueError):
        return ()
    return tuple(
        tuple(s.name() for s in path) for path in syn.hypernym_paths()
    )
