"""Visual Genome dev-val shard: the on-disk schema and its in-memory types.

Why a shard at all
------------------
The four VG annotation files total ~2.3 GB of JSON (objects 349 MB, attributes
462 MB, region descriptions 712 MB, relationships 743 MB) and take minutes to
parse. The dev-val runs at *every* training eval, so it cannot pay that. The
builder (``build.py``) parses the raw files **once** and writes a compact shard
holding exactly what the three VG probes need; the loader reads only the shard.

Freezing it is the point, not an optimisation: a val set that drifts between
runs cannot rank checkpoints. The shard pins the image subset, the vocabulary,
*and the sampled hard negatives*, so two runs weeks apart are scored against
byte-identical questions.

The three probes
----------------
``region_recognition``  — object naming. Region identity is the **WordNet
    synset**, not the surface string: VG's ``man`` / ``guy`` / ``person`` are one
    concept, and scoring surface strings would mark a correct answer wrong (the
    exact false-negative failure that makes in-domain caption retrieval useless
    for checkpoint selection). The *prompt text* is the synset's most frequent
    surface name in VG (``trouser.n.01`` → "pants", not the stilted lemma
    "trouser") — identity from the synset, language from the data.

``attribute_recognition`` — attribute grounding. Holds the noun fixed and varies
    only the adjective (``"red car"`` vs ``"blue car"``), with negatives from the
    same family, so recognising the *object* earns nothing. This is the probe no
    other benchmark here has, and it is what region pooling is supposed to buy
    over a global embedding.

``region_caption`` — within-image region↔phrase retrieval over VG's human region
    descriptions. Needs no vocabulary: the hard negatives are the *other regions
    of the same image*, so it measures whether region embeddings are localised
    and mutually discriminative within one scene. Chance is 1/n_regions.

Split guard
-----------
The shard is built from **VG_100K only**. ``VG_100K_2`` is a *training* node for
earlier Visual Genome training runs, so validating on it
would leak. ``build.py`` refuses it outright rather than trusting a config.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evaluation.dense.samples import EvalSample, GTInstance

# Shard format version — bump on any breaking change to the on-disk layout, OR on
# a change that makes an existing shard's *questions* unsound, so a stale shard
# fails loudly instead of being silently reused (a shard is meant to be frozen
# forever; the only way to retire a bad one is to make the loader refuse it).
#   2: added per-object ``excluded`` (co-present WordNet relatives masked out of
#      that region's candidate row — see VGInstance.excluded_labels).
#   3: hard negatives are now excluded against every synset ANNOTATED in the image,
#      not just the ones surviving the filters. A v2 shard could offer a concept
#      that VG annotates (a dog dropped for being a 4-px speck) as an "absent"
#      negative for that very image, scoring a correct model wrong — the poisoning
#      the exclusion exists to prevent. v2 shards must be rebuilt.
SHARD_VERSION = 3

# The VG image folders (see the split guard in the module docstring). Canonical
# names. Keep any other copy of this url->folder mapping in sync if VG's on-disk
# layout ever changes.
VG_VAL_FOLDER = "VG_100K"
VG_TRAIN_FOLDER = "VG_100K_2"


# --------------------------------------------------------------------------- #
# Attribute families
#
# VG ships 43 478 distinct attribute strings over ~1.06 M objects in VG_100K, and
# the tail is junk ("here", "on", "one", "part"). A top-N frequency cut would
# inherit that noise, so the families below are curated: each is a set of
# roughly mutually-exclusive adjectives, which is what makes "the true one should
# outrank its siblings" a well-posed question. Surface variants collapse to one
# canonical member (grey→gray, wood→wooden) — otherwise the canonical answer and
# its synonym would compete as separate candidates and both be counted wrong.
# --------------------------------------------------------------------------- #

ATTRIBUTE_FAMILIES: dict[str, tuple[str, ...]] = {
    "color": (
        "white", "black", "blue", "green", "red", "brown", "yellow",
        "silver", "gray", "orange", "pink", "purple", "tan", "gold", "beige",
    ),
    "material": (
        "wooden", "metal", "glass", "plastic", "brick", "concrete",
        "stone", "leather", "paper",
    ),
}

# Surface variant → canonical family member.
ATTRIBUTE_ALIASES: dict[str, str] = {
    "grey": "gray",
    "wood": "wooden",
    "metallic": "metal",
    "steel": "metal",
}


def canonical_attribute(raw: str) -> str | None:
    """Normalise one raw VG attribute string → canonical family member, or None.

    ``None`` means "not in any curated family" (the 43 K-string tail), and the
    caller drops it.
    """
    a = ATTRIBUTE_ALIASES.get(raw.strip().lower(), raw.strip().lower())
    for members in ATTRIBUTE_FAMILIES.values():
        if a in members:
            return a
    return None


def attribute_family(attr: str) -> str | None:
    """Family name of a canonical attribute (``"red"`` → ``"color"``)."""
    for fam, members in ATTRIBUTE_FAMILIES.items():
        if attr in members:
            return fam
    return None


# --------------------------------------------------------------------------- #
# In-memory types
# --------------------------------------------------------------------------- #

@dataclass
class VGInstance(GTInstance):
    """A VG object region.

    Extends :class:`GTInstance` (``label`` / ``box_xywh_norm`` / ``mask`` /
    ``iscrowd``) with the two VG-specific identities the probes need:

    - ``synset``: the concept key. Two regions are the same class iff their
      synsets match — never their ``label`` strings, which are surface forms.
    - ``attributes``: canonical family attributes this object carries, keyed by
      family (``{"color": "red"}``). Only families where the object has exactly
      one member are kept, so the attribute probe always has a single answer.

    ``label`` is the *prompt* text (the synset's most frequent VG surface name);
    ``mask`` is always ``None`` — VG has boxes only. ``excluded_labels`` carries
    this region's co-present WordNet relatives, which ``masked_candidate_cols``
    (overriding the base no-op) masks out of its candidate row.
    """

    synset: str = ""
    attributes: dict[str, str] = field(default_factory=dict)
    # Candidate labels that are NOT fair distractors *for this region*: the image's
    # other present concepts that are WordNet relatives of this region's synset. VG
    # annotates both "man" and "person" in one picture; since `man` IS a `person`,
    # offering "person" as a distractor for the man region asks an unanswerable
    # question and marks a correct model wrong — the false-negative trap this eval
    # exists to avoid (8.8% of regions / 30% of images: man↔person, jeans↔pants,
    # road↔street). Excluding the *sampled negatives*' relatives is not enough,
    # because these are co-present positives.
    excluded_labels: tuple[str, ...] = ()

    def masked_candidate_cols(self, cidx: dict[str, int]) -> list[int]:
        """Columns of this region's co-present WordNet relatives (never its own GT).

        Overrides :meth:`GTInstance.masked_candidate_cols` (a no-op on datasets with
        mutually-exclusive candidates). The ``e != self.label`` guard keeps a
        malformed instance that lists its own label as excluded from deleting its
        own answer.
        """
        return [cidx[e] for e in self.excluded_labels if e in cidx and e != self.label]


@dataclass(frozen=True)
class CaptionRegion:
    """One VG region description: a human phrase and the box it describes."""

    text: str
    box_xywh_norm: tuple[float, float, float, float]


@dataclass
class VGSample(EvalSample):
    """A VG image: object instances, frozen hard negatives, caption regions.

    ``negative_labels`` (inherited) are the shard's *frozen* sampled negatives —
    vocabulary concepts absent from the image and not WordNet relatives of
    anything in it. VG is not exhaustively annotated, so unlike SACo-Gold these
    are not *verified* absent; excluding hypernyms/hyponyms of the positives is
    what keeps "unlabelled but present" from poisoning them (a plain random
    sample would call a puppy region wrong for matching "dog").
    """

    caption_regions: list[CaptionRegion] = field(default_factory=list)


class VGVocabulary(list):
    """The top-K synset vocabulary: a ``list[str]`` of prompt names.

    Subclasses ``list`` so the shared loader contract ``(samples, vocab:
    list[str])`` holds and the generic ``region_recognition`` runner consumes it
    unchanged. Carries the synset↔name mapping alongside; the VG-specific tasks
    fail-fast on this type to reach it.

    Names are unique by construction (:func:`build.build_vocabulary` disambiguates
    collisions), so the ``name -> synset`` map is total.
    """

    def __init__(self, synsets: list[str], names: list[str]):
        if len(synsets) != len(names):
            raise ValueError(
                f"VGVocabulary: {len(synsets)} synsets vs {len(names)} names — "
                "the two lists are index-aligned and must match."
            )
        if len(set(names)) != len(names):
            raise ValueError(
                "VGVocabulary: prompt names are not unique — two synsets would "
                "share a candidate column and both be scored wrong. "
                "build_vocabulary() must disambiguate them."
            )
        super().__init__(names)
        self.synsets: list[str] = list(synsets)
        self.name_of: dict[str, str] = dict(zip(synsets, names))
        self.synset_of: dict[str, str] = dict(zip(names, synsets))
