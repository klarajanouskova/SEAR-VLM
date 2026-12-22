"""Strip image-location context out of an object's ``brief_description``.

The ``objects_parts_structured`` ``brief_description`` field routinely fuses
*what an object looks like* with *where it sits in the image*
("the open white toilet **in the center**", "gray loveseat **in the corner**").
For crop-based finetuning the location half is not visible inside a tight crop
and only pollutes the caption, so this module separates the two.

:func:`strip_location` is a deterministic, model-free heuristic — a preposition +
position-word ruleset that cuts the trailing locative clause and strips a leading
position-adjective run. It is intentionally simple and inspectable: on Visual
Genome / DataComp it removes the location clause from ~84-89% of briefs at a
~6-8% residual real-leak rate (mostly intrinsic object-part terms like "chair
back" that should be kept).
The harder interleaved cases it cannot safely resolve are left for an (optional)
local-LLM pass.

Returns ``(appearance, removed_location)`` so callers can keep the stripped
location for audit. Use the ``appearance`` half as the crop caption.
"""
from __future__ import annotations

import re

# Prepositions that are essentially always spatial → cut on sight. ("nearest" is
# deliberately NOT here — as a leading adjective ("the nearest door") it would
# truncate to "the"; it is handled by the leading-adjective strip instead.)
_HARD_PREPS = {
    "behind", "above", "below", "beneath", "underneath", "atop", "beside",
    "alongside", "across", "along", "amid", "amidst", "amongst", "against",
    "near", "between",
}
# Gerunds that introduce a spatial extent clause → cut on sight.
_LOC_GERUNDS = {"extending", "spanning", "occupying", "stretching"}
# Extent participles that are locational only when followed by a determiner or a
# location noun ("covering the background", "filling the lower half"), but may be
# an ordinary word otherwise ("a protective covering", "running water").
_COND_GERUNDS = {
    "covering", "filling", "framing", "dominating", "surrounding",
    "overhanging", "running",
}
# Ambiguous prepositions — cut only with positive evidence (see below).
_AMBIG_PREPS = {"in", "on", "at", "by", "over", "under", "inside", "within",
                "from", "toward", "towards"}
# These ambiguous preps cut when directly followed by a determiner (relational
# position: "on the desk", "under the hot dog"). "in" is excluded — it routinely
# starts an *appearance* phrase ("in a red dress", "in profile").
_DET_CUT_PREPS = {"on", "at", "by", "over", "under", "inside", "within",
                  "from", "atop", "beneath", "underneath"}
_DETS = {"the", "a", "an", "its", "his", "her", "their", "this", "that"}
# If the leading-location strip leaves one of these as the head of the phrase, it
# mangled the caption (e.g. "left of center" -> "of center"): the object of a
# location word survived as a bare preposition. We fall back to the whole brief.
_DANGLING_LEAD_PREPS = _HARD_PREPS | _AMBIG_PREPS | {"of"}
# Bare location nouns that signal the tail is locative.
_LOC_NOUNS = {
    "left", "right", "center", "centre", "middle", "top", "bottom",
    "foreground", "background", "front", "back", "side", "sides", "edge",
    "corner", "distance", "half", "third", "quarter", "row", "scene", "image",
    "frame", "picture", "wall", "floor", "ground",
}
# Pure-location adjectives that can lead a brief as a *standalone* token
# ("central round table", "foreground sign", "the nearest door"). Bare "top" /
# "bottom" / "side" are deliberately excluded — "side table" / "top shelf" are
# object types, not positions — but they ARE allowed inside a hyphen compound
# ("left-side", "top-right"); see _POSITION_PARTS.
_LEADING_LOC_ADJ = {
    "central", "center", "centre", "foreground", "background", "left", "right",
    "upper", "lower", "distant", "nearest", "far", "farther", "further",
    "front", "rear", "middle", "topmost", "leftmost", "rightmost",
    "uppermost", "lowermost", "nearby", "adjacent", "overhead",
}
# Components allowed inside a *hyphenated* leading position compound. Broader
# than _LEADING_LOC_ADJ — includes bare position nouns that are fine to strip
# only when joined to another position word ("left-side", "bottom-center").
_POSITION_PARTS = _LEADING_LOC_ADJ | {"top", "bottom", "side", "sides", "back"}
# Determiners / counts / quantifiers kept at the head while stripping a leading
# location-adjective run after them ("two distant people" → "two people").
_SKIP_LEADING = _DETS | {
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "several", "many", "multiple", "numerous", "some", "both", "pair", "group",
    "cluster", "set", "row",
}
# Multiword triggers (checked on the lowercased token stream).
_MULTIWORD = [
    ("in", "front", "of"), ("next", "to"), ("to", "the", "left"),
    ("to", "the", "right"), ("in", "the", "foreground"),
    ("in", "the", "background"), ("in", "the", "distance"),
]


def _norm(tok: str) -> str:
    return tok.strip(",.;:").lower()


def _subtokens(tok: str) -> list[str]:
    """Split a token on hyphens/slashes so 'front-left' → ['front', 'left']."""
    return [p for p in re.split(r"[-/]", tok) if p]


def _is_loc_noun(tok: str) -> bool:
    """True if the token (or any hyphen/slash component) is a location noun."""
    return any(p in _LOC_NOUNS for p in _subtokens(tok))


def _is_position_word(tok: str) -> bool:
    """True if any hyphen/slash component is a location noun OR a positional
    adjective ('lower', 'upper', 'central', …) — used to detect locative tails
    like 'in the lower field' where the cue is an adjective, not a noun."""
    return any(p in _LOC_NOUNS or p in _LEADING_LOC_ADJ for p in _subtokens(tok))


def _is_leading_loc_adj(tok: str) -> bool:
    """True if the token is a leading position word that should be stripped.

    A standalone token must be in the strict _LEADING_LOC_ADJ set; a hyphen
    compound need only have all components in the broader _POSITION_PARTS. So
    'glass-top' (glass ∉) and bare 'side' (∉ strict) are kept, while
    'left-side', 'top-right' and 'upper-right' are stripped.
    """
    parts = _subtokens(tok)
    if not parts:
        return False
    if len(parts) == 1:
        return parts[0] in _LEADING_LOC_ADJ
    return all(p in _POSITION_PARTS for p in parts)


def _cut_index(tokens: list[str]) -> int:
    """Index of the first token that starts the trailing locative clause."""
    low = [_norm(t) for t in tokens]
    n = len(tokens)
    for i in range(n):
        w = low[i]
        # multiword phrase starting here?
        for phrase in _MULTIWORD:
            if tuple(low[i:i + len(phrase)]) == phrase:
                return i
        if w in _HARD_PREPS or w in _LOC_GERUNDS:
            return i
        nxt = low[i + 1] if i + 1 < n else ""
        if w in _COND_GERUNDS and (nxt in _DETS or _is_loc_noun(nxt)):
            return i
        if w in _AMBIG_PREPS:
            tail = low[i + 1:]
            if any(_is_position_word(t) for t in tail):
                return i
            if w in _DET_CUT_PREPS and nxt in _DETS:
                return i
    return n


def _strip_leading_location(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Drop a leading location-adjective run, preserving leading determiners /
    counts / quantifiers. Returns ``(kept, dropped)`` where *dropped* is the
    leading location tokens removed — they are positional, so the caller folds
    them into the ``location`` part rather than discarding them.

    'central round glass table' → (['round','glass','table'], ['central']);
    'the central kayaker'       → (['the','kayaker'], ['central']);
    'two distant people'        → (['two','people'], ['distant']);
    'left-side railing'         → (['railing'], ['left-side']).
    """
    out = list(tokens)
    head = []
    while out and _norm(out[0]) in _SKIP_LEADING:
        head.append(out.pop(0))
    dropped = []
    while out and _is_leading_loc_adj(_norm(out[0])):
        dropped.append(out.pop(0))
    # Don't strip away everything (e.g. brief was only "the central left").
    if not out:
        return tokens, []
    return head + out, dropped


def strip_location(brief: str) -> tuple[str, str]:
    """Split ``brief`` into ``(appearance, location)``.

    ``appearance`` is the location-free caption (the primary output, used as the
    crop caption). ``location`` is the positional text removed from it: both the
    leading location-adjective run and the trailing locative clause, in original
    order. Returns the brief unchanged (empty location) when no cue is found.

    >>> strip_location("the open white toilet in the center")
    ('the open white toilet', 'in the center')
    >>> strip_location("central round glass table in the foreground-middle")
    ('round glass table', 'central in the foreground-middle')
    >>> strip_location("a glass-top table")
    ('a glass-top table', '')
    """
    tokens = brief.split()
    if not tokens:
        return "", ""
    cut = _cut_index(tokens)
    kept, dropped_lead = _strip_leading_location(tokens[:cut])
    appearance = " ".join(kept).strip(" ,;")
    # location = leading position run (dropped from appearance) + trailing clause,
    # in original order, so it captures all the positional text we stripped.
    trailing = " ".join(tokens[cut:]).strip(" ,;")
    removed = " ".join([*dropped_lead, trailing] if trailing else dropped_lead).strip(" ,;")
    # Never return an empty appearance (e.g. brief is *only* a location phrase):
    # fall back to the whole brief so downstream code always has a head noun.
    if not appearance:
        return brief.strip(), ""
    # The leading strip can leave a dangling preposition when a location word was
    # the object of one ("left of center" -> "of center"): the head noun phrase is
    # now a bare preposition. Don't emit a mangled, still-locative caption — fall
    # back to the whole brief (recording nothing removed) rather than silently
    # mutating it. Skip only leading determiners (not quantifiers like "pair"):
    # "the pair of gloves" keeps a legitimate "of", whereas "left of center"
    # strips "left" and exposes a bare "of" as the head.
    head = next((_norm(t) for t in kept if _norm(t) not in _DETS), "")
    if head in _DANGLING_LEAD_PREPS:
        return brief.strip(), ""
    return appearance, removed
