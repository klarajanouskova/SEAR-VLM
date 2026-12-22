"""Hierarchy-level extraction and local-caption rendering for crop samples.

Turns one typed ``ObjectAnnotation`` into its hierarchy levels and the
augmented local caption(s) used to supervise a crop. Split out of
:mod:`datasets.hierarchy_crops.sample` (which keeps config, object selection,
and sample assembly) so this self-contained captioning sub-system can be read
and tested on its own. Depends only on the typed annotation schema — no PIL,
torch, or dataset plumbing.
"""
from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

from datasets.api_schema.objects_parts_structured.types import (
    Attributes,
    ObjectAnnotation,
)
from datasets.brief_loc_postproc import strip_location

if TYPE_CHECKING:
    from datasets.hierarchy_crops.sample import HierarchyConfig

# Caption-augmentation vocabulary. ``_AUGMENT_MODE`` is shared with
# ``HierarchyConfig`` validation (imported there); the others below are caption
# concerns owned here.
_AUGMENT_MODE = ("basic", "all", "sample")


# --------------------------------------------------------------------------- #
# Hierarchy levels
# --------------------------------------------------------------------------- #
def hierarchy_levels_kinded(obj: ObjectAnnotation) -> list[tuple[str, float | None, str]]:
    """(label, confidence, kind) broadest -> finest.

    ``kind`` is ``"coarser"`` | ``"basic"`` | ``"finer"``. Objects with no
    hierarchy yield just the basic label.
    """
    if obj.hierarchy is None:
        return [(obj.basic_label, None, "basic")]
    out: list[tuple[str, float | None, str]] = []
    for lc in reversed(obj.hierarchy.coarser_levels):
        out.append((lc.label, lc.confidence, "coarser"))
    out.append((obj.basic_label, obj.hierarchy.basic_confidence, "basic"))
    for lc in obj.hierarchy.finer_levels:
        out.append((lc.label, lc.confidence, "finer"))
    return out


def hierarchy_levels(obj: ObjectAnnotation) -> list[tuple[str, float | None]]:
    """(label, confidence) broadest -> finest (drops the kind)."""
    return [(lbl, conf) for lbl, conf, _ in hierarchy_levels_kinded(obj)]


def _clean_kinded(
    levels: list[tuple[str, float | None, str]]
) -> list[tuple[str, float | None, str]]:
    """Drop blank labels and case-insensitive duplicates, preserving order."""
    out, seen = [], set()
    for label, conf, kind in levels:
        norm = label.strip()
        key = norm.lower()
        if not norm or key in seen:
            continue
        seen.add(key)
        out.append((norm, conf, kind))
    return out


_ALLOWED_KINDS = {
    "all": {"coarser", "basic", "finer"},
    "coarser_basic": {"coarser", "basic"},
    "basic_finer": {"basic", "finer"},
    "basic": {"basic"},
}


# --------------------------------------------------------------------------- #
# Caption rendering
# --------------------------------------------------------------------------- #
# Common uncountable nouns that take no indefinite article ("a snow" is wrong).
_MASS_NOUNS = frozenset({
    "snow", "grass", "water", "sand", "ice", "rice", "hair", "dung", "mud",
    "smoke", "fog", "dust", "dirt", "foliage", "vegetation", "fur", "skin",
    "metal", "wood", "glass", "plastic", "fabric", "concrete", "asphalt",
    "food", "luggage", "equipment", "clothing", "furniture", "produce",
})


def a_or_an(label: str) -> str:
    """Best-effort indefinite article: ``"a "`` / ``"an "`` / ``""`` (mass noun)."""
    head = label.strip().lower().split()[0] if label.strip() else ""
    if not head or head in _MASS_NOUNS:
        return ""
    return "an " if head[0] in "aeiou" else "a "


def _render(template: str, label: str) -> str:
    return template.format(label=label, article=a_or_an(label))


def _join_and(values: tuple[str, ...]) -> str:
    """Join non-empty, stripped strings with ' and ', preserving order."""
    parts = [v.strip() for v in values if v and v.strip()]
    return " and ".join(parts)


# Modes for compose_attribute_caption (mirrors augment_mode).
_ATTR_MODE = _AUGMENT_MODE  # same set as augment_mode

# Prepositions that mark a pose value as relative to the wider scene rather than
# the object itself ("stopped on street", "served on plate") — dropped because a
# crop shows only the object.
_POSE_SCENE_PREPS = frozenset({
    "on", "in", "into", "onto", "over", "across", "along", "at", "near",
    "against", "beside", "behind", "under", "atop", "by", "through", "around",
    "toward", "towards",
})


def _keep_pose(value: str) -> str:
    """Return ``value`` if it is an object-intrinsic state, else ``""``.

    Keeps short states ("standing", "lying flat", "being worn"); drops
    scene-referential ones — longer than 3 words, or containing a scene/location
    preposition ("stopped on street", "jumping in midair").
    """
    v = (value or "").strip()
    if not v:
        return ""
    words = v.split()
    if len(words) > 3:
        return ""
    if any(w.lower().strip(",.") in _POSE_SCENE_PREPS for w in words):
        return ""
    return v


_LABEL_LEVELS = ("basic", "sample", "finer", "finest")


def normalize_label_level(value) -> str:
    """Map a ``sample_label_level`` config value (bool or str) to a canonical mode.

    ``False``/``None``/``"basic"``/``"off"`` → ``"basic"``;
    ``True``/``"sample"``/``"mixed"``/``"on"`` → ``"sample"``;
    ``"finer"``/``"finest"`` pass through. Anything else fails fast.
    """
    if value is None or value is False or value == "basic" or value == "off":
        return "basic"
    if value is True or value == "sample" or value == "mixed" or value == "on":
        return "sample"
    if value in ("finer", "finest"):
        return value
    raise ValueError(
        f"sample_label_level={value!r} invalid; expected one of "
        "{false/'basic', true/'sample', 'finer', 'finest'}"
    )


def _pick_label(basic_label, finer_labels, sample_levels, mode, rng) -> str:
    """Choose the caption noun for one crop, per the ``sample_levels`` policy.

    ``sample_levels`` is normalised (:func:`normalize_label_level`) to one of:
      - ``basic``  — the basic label (default).
      - ``sample`` — uniform pick over ``{basic} + distinct finer-level labels``.
      - ``finer``  — uniform pick over the **finer levels only** (basic if none).
      - ``finest`` — the single most-specific finer level (basic if none).

    Random modes use the per-visit ``rng`` when ``mode="sample"`` (training) and a
    deterministic seed otherwise, so validation/report are reproducible. ``finest``
    is deterministic by construction. ``finer_labels`` is ordered broadest→finest.
    """
    basic = (basic_label or "object").strip() or "object"
    lm = normalize_label_level(sample_levels)
    if lm == "basic":
        return basic
    finer = []
    seen = {basic.lower()}
    for f in finer_labels:
        f = (f or "").strip()
        if f and f.lower() not in seen:
            seen.add(f.lower())
            finer.append(f)
    if not finer:
        return basic
    if lm == "finest":
        return finer[-1]
    cands = ([basic] + finer) if lm == "sample" else finer
    if len(cands) == 1:
        return cands[0]
    if mode == "sample":
        return rng.choice(cands)
    return random.Random("|".join(cands)).choice(cands)


def compose_attribute_caption(
    basic_label: str,
    attrs: Attributes,
    *,
    mode: str = "all",
    field_prob: float = 0.5,
    rng: random.Random | None = None,
    finer_labels: tuple = (),
    sample_levels: bool | str = False,
) -> str:
    """Natural caption from the basic label + a selected subset of attributes.

    Eligible fields only — pre-modifiers ``condition``/``colors``/``materials``
    before the label; trailing clauses ``pose_or_state``/``expression``/
    ``markings`` (``with ...``)/``clothing`` (``wearing ...``) after it.
    ``size_cue`` and ``other`` are never used (whole-image-relative / free-text
    dumping ground). Within an included field every value is kept (joined with
    " and ") so the caption stays truthful. ``pose_or_state`` is value-filtered
    to object-intrinsic states (see :func:`_keep_pose`).

    ``mode`` (mirrors ``augment_mode``):
      - ``"all"``    — include every eligible field with a non-empty value
                       (deterministic; eval + report).
      - ``"sample"`` — include each eligible non-empty field iff
                       ``rng.random() < field_prob`` (per-visit training variety);
                       ``rng`` is required.
      - ``"basic"``  — no fields; bare ``"{article}{label}"``.

    ``sample_levels`` selects the noun's hierarchy level (see
    :func:`_pick_label`): ``basic`` (default), ``sample`` (random over
    ``{basic} + finer_labels``), ``finer`` (random over the finer levels only),
    or ``finest`` (the most-specific finer level). Random picks use the per-visit
    ``rng`` in ``sample`` mode and a deterministic seed otherwise.

    Article via :func:`a_or_an` on the first word of the assembled head;
    :func:`_collapse_repeats` removes an accidental duplicate word.
    """
    if mode not in _ATTR_MODE:
        raise ValueError(f"mode={mode!r} invalid; expected one of {_ATTR_MODE}")
    if mode == "sample" and rng is None:
        raise ValueError("compose_attribute_caption(mode='sample') requires an rng")

    label = _pick_label(basic_label, finer_labels, sample_levels, mode, rng)
    if mode == "basic":
        return _collapse_repeats(a_or_an(label) + label)

    def _keep() -> bool:
        # Called once per non-empty eligible field, in caption order.
        return True if mode == "all" else rng.random() < field_prob

    condition = (attrs.condition or "").strip()
    colors = _join_and(attrs.colors)
    materials = _join_and(attrs.materials)
    pose = _keep_pose(attrs.pose_or_state or "")
    expression = (attrs.expression or "").strip()
    markings = _join_and(attrs.markings)
    clothing = _join_and(attrs.clothing)

    premods: list[str] = []
    if condition and _keep():
        premods.append(condition)
    if colors and _keep():
        premods.append(colors)
    if materials and _keep():
        premods.append(materials)
    head = " ".join(premods + [label])
    caption = a_or_an(head) + head

    trailing: list[str] = []
    if pose and _keep():
        trailing.append(pose)
    if expression and _keep():
        trailing.append(expression)
    if markings and _keep():
        trailing.append(f"with {markings}")
    if clothing and _keep():
        trailing.append(f"wearing {clothing}")

    if trailing:
        caption = caption + ", " + ", ".join(trailing)
    return _collapse_repeats(caption)


def _mention_span(text: str, labels: list[str]) -> str | None:
    """Longest of ``labels`` occurring as a whole word in ``text`` (the object's
    mention span), or ``None``. Longest-first so "the CRT monitor" anchors on
    "CRT monitor", not the bare "monitor" (which would duplicate the qualifier).
    """
    for lab in sorted({l.strip() for l in labels if l.strip()}, key=len, reverse=True):
        if re.search(rf"\b{re.escape(lab)}\b", text, flags=re.IGNORECASE):
            return lab
    return None


def _replace_span(text: str, span: str, new_label: str) -> str:
    out = re.sub(rf"\b{re.escape(span)}\b", new_label, text, flags=re.IGNORECASE)
    return _collapse_repeats(out)


def _collapse_repeats(text: str) -> str:
    """Collapse immediately-repeated words, case-insensitively (safety net)."""
    return re.sub(r"\b(\w+)(\s+\1)+\b", r"\1", text, flags=re.IGNORECASE)


def _chosen_labels(
    obj: ObjectAnnotation,
    cfg: "HierarchyConfig",
    rng: random.Random,
    kinded: list[tuple[str, float | None, str]],
) -> tuple[str, list[str]]:
    """(basic_label, target labels) for the configured mode + swap_levels.

    ``kinded`` is the object's cleaned ``(label, conf, kind)`` levels, computed
    once by the caller (:func:`captions_for`) and shared to avoid re-parsing the
    hierarchy per crop.
    """
    if not kinded:
        kinded = [((obj.basic_label or "object").strip() or "object", None, "basic")]
    basic = (obj.basic_label or "").strip() or kinded[0][0]

    if cfg.augment_mode == "basic":
        return basic, [basic]

    allowed = [(l, c) for l, c, k in kinded if k in _ALLOWED_KINDS[cfg.swap_levels]]
    if not allowed:                                   # swap_levels filtered all out
        allowed = [(basic, None)]
    if cfg.augment_mode == "all":
        return basic, [l for l, _ in allowed]
    # "sample": one level, weighted by confidence
    labels = [l for l, _ in allowed]
    weights = [c if c is not None else 1.0 for _, c in allowed]
    if sum(weights) <= 0:
        weights = [1.0] * len(labels)
    return basic, [rng.choices(labels, weights=weights, k=1)[0]]


def captions_for(
    obj: ObjectAnnotation,
    cfg: "HierarchyConfig",
    rng: random.Random,
    *,
    kinded: list[tuple[str, float | None, str]] | None = None,
) -> list[str]:
    """Local caption(s) for an object under the configured augmentation.

    ``attributes`` mode honours ``augment_mode`` (``basic``/``all``/``sample``)
    to select how many eligible attribute fields appear, and uses the
    ``basic_label`` as the noun — or, when ``sample_label_level`` is set, a random
    pick over ``{basic_label} + finer hierarchy levels``; ``swap_levels`` is
    irrelevant to it.

    ``kinded`` (cleaned ``(label, conf, kind)`` levels) may be passed by callers
    that already computed it (:func:`build_sample`) so the hierarchy is parsed
    once per object rather than per caption; it is derived here when omitted.
    """
    if cfg.caption_source == "attributes":
        finer = (tuple(lc.label for lc in obj.hierarchy.finer_levels)
                 if obj.hierarchy else ())
        return [compose_attribute_caption(
            obj.basic_label, obj.attributes,
            mode=cfg.augment_mode, field_prob=cfg.attr_field_prob, rng=rng,
            finer_labels=finer, sample_levels=cfg.sample_label_level,
        )]
    if kinded is None:
        kinded = _clean_kinded(hierarchy_levels_kinded(obj))
    basic, chosen = _chosen_labels(obj, cfg, rng, kinded)
    if cfg.caption_source == "template":
        return [_render(cfg.caption_template, lbl) for lbl in chosen]
    return _brief_captions(obj, basic, chosen, cfg, kinded)


def _brief_captions(
    obj: ObjectAnnotation,
    basic: str,
    chosen_labels: list[str],
    cfg: "HierarchyConfig",
    kinded: list[tuple[str, float | None, str]],
) -> list[str]:
    """Brief description with the object's mention swapped for each level.

    Anchors on the longest hierarchy label present in the brief (see
    :func:`_mention_span`) so the swap is granularity-consistent and never
    duplicates a qualifier. Falls back to the template form when the object is
    not named in the brief (paraphrase) or the brief is empty. ``kinded`` is the
    object's cleaned levels (``_mention_span`` already dedups/drops blanks, so
    the cleaned labels yield the same span set as the raw levels).
    """
    brief = (obj.brief_description or "").strip()
    if cfg.strip_brief_location and brief:
        # Drop the image-location clause so the crop caption describes only the
        # object's appearance (the location isn't visible in a tight crop).
        brief = strip_location(brief)[0]
    if not brief:
        return [_render(cfg.caption_template, lbl) for lbl in chosen_labels]
    known = [basic] + [lbl for lbl, _, _ in kinded]
    span = _mention_span(brief, known)
    out = []
    for lbl in chosen_labels:
        if span is None:
            out.append(_render(cfg.caption_template, lbl))
        elif lbl.lower() == span.lower():
            out.append(brief)
        else:
            out.append(_replace_span(brief, span, lbl))
    return out


def hard_negatives(obj: ObjectAnnotation, cfg: "HierarchyConfig") -> list[dict]:
    """Confusable classes as captioned hard negatives (empty when none)."""
    negs = []
    for c in obj.confusable_with:
        label = (c.label or "").strip()
        if not label:
            continue
        negs.append({
            "label": label, "reason": c.reason,
            "caption": _render(cfg.caption_template, label),
        })
    return negs
