"""Region-batch collator for VLM finetuning with object-level API annotations.

Takes a list of ``(image_tensor, _, meta)`` samples produced by a
:class:`~datasets.base_dataset.BaseDataset` that has an
``objects_parts_structured`` annotation source attached (so
``meta["annotation"]`` is an
:class:`~datasets.api_schema.objects_parts_structured.types.ImageAnnotation`),
and emits a **region batch**: one row per object that passes the
configurable filtering rules.

Output dict
-----------
``pixel_values``        ``(B_img, 3, H, W)`` — only the images that contributed
                        at least one region.
``region_image_idx``    ``(R,)`` long — which image each region belongs to,
                        indexing into ``pixel_values``.
``region_indices_pad``  ``(R, K_max)`` long; -1 marks padding.
``region_mask``         ``(R, K_max)`` bool; True = valid patch.
``region_texts``        list[str] of length R — rendered descriptions.
``region_meta``         list[dict] of length R — passthrough metadata for
                        diagnostics: source image_name, object_id,
                        basic_label, salience, bbox in normalised coords.
``global_image_idx``    ``(G,)`` long — rows of ``pixel_values`` that carry a
                        global caption (``include_global=True``; empty
                        otherwise), aligned with ``global_texts``. The pixels
                        are deliberately NOT duplicated: the task reuses its
                        single ViT forward over ``pixel_values`` for the
                        global term.
``diag``                dict with batch-level diagnostics: ``regions_total``,
                        ``regions_dropped_no_patches``, ``regions_dropped_filter``,
                        ``avg_patches_per_region``.

The collator is **stateless** across calls and safe to use from multiple
DataLoader workers.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from datasets.api_schema.objects_parts_structured.types import (
    ImageAnnotation,
    ObjectAnnotation,
)
from regions.patch_mapping import bbox_to_patch_indices_fractional


# ---------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------

#: Valid ``text_source`` modes — how a region's caption is sourced:
#:   "template"      — render ``text_template`` over the object's fields (default).
#:   "brief"         — the object's ``brief_description`` verbatim (original form).
#:   "sample_levels" — uniformly sample a label from the basic→fine-grained
#:                     hierarchy and substitute it into the template's
#:                     ``{basic_label}`` slot (granularity augmentation).
#:   "finest"        — deterministically take the FINEST label in the basic→fine
#:                     hierarchy and render it through the template's
#:                     ``{basic_label}`` slot. Like "sample_levels" but with no
#:                     stochasticity (always the last rung of the ladder), so it
#:                     needs no val downgrade. Falls back to ``basic_label`` when
#:                     the object carries no finer hierarchy.
#:   "mix"           — per region, uniformly pick ONE of the three *registers*
#:                     above: template(basic) | finest | brief. Note this is a
#:                     different axis from "sample_levels", which varies the
#:                     GRANULARITY within one register (the basic→fine ladder, all
#:                     rendered through the template). "mix" varies the register
#:                     itself — a short class name vs a fine-grained class name vs a
#:                     free-text description — so the model sees the same region
#:                     described in all the ways it will be queried at test time.
#:   "basic_bounding" — "template" (basic_label) with the object's structured
#:                     ``bounding_description`` appended as a trailing clause
#:                     ("a photo of dog, right side of the image"). Degrades to
#:                     plain "template" when the object has no bounding_description.
#:   "brief_bounding" — "brief" (brief_description verbatim) with the same
#:                     bounding_description clause appended. Degrades to plain
#:                     "brief" when there is no bounding_description.
#:   "brief_finest"  — "brief" (brief_description verbatim) with the FINEST
#:                     basic→fine hierarchy label appended as a trailing,
#:                     concretizing clause — the free text explains, the
#:                     appended label narrows it to the precise class
#:                     ("a large yellow banana on the table, ripe cavendish").
#:                     Degrades to plain "brief" when the object has no finer
#:                     hierarchy (nothing to concretize with).
#:   "random_form"   — per region, uniformly pick one of three caption forms
#:                     (stochastic; downgrades to "brief" for val). The three
#:                     forms depend on the pipeline (``obj.noun_phrase is None``):
#:                       * qwen/gpt object_parts record (noun_phrase None):
#:                         template(basic_label) · finest label · brief.
#:                       * grounded-concept record (noun_phrase set):
#:                         template(basic_label) · noun_phrase · brief.
#:                     Label-like forms render through the template's
#:                     ``{basic_label}`` slot; "brief" is verbatim (same
#:                     fallback rule). See :func:`_draw_random_form`.
TEXT_SOURCES = (
    "template", "brief", "sample_levels", "finest", "mix",
    "basic_bounding", "brief_bounding", "brief_finest", "random_form",
)

#: Registers that only appear AFTER per-region resolution (never valid as
#: cfg ``text.source``): ``_render_text``/``_render_hard_negative`` accept them
#: so a resolved ``random_form`` draw can be passed down explicitly.
RESOLVED_ONLY_SOURCES = ("noun_phrase",)

#: The registers ``"mix"`` samples between (uniform, per region).
MIX_SOURCES = ("template", "finest", "brief")


def _draw_random_form(obj: ObjectAnnotation) -> str:
    """Resolve ``"random_form"`` to a concrete register for one region (single draw).

    Pipeline A (qwen/gpt object_parts — ``obj.noun_phrase is None``):
    template · finest · brief. Pipeline B (grounded concepts): template ·
    noun_phrase · brief. Stochastic; seed via the DataLoader worker.
    """
    if obj.noun_phrase is None:
        return random.choice(("template", "finest", "brief"))
    return random.choice(("template", "noun_phrase", "brief"))


#: How the ``max_regions_per_image`` cap picks which regions survive:
#:   "salience" — the highest-salience objects (top-K, ties by id; deterministic).
#:   "random"   — a uniform random subset of the filtered candidates (train-time
#:                augmentation: over epochs the model sees the low-salience / smaller
#:                objects too, not only the few most salient ones). Stochastic — seed
#:                via the DataLoader worker; val pins "salience" for a stable monitor.
REGION_SELECTIONS = ("salience", "random")


def _basic_to_fine_labels(obj: ObjectAnnotation) -> list[str]:
    """Object labels from the basic level down to the finest, inclusive.

    ``(basic_label,) + hierarchy.finer_levels`` — the granularity ladder the
    ``sample_levels`` source draws from uniformly. Coarser-than-basic levels are
    intentionally excluded ("basic → fine-grained"). Empty labels are dropped;
    returns ``[basic_label]`` when the object carries no finer hierarchy.
    """
    basic = (obj.basic_label or "").strip()
    levels = [basic] if basic else []
    if obj.hierarchy is not None:
        levels += [
            lbl for lc in obj.hierarchy.finer_levels
            if (lbl := (lc.label or "").strip())
        ]
    return levels


def _object_label_ladder(obj: ObjectAnnotation) -> set[str]:
    """An object's basic->fine hierarchy as normalised keys (basic + finer
    levels; see :func:`_basic_to_fine_labels`, which this wraps).

    Used to guard in-batch hard negatives: a region's caption is rendered at
    exactly ONE level (e.g. "finest" -> "labrador"), but the object is also
    truthfully a "dog" (its basic_label) — a candidate negative matching
    EITHER rung, not just the one that got rendered this call, is a true
    description of the object and must not be used as a negative for it (see
    the ``hard_negative_texts`` guard in :meth:`RegionCollator.__call__`).

    COARSER levels are deliberately excluded, for two reasons: (1) like
    :func:`_basic_to_fine_labels`, only basic-to-fine ever gets rendered as a
    positive, so a coarser label is never what a collision would actually look
    like in caption text; (2) broad coarser categories are shared across
    unrelated siblings ("dog" and "cat" are both "animal") — matching on them
    would treat that shared ancestor as an identity collision and wrongly
    suppress genuinely useful sibling hard negatives (dog-vs-cat, car-vs-truck)
    just because both happen to appear somewhere in the same batch.
    """
    return {_dedup_key(lbl) for lbl in _basic_to_fine_labels(obj)}


def _clean_label(label: str) -> str:
    """Normalise a class label's surface form before it is substituted into text.

    snake_case underscores become spaces (whitespace collapsed), so a label like
    ``"german_shepherd"`` renders as natural language ``"german shepherd"``.
    Applied to every label put into caption text — region positives AND hard
    negatives alike — so the two never differ by surface form (the whole point of
    a *hard* negative), and so :func:`_dedup_key`'s underscore handling is a safety
    net rather than the only thing keeping snake/spaced spellings aligned.

    NOTE — baseline shift: because this also cleans the POSITIVE path (via
    :func:`_render_text`), any run with snake_case labels now trains on
    ``"a photo of german shepherd"`` rather than ``"...german_shepherd"`` even with
    hard negatives OFF. That is a strict text-quality win for SigLIP (natural
    language, closer to how the text tower was pretrained), but it changes the
    region-caption distribution: a fresh baseline is NOT byte-identical to one
    logged before this normalisation, so don't compare step-0 ``val/*`` across the
    change — only within it.
    """
    return re.sub(r"\s+", " ", (label or "").replace("_", " ")).strip()


def _render_label(label: str, template: str, fallback: str, max_chars: int) -> str:
    """Render a bare class label through the caption template (for hard negatives).

    Substitutes ``label`` into the template's ``{basic_label}`` slot (all other
    fields empty), so a confusable class is phrased exactly like a region's
    positive caption — e.g. ``"a photo of {basic_label}"`` → ``"a photo of wolf"``.
    """
    fields = {k: "" for k in (
        "basic_label", "brief_description", "bounding_description", "visibility",
        "salience", "colors", "materials", "pose_or_state", "size_cue", "condition",
    )}
    fields["basic_label"] = _clean_label(label)
    rendered = template.format(**fields).strip() or fallback
    return rendered[:max_chars].rstrip() if len(rendered) > max_chars else rendered


def _render_hard_negative(
    obj: ObjectAnnotation,
    label: str,
    source: str,
    template: str,
    fallback: str,
    max_chars: int,
) -> str | None:
    """Render a ``confusable_with`` label as a hard negative, matching the
    positive's phrasing style so the negative differs only in class, not
    surface form (an off-style negative is trivially distinguishable and
    defeats the point of a "hard" negative).

    ``"template"``, ``"finest"`` and ``"sample_levels"`` positives all
    substitute a label into ``template``'s ``{basic_label}`` slot, so
    :func:`_render_label` (label → same template) already matches. ``"brief"``
    positives are ``brief_description`` verbatim, so the negative instead
    swaps the object's own ``basic_label`` span inside its own
    ``brief_description`` for ``label`` — "same description, wrong class",
    mirroring :func:`_dominant_object_caption`'s global hard negatives.
    Returns ``None`` when there is no ``brief_description``/``basic_label`` to
    swap into (skip rather than fall back to a style-mismatched template
    rendering).

    ``"brief_finest"`` positives append the object's TRUE finest label as a
    trailing concretizer; ``confusable_with`` classes carry no finer hierarchy
    of their own to draw on, so the negative concretizes with the confusable
    ``label`` instead — same structural role (a trailing, class-specific
    clarifier), just no finer form to substitute — and only when the object
    actually has one (matching the positive's degrade-to-plain-"brief" rule).
    ``"basic_bounding"``/``"brief_bounding"`` render their base register's
    negative exactly as above, then append the SAME ``bounding_description``
    clause as the positive — the location is not part of what a hard negative
    should vary, only the class is.

    ``"noun_phrase"`` (pipeline B's :data:`RESOLVED_ONLY_SOURCES` register)
    positives are the object's ``noun_phrase`` rendered through ``template``'s
    ``{basic_label}`` slot; the negative swaps the object's own ``basic_label``
    span inside its own ``noun_phrase`` for ``label``, then renders THAT
    swapped phrase through the same ``template`` slot — "same noun phrase,
    wrong class, same template framing as the positive" (unlike the ``"brief"``
    span-swap above, whose positive is never template-wrapped to begin with).
    Returns ``None`` when there is no ``noun_phrase``/``basic_label`` to swap
    into. A noun phrase whose text does not literally contain the basic label
    (e.g. it was phrased around a synonym) still emits — the swap is a no-op,
    so the (unchanged) phrase gets template-wrapped as-is, identical to what
    this object's own positive would render; the ``_dedup_key`` collision
    filter in :meth:`RegionCollator.__call__` is what drops that case, not
    this function.
    """
    if source == "noun_phrase":
        from datasets.hierarchy_crops.sample_captions import _replace_span

        np_txt = _clean_label(obj.noun_phrase or "")
        basic = _clean_label(obj.basic_label or "")
        if not np_txt or not basic:
            return None
        neg = _replace_span(np_txt, basic, _clean_label(label))
        return _render_label(neg, template, fallback, max_chars)
    if source in ("brief", "brief_finest", "brief_bounding"):
        from datasets.hierarchy_crops.sample_captions import _replace_span

        brief = (obj.brief_description or "").strip()
        basic = _clean_label(obj.basic_label or "")
        if not brief or not basic:
            return None
        neg = _replace_span(brief, basic, _clean_label(label))
        if source == "brief_bounding":
            bounding = (obj.bounding_description or "").strip()
            if bounding:
                neg = f"{neg}, {bounding}"
        elif source == "brief_finest":
            levels = _basic_to_fine_labels(obj)
            finest = _clean_label(levels[-1]) if levels else ""
            if finest and finest != basic:
                neg = f"{neg}, {_clean_label(label)}"
        return neg[:max_chars].rstrip()
    if source == "basic_bounding":
        neg = _render_label(label, template, fallback, max_chars)
        bounding = (obj.bounding_description or "").strip()
        if bounding:
            neg = f"{neg}, {bounding}"
        return neg[:max_chars].rstrip()
    return _render_label(label, template, fallback, max_chars)


def _dedup_key(text: str) -> str:
    """Normalise a rendered caption for hard-negative collision checks.

    Lowercases and treats snake_case underscores as word breaks (collapsing the
    resulting whitespace), so a confusable that matches a region positive only up
    to casing or underscores — e.g. ``"a photo of German_Shepherd"`` vs
    ``"a photo of german shepherd"`` — is dropped rather than kept as a false
    negative column. Used only for the equivalence test; the emitted negative
    keeps its original surface form.
    """
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().lower()


def _render_text(
    obj: ObjectAnnotation,
    template: str,
    fallback: str,
    max_chars: int,
    source: str = "template",
) -> str:
    """Render an object's text label according to ``source`` (see :data:`TEXT_SOURCES`).

    ``"template"`` formats ``template`` over the object's fields. Supported keys:
    ``basic_label``, ``brief_description``, ``bounding_description``,
    ``visibility``, ``salience``, plus the ``attributes.<field>`` joined as
    comma-separated strings. ``"brief"`` returns ``brief_description`` verbatim.
    ``"sample_levels"`` uniformly samples a label from the basic→fine-grained
    hierarchy (:func:`_basic_to_fine_labels`) and renders it through ``template``
    in the ``{basic_label}`` slot — so the prompt format is unchanged and only
    the granularity varies (stochastic; seed via the DataLoader worker).
    ``"finest"`` renders the last (finest) label of that same ladder — the most
    fine-grained description available, deterministically (falls back to
    ``basic_label`` when no finer hierarchy exists).

    ``"mix"`` uniformly picks one of ``template`` / ``finest`` / ``brief`` per
    region and renders that. It varies the *register* (short class name vs
    fine-grained class name vs free-text description), where ``sample_levels``
    varies the *granularity* inside one register — a different axis, so the two
    compose rather than compete.

    ``"basic_bounding"`` / ``"brief_bounding"`` append the object's
    ``bounding_description`` as a trailing clause onto the "template" / "brief"
    rendering respectively (degrading gracefully to the plain register when
    there is no bounding_description). ``"brief_finest"`` appends the FINEST
    basic→fine hierarchy label onto "brief" as a trailing, concretizing clause
    (see :data:`TEXT_SOURCES` for the full description of all three).

    ``"random_form"`` resolves to one of ``template`` / ``finest`` / ``brief``
    (pipeline A) or ``template`` / ``noun_phrase`` / ``brief`` (pipeline B) via
    :func:`_draw_random_form`, then falls through to that concrete register —
    stochastic, exactly like "mix". ``"noun_phrase"`` (a
    :data:`RESOLVED_ONLY_SOURCES` register, never a valid cfg ``text.source``)
    renders the object's ``noun_phrase`` through the ``{basic_label}`` slot,
    degrading to ``basic_label`` when the object carries no noun phrase.

    Missing / empty fields collapse to the empty string; if the final rendered
    text is empty, return ``fallback``. Truncated to ``max_chars``.
    """
    if source not in TEXT_SOURCES + RESOLVED_ONLY_SOURCES:
        raise ValueError(f"text source {source!r} invalid; choose one of {TEXT_SOURCES}.")

    if source == "random_form":
        source = _draw_random_form(obj)   # callers wanting a shared draw resolve first

    if source == "mix":
        # Pick the register per region, then fall through to render it. Stochastic
        # (seed via the DataLoader worker), exactly like ``sample_levels``.
        source = random.choice(MIX_SOURCES)

    if source in ("brief", "brief_bounding", "brief_finest"):
        rendered = (obj.brief_description or "").strip() or fallback
        if source == "brief_finest" and rendered != fallback:
            # Append the FINEST basic→fine hierarchy label as a trailing,
            # concretizing clause — the brief gives the general appearance/
            # context, the appended label narrows it to the precise class.
            # Natural language, not an in-place span swap. Degrades to plain
            # "brief" when the object has no finer hierarchy.
            basic = _clean_label(obj.basic_label or "")
            levels = _basic_to_fine_labels(obj)
            finest = _clean_label(levels[-1]) if levels else ""
            if finest and finest != basic:
                rendered = f"{rendered}, {finest}"
        if source == "brief_bounding" and rendered != fallback:
            bounding = (obj.bounding_description or "").strip()
            if bounding:
                rendered = f"{rendered}, {bounding}"
        return rendered[:max_chars].rstrip() if len(rendered) > max_chars else rendered

    attrs = obj.attributes
    basic_label = obj.basic_label or ""
    if source == "sample_levels":
        levels = _basic_to_fine_labels(obj)
        if levels:
            basic_label = random.choice(levels)
    elif source == "finest":
        levels = _basic_to_fine_labels(obj)
        if levels:
            basic_label = levels[-1]
    elif source == "noun_phrase":
        np_txt = _clean_label(obj.noun_phrase or "")
        if np_txt:
            basic_label = np_txt
    fields: dict[str, str] = {
        "basic_label": _clean_label(basic_label),
        "brief_description": obj.brief_description or "",
        "bounding_description": obj.bounding_description or "",
        "visibility": obj.visibility or "",
        "salience": f"{obj.salience:.2f}",
        "colors": ", ".join(attrs.colors),
        "materials": ", ".join(attrs.materials),
        "pose_or_state": attrs.pose_or_state or "",
        "size_cue": attrs.size_cue or "",
        "condition": attrs.condition or "",
    }
    try:
        rendered = template.format(**fields).strip()
    except KeyError as exc:
        raise ValueError(
            f"Unknown template field {{{exc.args[0]}}} in region text template "
            f"{template!r}. Supported: {sorted(fields)}"
        ) from None
    if not rendered:
        rendered = fallback
    if source == "basic_bounding" and rendered != fallback:
        # Append the structured location clause onto the basic-label rendering
        # ("basic + bounding") — degrades to plain "template" when the object
        # carries no bounding_description.
        bounding = fields["bounding_description"].strip()
        if bounding:
            rendered = f"{rendered}, {bounding}"
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars].rstrip()
    return rendered


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def _global_caption(ann: ImageAnnotation, meta: dict, max_chars: int) -> str:
    """Image-level caption for the global-contrastive term.

    Prefers the API ``image_summary`` (the same source the crop pipeline uses as
    ``global_caption``); falls back to the DataComp alt-text ``caption``. Returns
    ``""`` when neither is present (the image is then dropped from the global term).
    """
    cap = (getattr(ann, "image_summary", None) or "")
    if not cap and isinstance(meta, dict):
        cap = meta.get("caption") or ""
    cap = cap.strip()
    return cap[:max_chars].rstrip()


def _dominant_object_caption(
    ann: ImageAnnotation, max_chars: int, *, hard_negatives: bool,
) -> tuple[str, list[str]]:
    """Global caption built from the image's single most-dominant object.

    Takes the highest-salience object and uses its ``brief_description`` as the
    caption, but **swaps the basic-level label for a randomly sampled basic→fine
    hierarchy level** in place (reusing the crop pipeline's machinery —
    :func:`_pick_label` + :func:`_replace_span`), so the object's name varies
    across granularities while the rest of the brief (including its **location**)
    is kept verbatim. e.g. brief "large rectangular industrial machine component
    lying across the center foreground" → "... industrial module ... center
    foreground".

    When ``hard_negatives`` is set, also returns the same brief with the label
    swapped to each ``confusable_with`` class — *same description, wrong class* —
    the in-batch hard negatives. Returns ``("", [])`` if no object has a brief.
    """
    from datasets.hierarchy_crops.sample_captions import _pick_label, _replace_span

    objs = [o for o in ann.objects if (o.brief_description or "").strip()]
    if not objs:
        return "", []
    obj = max(objs, key=lambda o: o.salience)
    basic = (obj.basic_label or "").strip()
    brief = obj.brief_description.strip()
    finer = [lc.label for lc in obj.hierarchy.finer_levels] if obj.hierarchy else []
    picked = _pick_label(basic or "object", finer, "sample", "sample", random)
    cap = (_replace_span(brief, basic, picked) if basic else brief)[:max_chars].rstrip()
    hard: list[str] = []
    if hard_negatives and basic:
        for conf in obj.confusable_with:
            if (conf.label or "").strip():
                hard.append(_replace_span(brief, basic, conf.label)[:max_chars].rstrip())
    return cap, hard


def _bbox_norm_area(bbox: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _object_passes_filter(
    obj: ObjectAnnotation,
    *,
    min_salience: float,
    min_bbox_norm_area: float,
    drop_fully_occluded: bool,
    include_parts: bool = True,
) -> bool:
    if not include_parts and obj.salience < 0.5:
        return False
    if obj.salience < min_salience:
        return False
    if drop_fully_occluded and obj.visibility == "fully_occluded":
        return False
    if _bbox_norm_area(obj.bounding_box) < min_bbox_norm_area:
        return False
    return True


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

@dataclass
class RegionCollator:
    """Collate per-image samples into a region-level batch.

    Args:
        image_size: Model's input side length (pixels), e.g. 224.
        patch_size: Model's patch side length (pixels), e.g. 16.
        min_overlap: Minimum fractional patch area inside the bbox to keep
            the patch. Default 0.25 (the "25 % rule").
        min_salience: Drop objects with salience below this threshold.
        min_bbox_norm_area: Drop objects whose normalised bbox area is below
            this (avoid degenerate / one-patch boxes).
        drop_fully_occluded: When True, drop objects whose ``visibility`` is
            ``"fully_occluded"``.
        max_regions_per_image: After filtering, cap the number of regions per
            image. Selection prefers higher salience.
        include_parts: When False, drop objects with ``salience < 0.5``
            (the schema's salient-object threshold) so only main objects
            contribute regions.
        text_template: ``str.format`` template — see :func:`_render_text`.
        text_fallback: Used when the rendered text is empty.
        text_max_chars: Truncate rendered text to this many characters.
        text_keyer: Optional function ``(rendered_text) -> str`` producing
            an equivalence key for soft-match negatives. Defaults to
            ``str.lower`` so casing alone doesn't split classes.
    """

    image_size: int
    patch_size: int
    min_overlap: float = 0.25
    min_salience: float = 0.0
    min_bbox_norm_area: float = 0.005
    drop_fully_occluded: bool = True
    max_regions_per_image: int = 6
    include_parts: bool = True
    text_template: str = "a photo of {basic_label}"
    text_fallback: str = "an object"
    text_max_chars: int = 200
    # How region captions are sourced — see :data:`TEXT_SOURCES`. "template"
    # (default), "brief" (brief_description verbatim), "sample_levels"
    # (uniformly sample basic→fine-grained granularity), "finest", "mix", or
    # the bounding/finer combos "basic_bounding" / "brief_bounding" /
    # "brief_finest". The val loader pins a deterministic source (see
    # RegionContrastiveTask.build_dataloaders) — all of these already are,
    # except "mix" and "sample_levels".
    text_source: str = "template"
    # How the max_regions_per_image cap selects survivors — see REGION_SELECTIONS.
    # "salience" (default, top-K) or "random" (uniform subset, a train augmentation
    # so the model also sees the smaller / less-salient regions). Val pins "salience".
    region_selection: str = "salience"
    text_keyer: Callable[[str], str] = field(default=lambda s: s.lower())
    # Global-caption auxiliary: when True, also emit ``global_image_idx`` —
    # the ``pixel_values`` row of each region-contributing image that has an
    # image-level caption (API ``image_summary``, falling back to the DataComp
    # ``caption``) — paired with ``global_texts`` for a whole-image contrastive
    # term. Indices instead of duplicated pixels: the rows would be
    # byte-identical to ``pixel_values`` entries, and the task pools the global
    # embedding from the region path's ViT tokens (one vision forward per step).
    include_global: bool = False
    # Hard negatives: when True, expand the in-batch text columns with each
    # region's ``confusable_with`` labels (the annotation's plausible-alternative
    # classes), rendered to match ``text_source``'s phrasing style — see
    # :func:`_render_hard_negative` — so a negative differs from its region's
    # positive only in class, not surface form. They become extra negative-only
    # columns in the (R, R+H) similarity matrix — enriching the negative pool with
    # *challenging* distractors to mimic a larger / more diverse batch without more
    # images. Emitted as ``hard_negative_texts`` (deduped; any that collide with a
    # region positive are dropped to avoid false negatives — including CROSS-LEVEL
    # collisions, e.g. a "dog" confusable dropped because some OTHER region's
    # basic_label is "dog" even though that region's own caption rendered at
    # "finest" as "labrador"; see :func:`_object_label_ladder`).
    hard_negatives: bool = False
    max_hard_negatives_per_region: int = 8
    # Global-caption source: "image_summary" (default) or "dominant_object" (the
    # most-salient object's brief caption with a sampled basic→fine label swap,
    # location kept; see :func:`_dominant_object_caption`). When
    # ``global_hard_negatives`` is set with the dominant-object source, the same
    # brief swapped to each ``confusable_with`` class is emitted as
    # ``global_hard_negative_texts`` (in-batch hard negatives for the global term).
    global_caption_source: str = "image_summary"
    global_hard_negatives: bool = False

    def __post_init__(self) -> None:
        # Fail-fast on an unknown region_selection: the cap branch treats anything
        # that isn't "random" as "salience", so a typo would silently pick top-K
        # instead of raising (the repo's no-silent-default rule).
        if self.region_selection not in REGION_SELECTIONS:
            raise ValueError(
                f"region_selection {self.region_selection!r} invalid; "
                f"choose one of {REGION_SELECTIONS}."
            )

    def __call__(self, batch: list[tuple[Any, Any, dict]]) -> dict[str, Any]:
        pixel_values_list: list[torch.Tensor] = []
        region_image_idx_list: list[int] = []
        region_indices_list: list[list[int]] = []
        region_texts: list[str] = []
        region_text_keys: list[str] = []
        region_meta: list[dict] = []
        # Confusable-class distractors (hard negatives), keyed by the confusable's
        # OWN normalised label (not the rendered text) — see the cross-level guard
        # below, where this key is checked against every region's FULL hierarchy
        # ladder, not just its one rendered caption.
        hard_neg_by_label: dict[str, set[str]] = {}
        # Union of every accepted region's basic->fine label ladder (basic +
        # finer, via :func:`_object_label_ladder` — NOT coarser, see its
        # docstring) — batch-wide, so it also catches CROSS-IMAGE collisions:
        # e.g. region A's caption renders at "finest" ("labrador"), while
        # region B (a different image) lists "dog" as a confusable. "dog" is
        # region A's basic_label too — a true description of it — so it must
        # not become A's negative just because "labrador" != "dog" as rendered
        # strings. Only populated when hard_negatives is on.
        region_identity_keys: set[str] = set()

        regions_dropped_filter = 0
        regions_dropped_no_patches = 0
        regions_total_candidates = 0

        # Global-caption auxiliary (whole image ↔ its caption).
        global_image_idx_list: list[int] = []
        global_texts: list[str] = []
        global_hard_neg_set: set[str] = set()   # dominant-object confusable captions

        next_image_slot = 0  # only images that contribute regions are kept

        for img_tensor, _label, meta in batch:
            ann = meta.get("annotation") if isinstance(meta, dict) else None
            if not isinstance(ann, ImageAnnotation):
                continue

            # Filter + rank objects.
            candidates: list[ObjectAnnotation] = []
            for obj in ann.objects:
                regions_total_candidates += 1
                if not _object_passes_filter(
                    obj,
                    min_salience=self.min_salience,
                    min_bbox_norm_area=self.min_bbox_norm_area,
                    drop_fully_occluded=self.drop_fully_occluded,
                    include_parts=self.include_parts,
                ):
                    regions_dropped_filter += 1
                    continue
                candidates.append(obj)

            if not candidates:
                continue

            # Cap to max_regions_per_image. "salience" keeps the top-K (deterministic);
            # "random" keeps a uniform subset so, over epochs, the smaller / less-salient
            # objects contribute too — a train augmentation. The random draw is seeded by
            # the DataLoader worker (finetune.repro), exactly like the stochastic text
            # sources; val pins "salience" (see RegionContrastiveTask._region_loaders).
            if self.region_selection == "random":
                if len(candidates) > self.max_regions_per_image:
                    candidates = random.sample(candidates, self.max_regions_per_image)
                candidates.sort(key=lambda o: o.id)   # stable order within the kept set
            else:
                candidates.sort(key=lambda o: (-o.salience, o.id))
                if len(candidates) > self.max_regions_per_image:
                    candidates = candidates[: self.max_regions_per_image]

            image_slot_assigned = False
            for obj in candidates:
                bbox_pix = obj.box_pixels(self.image_size, self.image_size)
                # ``bbox_to_patch_indices_fractional`` also returns per-patch
                # fractional overlaps; we discard them here because the SigLIP2
                # attention pool already learns its own per-token weighting via
                # cross-attention. Reserved for a future overlap-weighted
                # pooling path (would need pool_with_attention_head_grad to
                # accept per-token weights).
                indices, _fractions = bbox_to_patch_indices_fractional(
                    bbox_pix,
                    image_size=self.image_size,
                    patch_size=self.patch_size,
                    min_overlap=self.min_overlap,
                )
                if not indices:
                    regions_dropped_no_patches += 1
                    continue

                # Resolve the per-region register ONCE so the positive and its
                # hard negatives share the same surface form. "mix" draws one of
                # template/finest/brief per region, and "random_form" draws one
                # of its pipeline-specific forms (template/finest/brief, or
                # template/noun_phrase/brief — see ``_draw_random_form``) — a
                # single RNG draw here that replaces the internal draw inside
                # ``_render_text``; every other source is already a concrete
                # register. Passing the resolved register to
                # ``_render_hard_negative`` is what lets a "brief"-drawn (or
                # "noun_phrase"-drawn) region get span-swapped, style-matched
                # negatives instead of the template-style ones a bare
                # ``source="mix"``/``"random_form"`` would otherwise force.
                region_source = self.text_source
                if region_source == "mix":
                    region_source = random.choice(MIX_SOURCES)
                elif region_source == "random_form":
                    region_source = _draw_random_form(obj)
                rendered = _render_text(
                    obj,
                    template=self.text_template,
                    fallback=self.text_fallback,
                    max_chars=self.text_max_chars,
                    source=region_source,
                )

                if not image_slot_assigned:
                    pixel_values_list.append(img_tensor)
                    image_slot_assigned = True
                region_image_idx_list.append(next_image_slot)
                region_indices_list.append(indices)
                region_texts.append(rendered)
                region_text_keys.append(self.text_keyer(rendered))
                region_meta.append({
                    "image_name": meta.get("image_name"),
                    "object_id": obj.id,
                    "basic_label": obj.basic_label,
                    "salience": float(obj.salience),
                    "bbox_norm": tuple(obj.bounding_box),
                })
                if self.hard_negatives:
                    region_identity_keys.update(_object_label_ladder(obj))
                    for conf in obj.confusable_with[: self.max_hard_negatives_per_region]:
                        neg = _render_hard_negative(
                            obj, conf.label, region_source, self.text_template,
                            self.text_fallback, self.text_max_chars,
                        )
                        if neg:
                            label_key = _dedup_key(_clean_label(conf.label))
                            hard_neg_by_label.setdefault(label_key, set()).add(neg)

            if image_slot_assigned:
                if self.include_global:
                    if self.global_caption_source == "dominant_object":
                        cap, ghn = _dominant_object_caption(
                            ann, self.text_max_chars,
                            hard_negatives=self.global_hard_negatives,
                        )
                    else:
                        cap, ghn = _global_caption(ann, meta, self.text_max_chars), []
                    if cap:
                        # ``img_tensor`` already sits at row ``next_image_slot``
                        # of ``pixel_values``; record the index rather than the
                        # tensor so the image is never encoded twice.
                        global_image_idx_list.append(next_image_slot)
                        global_texts.append(cap)
                        global_hard_neg_set.update(ghn)
                next_image_slot += 1

        if not region_indices_list:
            return {
                "pixel_values": None,
                "region_image_idx": torch.zeros(0, dtype=torch.long),
                "region_indices_pad": torch.zeros(0, 0, dtype=torch.long),
                "region_mask": torch.zeros(0, 0, dtype=torch.bool),
                "region_texts": [],
                "region_text_keys": [],
                "region_meta": [],
                "global_image_idx": torch.zeros(0, dtype=torch.long),
                "global_texts": [],
                "hard_negative_texts": [],
                "global_hard_negative_texts": [],
                "diag": {
                    "regions_total": regions_total_candidates,
                    "regions_dropped_no_patches": regions_dropped_no_patches,
                    "regions_dropped_filter": regions_dropped_filter,
                    "avg_patches_per_region": 0.0,
                },
            }

        pixel_values = torch.stack(pixel_values_list, dim=0)
        k_max = max(len(idx) for idx in region_indices_list)
        r = len(region_indices_list)
        region_indices_pad = torch.full((r, k_max), -1, dtype=torch.long)
        region_mask = torch.zeros(r, k_max, dtype=torch.bool)
        total_patches = 0
        for i, idx in enumerate(region_indices_list):
            k = len(idx)
            region_indices_pad[i, :k] = torch.tensor(idx, dtype=torch.long)
            region_mask[i, :k] = True
            total_patches += k

        region_pos_keys = {_dedup_key(p) for p in region_texts}
        global_pos_keys = {_dedup_key(p) for p in global_texts}
        return {
            "pixel_values": pixel_values,
            "region_image_idx": torch.tensor(region_image_idx_list, dtype=torch.long),
            "region_indices_pad": region_indices_pad,
            "region_mask": region_mask,
            "region_texts": region_texts,
            "region_text_keys": region_text_keys,
            "region_meta": region_meta,
            "global_image_idx": torch.tensor(global_image_idx_list, dtype=torch.long),
            "global_texts": global_texts,
            # Hard-negative distractor texts, filtered two ways:
            #   1. cross-LEVEL guard — drop a whole confusable LABEL (all its
            #      renderings) if it matches the basic OR any finer rung of ANY
            #      region's hierarchy in the batch, not just the one level that
            #      region's own caption happened to render at. Without this, a
            #      "finest"-rendered "labrador" positive would not block another
            #      region's "dog" confusable from becoming its negative, even though
            #      "dog" is also a true description of the labrador (its basic_label).
            #      Coarser levels are NOT compared here — see
            #      :func:`_object_label_ladder` for why (shared ancestors like
            #      "animal" would otherwise suppress real dog-vs-cat negatives).
            #   2. exact-TEXT guard (unchanged) — a normalised-key match against a
            #      positive's rendered caption is dropped too, belt-and-braces for
            #      anything the label-level check doesn't cover (e.g. casing).
            "hard_negative_texts": sorted(
                t
                for label_key, texts in hard_neg_by_label.items()
                if label_key not in region_identity_keys
                for t in texts
                if _dedup_key(t) not in region_pos_keys
            ),
            "global_hard_negative_texts": sorted(
                t for t in global_hard_neg_set if _dedup_key(t) not in global_pos_keys
            ),
            "diag": {
                "regions_total": regions_total_candidates,
                "regions_dropped_no_patches": regions_dropped_no_patches,
                "regions_dropped_filter": regions_dropped_filter,
                "avg_patches_per_region": total_patches / max(1, r),
            },
        }


# ---------------------------------------------------------------------------
# Grounded-caption regions (CC3M caption-grounding stores)
# ---------------------------------------------------------------------------

@dataclass
class GroundedRegionCollator:
    """Collate grounded-caption samples into the same region-batch contract.

    Consumes items from :class:`~datasets.cc3m_wds.cc3m_grounded.CC3MGroundedWebDataset`
    (``emit="regions"``): ``{"image": tensor, "caption": str, "regions":
    [{"box": normalised xyxy, "text": n-gram, "score": float}, ...], "key": str}``.
    Region *selection* (score / n-gram / area / dedup) already happened in the
    dataset — this collator only maps each region's box to patch indices and
    assembles the batch, emitting exactly the :class:`RegionCollator` output
    dict (so :class:`~finetune.tasks.region_contrastive.RegionContrastiveTask`
    consumes it unchanged). The grounded GLOBAL caption per kept image is
    surfaced under the same ``global_pixel_values`` / ``global_texts`` contract
    that ``RegionCollator`` uses, so ``data.include_global=true`` drives the
    whole-image↔caption loss term (``_global_loss``); ``captions`` is kept as an
    alias of ``global_texts`` for diagnostics.
    """

    image_size: int
    patch_size: int
    min_overlap: float = 0.25
    text_max_chars: int = 200
    text_keyer: Callable[[str], str] = field(default=lambda s: s.lower())

    def __call__(self, batch: list[dict]) -> dict[str, Any]:
        pixel_values_list: list[torch.Tensor] = []
        captions: list[str] = []
        region_image_idx_list: list[int] = []
        region_indices_list: list[list[int]] = []
        region_texts: list[str] = []
        region_text_keys: list[str] = []
        region_meta: list[dict] = []

        regions_total = 0
        regions_dropped_no_patches = 0
        next_image_slot = 0

        for item in batch:
            image_slot_assigned = False
            for reg in item["regions"]:
                regions_total += 1
                box = reg["box"]
                bbox_pix = tuple(c * self.image_size for c in box)
                indices, _fractions = bbox_to_patch_indices_fractional(
                    bbox_pix,
                    image_size=self.image_size,
                    patch_size=self.patch_size,
                    min_overlap=self.min_overlap,
                )
                if not indices:
                    regions_dropped_no_patches += 1
                    continue
                text = str(reg["text"]).strip()[: self.text_max_chars].rstrip()
                if not image_slot_assigned:
                    pixel_values_list.append(item["image"])
                    captions.append(str(item["caption"]))
                    image_slot_assigned = True
                region_image_idx_list.append(next_image_slot)
                region_indices_list.append(indices)
                region_texts.append(text)
                region_text_keys.append(self.text_keyer(text))
                region_meta.append({
                    "image_name": item.get("key"),
                    "object_id": None,
                    "basic_label": text,
                    "salience": float(reg.get("score", 0.0)),  # grounding score in the salience slot
                    "bbox_norm": tuple(box),
                })
            if image_slot_assigned:
                next_image_slot += 1

        if not region_indices_list:
            return {
                "pixel_values": None,
                "captions": [],
                "global_pixel_values": None,
                "global_texts": [],
                "global_hard_negative_texts": [],
                "region_image_idx": torch.zeros(0, dtype=torch.long),
                "region_indices_pad": torch.zeros(0, 0, dtype=torch.long),
                "region_mask": torch.zeros(0, 0, dtype=torch.bool),
                "region_texts": [],
                "region_text_keys": [],
                "region_meta": [],
                "diag": {
                    "regions_total": regions_total,
                    "regions_dropped_no_patches": regions_dropped_no_patches,
                    "regions_dropped_filter": 0,
                    "avg_patches_per_region": 0.0,
                },
            }

        pixel_values = torch.stack(pixel_values_list, dim=0)
        k_max = max(len(idx) for idx in region_indices_list)
        r = len(region_indices_list)
        region_indices_pad = torch.full((r, k_max), -1, dtype=torch.long)
        region_mask = torch.zeros(r, k_max, dtype=torch.bool)
        total_patches = 0
        for i, idx in enumerate(region_indices_list):
            k = len(idx)
            region_indices_pad[i, :k] = torch.tensor(idx, dtype=torch.long)
            region_mask[i, :k] = True
            total_patches += k

        return {
            "pixel_values": pixel_values,
            "captions": captions,
            # Whole-image ↔ caption pairs for the optional global loss term.
            # RegionContrastiveTask._global_loss (and _evaluate_global) read the
            # RegionCollator contract — global_pixel_values / global_texts — not
            # `captions`, so emit it here too or data.include_global=true would
            # silently drop the global term. Each kept image appears once in
            # pixel_values with its caption aligned, so the global pairs are
            # exactly (pixel_values, captions); grounded regions carry no global
            # hard negatives.
            "global_pixel_values": pixel_values,
            "global_texts": captions,
            "global_hard_negative_texts": [],
            "region_image_idx": torch.tensor(region_image_idx_list, dtype=torch.long),
            "region_indices_pad": region_indices_pad,
            "region_mask": region_mask,
            "region_texts": region_texts,
            "region_text_keys": region_text_keys,
            "region_meta": region_meta,
            "diag": {
                "regions_total": regions_total,
                "regions_dropped_no_patches": regions_dropped_no_patches,
                "regions_dropped_filter": 0,
                "avg_patches_per_region": total_patches / max(1, r),
            },
        }
