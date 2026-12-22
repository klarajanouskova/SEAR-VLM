"""The two VG-specific task runners: attribute grounding and region-caption retrieval.

Object naming on VG needs no runner — it *is* ``region_recognition``, run on VG
samples whose labels are synset-canonical. Reusing that runner unchanged is the
design: the dev metric and the reported test metric are then the same code path,
which is the whole reason this eval exists.
"""

from __future__ import annotations

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    xywh_norm_to_cxcywh,
)
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.visual_genome.metrics import AttributeMeter, CaptionRetrievalMeter
from evaluation.dense.visual_genome.schema import ATTRIBUTE_FAMILIES, VGSample


def _box_bag(encoder, box_xywh_norm) -> list[int]:
    """Patch bag for one normalised box. VG has no masks, so this is the only path."""
    return box_cxcywh_to_patch_indices(
        xywh_norm_to_cxcywh(box_xywh_norm),
        image_size=encoder.image_size, patch_size=encoder.patch_size,
        grid_size=encoder.grid_size, min_overlap=0.0,
    )


def task_attribute_recognition(
    encoders: list,
    samples: list[VGSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    families: list[str],
    template: str,
    viz_examples: int = 4,
) -> TaskResult:
    """Attribute grounding on GT boxes, noun held fixed.

    For each object carrying a single canonical attribute of a family, the
    candidate set is that family's adjectives composed with the object's *own*
    surface noun (``template.format(attr=..., noun=...)``). Recognising the noun
    therefore earns nothing — every candidate contains it — and only attribute
    grounding can move the score.

    Args:
        families: which families to score (``color`` / ``material``).
        template: prompt, e.g. ``"a {attr} {noun}"``.
    """
    unknown = set(families) - set(ATTRIBUTE_FAMILIES)
    if unknown:
        raise ValueError(
            f"attribute_recognition: unknown famil(ies) {sorted(unknown)}; "
            f"known: {sorted(ATTRIBUTE_FAMILIES)}."
        )

    metrics: dict[str, dict[str, float]] = {}
    preds: dict[str, dict] = {}

    for enc in encoders:
        emb = text_embedder(enc)
        meter = AttributeMeter()
        preds[enc.name] = {}
        for s in samples:
            tokens = None
            for fam in families:
                members = list(ATTRIBUTE_FAMILIES[fam])
                # Objects in this image that have exactly one attribute of this family.
                targets = [ins for ins in s.instances if fam in ins.attributes]
                if not targets:
                    continue
                if tokens is None:
                    tokens = cache.tokens(enc, s)
                # One candidate set per distinct noun (the noun is held fixed, so
                # each noun defines its own family-sized question).
                by_noun: dict[str, list] = {}
                for ins in targets:
                    by_noun.setdefault(ins.label, []).append(ins)
                for noun, group in by_noun.items():
                    cand = [template.format(attr=a, noun=noun) for a in members]
                    txt = emb(cand)                                   # (F, D)
                    bags = [_box_bag(enc, ins.box_xywh_norm) for ins in group]
                    pad, mask, img_idx = indices_to_bags(bags, [0] * len(bags), enc.device)
                    sem = enc.region_pool(tokens, pad, mask, img_idx)  # (R, D)
                    logits = enc.score(sem, txt)                      # (R, F)
                    gt_idx = [members.index(ins.attributes[fam]) for ins in group]
                    top1 = meter.update(
                        logits, gt_idx, family=fam, family_size=len(members),
                    )
                    preds[enc.name].setdefault(s.uid, []).extend(
                        (f"{ins.attributes[fam]} {noun}", f"{members[p]} {noun}",
                         members[p] == ins.attributes[fam])
                        for ins, p in zip(group, top1)
                    )
        metrics[enc.name] = meter.compute()

    viz_items: list[VizItem] = []
    shown = [s for s in samples if any(ins.attributes for ins in s.instances)][:viz_examples]
    for s in shown:
        boxes = [ins.box_xywh_norm for ins in s.instances if ins.attributes]
        panel = viz.boxes_overlay(cache.image(s), [(boxes, "#9467bd", "attributed")],
                                  title=f"{len(boxes)} attributed region(s)")
        lines = []
        for enc in encoders:
            rec = preds.get(enc.name, {}).get(s.uid, [])
            txt = ", ".join(f"“{gt}”→“{pred}”{' ✓' if ok else ' ✗'}" for gt, pred, ok in rec[:3])
            lines.append(f"<b>{enc.name}</b>: {txt}")
        viz_items.append(VizItem(title=f"image {s.image_id}", caption="<br>".join(lines),
                                 panels=[("attributed regions", panel)]))

    note = (
        "Attribute grounding on GT boxes: the candidate set is one attribute family "
        "composed with the region's OWN noun (“a red car” vs “a blue car” …), so "
        "recognising the object is worth nothing and only attribute grounding scores. "
        "Objects carrying two attributes of a family (a shirt that is both red and "
        "orange) are dropped — there is no single right answer. Compare attr_top1_* "
        "against attr_chance_* (1/|family|): at chance there is no attribute signal."
    )
    return TaskResult("attribute_recognition", dataset_label, metrics, note, viz_items)


def task_region_caption(
    encoders: list,
    samples: list[VGSample],
    dataset_label: str,
    global_vocab: list[str],
    *,
    cache: FeatureCache,
    viz_examples: int = 4,
) -> TaskResult:
    """Within-image region ↔ human-phrase retrieval (VG region descriptions).

    Each image is its own ``n × n`` retrieval problem: its regions against its own
    phrases, GT on the diagonal. The negatives are the other regions of the same
    scene, so this measures whether region embeddings are localised and mutually
    discriminative — with no vocabulary and no cross-image false negatives.
    """
    metrics: dict[str, dict[str, float]] = {}
    preds: dict[str, dict] = {}

    for enc in encoders:
        emb = text_embedder(enc)
        meter = CaptionRetrievalMeter()
        preds[enc.name] = {}
        for s in samples:
            regions = s.caption_regions
            if len(regions) < 2:
                continue                      # retrieval over one candidate is vacuous
            tokens = cache.tokens(enc, s)
            txt = emb([r.text for r in regions])                    # (n, D)
            bags = [_box_bag(enc, r.box_xywh_norm) for r in regions]
            pad, mask, img_idx = indices_to_bags(bags, [0] * len(bags), enc.device)
            sem = enc.region_pool(tokens, pad, mask, img_idx)       # (n, D)
            logits = enc.score(sem, txt)                            # (n, n)
            meter.update(logits)
            top1 = logits.argmax(dim=-1).tolist()
            preds[enc.name][s.uid] = [
                (regions[i].text, regions[top1[i]].text, top1[i] == i)
                for i in range(len(regions))
            ]
        metrics[enc.name] = meter.compute()

    viz_items: list[VizItem] = []
    for s in [x for x in samples if len(x.caption_regions) >= 2][:viz_examples]:
        boxes = [r.box_xywh_norm for r in s.caption_regions]
        panel = viz.boxes_overlay(cache.image(s), [(boxes, "#ff7f0e", "described")],
                                  title=f"{len(boxes)} described region(s)")
        lines = []
        for enc in encoders:
            rec = preds.get(enc.name, {}).get(s.uid, [])
            txt = "<br>".join(
                f"&nbsp;&nbsp;“{gt}” → “{pred}”{' ✓' if ok else ' ✗'}" for gt, pred, ok in rec[:3]
            )
            lines.append(f"<b>{enc.name}</b>:<br>{txt}")
        viz_items.append(VizItem(title=f"image {s.image_id}", caption="<br>".join(lines),
                                 panels=[("described regions", panel)]))

    note = (
        "Within-image region↔phrase retrieval over VG's human region descriptions: "
        "each image's regions are matched against THAT image's own phrases, so the "
        "hard negatives are the other regions of the same scene and no vocabulary is "
        "needed. Duplicate phrases within an image are deduplicated at build time "
        "(they would be indistinguishable positives scored as each other's negatives). "
        "Compare caption_i2t_top1 against caption_chance (mean 1/n)."
    )
    return TaskResult("region_caption", dataset_label, metrics, note, viz_items)
