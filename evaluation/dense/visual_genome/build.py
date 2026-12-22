"""Build the frozen Visual Genome dev-val shard from the raw VG annotation files.

Run once (:func:`build_shard`); the eval loader then reads
only the shard (see ``schema.py`` for why). Everything random — the image subset
and the sampled hard negatives — is seeded and *written into the shard*, so the
questions are byte-identical across runs, machines and months.

The filtering, in order, and the reason for each (measured on VG_100K: 1 550 409
raw objects → 881 545 kept):

1. **Drop objects with no synset (20.8%) or several (0.3%).** No synset means no
   stable identity; several means VG's own annotators disagreed on the sense, so
   there is no single right answer to score.
2. **Drop boxes under ``min_area_frac`` of the image (22.1% at 0.5%).** VG's tail
   is full of specks a patch grid cannot resolve — at 16-px patches on a 384-px
   image, a 0.5% box is ~1.4 patches, already marginal.
3. **Drop objects outside the top-K synset vocabulary.** K=1000 covers 95.3% of
   what survives (1) and (2); the rest is a long tail of one-off senses.
4. **Deduplicate co-located same-synset boxes.** VG annotates the same object
   several times (``merged_object_ids``); two near-identical "tree" boxes are one
   question asked twice, and they would double-count in the metric.

Negative sampling (step 5) is the subtle one. VG is **not exhaustively
annotated**, so "not in the annotation" does not mean "not in the image" — this
is exactly why VG cannot give you SACo-Gold's *verified*-absent negatives, and
why a naive random negative is unsound: sample "dog" as a negative for an image
whose annotated "puppy" region is the GT, and a correct model is scored wrong.
We therefore exclude, for every synset **annotated** in the image, its whole
WordNet relative set (hypernyms up to the root, plus the full hyponym closure).
What remains is a concept that is neither annotated nor a generalisation/
specialisation of anything annotated — as close to "verified absent" as VG
allows, and the honest ceiling on what this probe can claim.

"Annotated" means every synset VG wrote down for the image — *including* the
objects the filters above dropped. The exclusion basis is deliberately NOT the
scored set: a 4×4-px "dog" box fails the area filter, but the dog is still in the
picture, so "dog" is not an absent concept for that image. Sampling it as a hard
negative would score a correct model wrong — the exact poisoning this exclusion
exists to prevent, sneaking back in through the filters (they drop 22.1% of
objects, so it is not a corner case). Ambiguous multi-synset objects are excluded
under *both* senses for the same reason: the thing is there, whichever sense it is.
"""

from __future__ import annotations

import json
import logging
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from evaluation.dense.visual_genome.schema import (
    ATTRIBUTE_FAMILIES,
    SHARD_VERSION,
    VG_TRAIN_FOLDER,
    VG_VAL_FOLDER,
    canonical_attribute,
)
from evaluation.hierarchy.open_vocab.wordnet_gt.wordnet import ensure_wordnet

logger = logging.getLogger(__name__)

_URL_FOLDER = re.compile(r"/(VG_100K_2|VG_100K)/")


# --------------------------------------------------------------------------- #
# WordNet relatives (the negative-sampling exclusion set)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=None)
def wordnet_relatives(synset_name: str) -> frozenset[str]:
    """All synsets that must NOT be a negative for a region of ``synset_name``.

    That is: the synset itself, every hypernym on every path to the root, and
    every hyponym in its transitive closure. "dog" is not a fair negative for a
    "puppy" region (a hypernym — literally true of it), nor is "puppy" for a
    "dog" region (a hyponym — plausibly true, and unannotated either way).

    Returns ``frozenset()`` for a name WordNet does not know (the caller has
    already dropped those objects, so this is belt-and-braces).
    """
    from nltk.corpus import wordnet as wn
    from nltk.corpus.reader.wordnet import WordNetError

    try:
        syn = wn.synset(synset_name)
    except (WordNetError, ValueError):
        return frozenset()
    out = {synset_name}
    for path in syn.hypernym_paths():
        out.update(s.name() for s in path)
    out.update(s.name() for s in syn.closure(lambda s: s.hyponyms()))
    return frozenset(out)


# --------------------------------------------------------------------------- #
# Raw-file readers (each returns only what the shard needs, then is freed)
# --------------------------------------------------------------------------- #

def read_image_index(image_data_path: Path) -> dict[int, dict[str, Any]]:
    """``image_data.json`` → ``{image_id: {folder, width, height}}``.

    The folder (``VG_100K`` vs ``VG_100K_2``) is only recoverable from the image
    URL — it is not a field. It is also the split guard, so it is not optional.
    """
    with open(image_data_path) as f:
        entries = json.load(f)
    index: dict[int, dict[str, Any]] = {}
    for e in entries:
        m = _URL_FOLDER.search(e.get("url") or "")
        if m is None:
            continue  # no URL → cannot place the file; excluded from both splits
        index[int(e["image_id"])] = {
            "folder": m.group(1),
            "width": int(e["width"]),
            "height": int(e["height"]),
        }
    return index


def _keep_object(obj: dict, img_w: int, img_h: int, min_area_frac: float) -> str | None:
    """Filter steps 1-2 → the object's synset, or ``None`` to drop it."""
    synsets = obj.get("synsets") or []
    if len(synsets) != 1:
        return None                                   # no synset, or an ambiguous sense
    if img_w <= 0 or img_h <= 0:
        return None
    if (obj["w"] * obj["h"]) / float(img_w * img_h) < min_area_frac:
        return None                                   # unresolvable by the patch grid
    return str(synsets[0])


def read_objects(
    objects_path: Path,
    image_index: dict[int, dict[str, Any]],
    *,
    folder: str,
    min_area_frac: float,
) -> tuple[dict[int, list[dict]], Counter, dict[str, Counter], dict[int, set[str]]]:
    """``objects.json`` → kept objects per image (filters 1-2), plus three indices.

    Returns ``(per_image, synset_counts, name_counts, annotated_synsets)``.

    The two counters are over the *kept* objects, so the top-K vocabulary and its
    prompt names are built from the same population the probe scores.
    ``name_counts[synset]`` is the surface-name distribution of that synset
    (``trouser.n.01`` → ``{"pants": 812, "trousers": 44, ...}``).

    ``annotated_synsets[image_id]`` is every synset VG wrote down for the image —
    **including the objects the filters dropped**, and both senses of an ambiguous
    one. It is the exclusion basis for the hard negatives, and it must not be
    confused with the kept set: a dropped speck is still a thing in the picture, so
    its concept is not *absent* and may not be offered as an absent negative (see
    the module docstring).
    """
    with open(objects_path) as f:
        records = json.load(f)

    per_image: dict[int, list[dict]] = {}
    synset_counts: Counter = Counter()
    name_counts: dict[str, Counter] = {}
    annotated_synsets: dict[int, set[str]] = {}
    for rec in records:
        iid = int(rec["image_id"])
        meta = image_index.get(iid)
        if meta is None or meta["folder"] != folder:
            continue
        w, h = meta["width"], meta["height"]
        kept: list[dict] = []
        annotated: set[str] = set()
        for obj in rec.get("objects", []):
            # Every synset VG names here counts as present, whatever the filters
            # then do with the object.
            annotated.update(str(s) for s in (obj.get("synsets") or []))
            syn = _keep_object(obj, w, h, min_area_frac)
            if syn is None:
                continue
            names = obj.get("names") or []
            surface = str(names[0]).strip().lower() if names else ""
            kept.append({
                "object_id": int(obj["object_id"]),
                "synset": syn,
                "surface": surface,
                "box_px": (float(obj["x"]), float(obj["y"]), float(obj["w"]), float(obj["h"])),
            })
            synset_counts[syn] += 1
            if surface:
                name_counts.setdefault(syn, Counter())[surface] += 1
        if kept:
            per_image[iid] = kept
            annotated_synsets[iid] = annotated
    return per_image, synset_counts, name_counts, annotated_synsets


def read_attributes(
    attributes_path: Path,
    image_index: dict[int, dict[str, Any]],
    *,
    folder: str,
) -> dict[int, dict[int, dict[str, str]]]:
    """``attributes.json`` → ``{image_id: {object_id: {family: attribute}}}``.

    Joined back onto ``objects.json`` by ``object_id`` — the two files carry
    slightly different boxes for the same object, and ``objects.json`` is the
    canonical geometry, so only the adjectives are taken from here.

    A family is kept only when the object has **exactly one** canonical member of
    it. A shirt annotated ``["red", "orange"]`` has no single right colour, so
    scoring "did red outrank orange" is meaningless — it is dropped, not guessed.
    """
    with open(attributes_path) as f:
        records = json.load(f)

    out: dict[int, dict[int, dict[str, str]]] = {}
    for rec in records:
        iid = int(rec["image_id"])
        meta = image_index.get(iid)
        if meta is None or meta["folder"] != folder:
            continue
        per_obj: dict[int, dict[str, str]] = {}
        for obj in rec.get("attributes", []):
            raw = obj.get("attributes") or []
            if not raw:
                continue
            by_family: dict[str, set[str]] = {}
            for a in raw:
                canon = canonical_attribute(str(a))
                if canon is None:
                    continue
                for fam, members in ATTRIBUTE_FAMILIES.items():
                    if canon in members:
                        by_family.setdefault(fam, set()).add(canon)
            single = {f: next(iter(v)) for f, v in by_family.items() if len(v) == 1}
            if single:
                per_obj[int(obj["object_id"])] = single
        if per_obj:
            out[iid] = per_obj
    return out


def _normalize_phrase(p: str) -> str:
    """Collapse a VG region phrase to its comparable form (dedup key + prompt)."""
    return re.sub(r"\s+", " ", str(p)).strip().lower()


def read_region_descriptions(
    regions_path: Path,
    image_index: dict[int, dict[str, Any]],
    *,
    folder: str,
    min_area_frac: float,
    max_per_image: int,
    seed: int,
) -> dict[int, list[dict]]:
    """``region_descriptions.json`` → ``{image_id: [{text, box_px}]}``.

    Two filters matter for the retrieval probe to be well-posed:

    - **Deduplicate identical phrases within an image.** VG repeats a phrase
      across overlapping regions; as within-image retrieval targets they would be
      indistinguishable positives scored as each other's negatives — a guaranteed
      loss for a correct model.
    - **Cap at ``max_per_image``** (seeded sample). VG gives ~50 regions per
      image; the cap bounds cost and, because it is fixed and frozen, keeps the
      chance level (1/n) identical across checkpoints.
    """
    with open(regions_path) as f:
        records = json.load(f)

    out: dict[int, list[dict]] = {}
    for rec in records:
        regions = rec.get("regions") or []
        if not regions:
            continue
        iid = int(regions[0]["image_id"])
        meta = image_index.get(iid)
        if meta is None or meta["folder"] != folder:
            continue
        w, h = meta["width"], meta["height"]
        seen: set[str] = set()
        kept: list[dict] = []
        for r in regions:
            text = _normalize_phrase(r.get("phrase", ""))
            if not text or text in seen:
                continue
            if w <= 0 or h <= 0 or (r["width"] * r["height"]) / float(w * h) < min_area_frac:
                continue
            seen.add(text)
            kept.append({
                "text": text,
                "box_px": (float(r["x"]), float(r["y"]), float(r["width"]), float(r["height"])),
            })
        if len(kept) > max_per_image:
            rng = random.Random(f"{seed}:{iid}")
            kept = sorted(rng.sample(kept, max_per_image), key=lambda d: d["text"])
        if kept:
            out[iid] = kept
    return out


# --------------------------------------------------------------------------- #
# Vocabulary + negatives
# --------------------------------------------------------------------------- #

def build_vocabulary(
    synset_counts: Counter, name_counts: dict[str, Counter], k: int,
) -> tuple[list[str], list[str]]:
    """Top-``k`` synsets → ``(synsets, prompt_names)``, index-aligned.

    The prompt name is the synset's **most frequent VG surface name**, not its
    WordNet lemma: annotators wrote "pants", so ``trouser.n.01`` is prompted as
    "pants". Identity comes from the synset (which is what collapses the
    man/guy/person synonyms into one class); only the language comes from the
    surface form.

    Two synsets can want the same surface name (``person.n.01`` and ``man.n.01``
    are both often written "man"). Names must be unique — otherwise the two share
    a candidate column and *both* get scored wrong — so a collision falls back to
    the loser's WordNet lemma, and if that also collides, to the bare synset name.
    """
    top = [s for s, _ in synset_counts.most_common(k)]

    from nltk.corpus import wordnet as wn

    synsets: list[str] = []
    names: list[str] = []
    used: set[str] = set()
    for syn in top:
        candidates = [n for n, _ in name_counts.get(syn, Counter()).most_common()]
        candidates.append(wn.synset(syn).lemmas()[0].name().replace("_", " "))
        candidates.append(syn)
        name = next((c for c in candidates if c and c not in used), syn)
        used.add(name)
        synsets.append(syn)
        names.append(name)
    return synsets, names


def sample_negatives(
    annotated: set[str], vocab_synsets: list[str], *, n: int, seed: int, image_id: int,
) -> list[str]:
    """Frozen hard negatives for one image: vocabulary synsets that are neither
    annotated nor WordNet relatives of anything annotated (see the module docstring).

    Args:
        annotated: EVERY synset VG names in this image — not just the ones that
            survived the filters and are scored. A dropped speck is still present,
            and a present concept is not a legal "absent" negative.
    """
    excluded: set[str] = set()
    for syn in annotated:
        excluded |= wordnet_relatives(syn)
    pool = [s for s in vocab_synsets if s not in excluded]
    if len(pool) <= n:
        return sorted(pool)
    rng = random.Random(f"{seed}:{image_id}")
    return sorted(rng.sample(pool, n))


def _dedup_objects(objs: list[dict], iou_thr: float) -> list[dict]:
    """Filter step 4: drop co-located same-synset boxes (VG's repeat annotations).

    Greedy, largest box first — keeping the largest of a duplicate group matches
    what ``merged_object_ids`` means (the merged annotation is the full extent).
    """
    def _iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    kept: list[dict] = []
    for obj in sorted(objs, key=lambda o: -o["box_px"][2] * o["box_px"][3]):
        if any(
            k["synset"] == obj["synset"] and _iou(k["box_px"], obj["box_px"]) >= iou_thr
            for k in kept
        ):
            continue
        kept.append(obj)
    return kept


# --------------------------------------------------------------------------- #
# The shard
# --------------------------------------------------------------------------- #

def build_shard(
    *,
    vg_root: Path,
    attributes_path: Path,
    regions_path: Path,
    folder: str = VG_VAL_FOLDER,
    num_images: int,
    vocab_k: int = 1000,
    min_area_frac: float = 0.005,
    n_negatives: int = 20,
    max_caption_regions: int = 16,
    dedup_iou: float = 0.7,
    seed: int = 0,
    exclude_image_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Parse the raw VG files and return the frozen dev-val shard (a JSON-able dict).

    Args:
        vg_root: ``<data>/visual_genome`` (holds ``annotations/`` + ``images/``).
        attributes_path: ``<data>/vg_attributes/attributes.json``.
        regions_path: ``<data>/vg_regions/region_descriptions.json``.
        folder: image folder to draw from — **must** be ``VG_100K``. ``VG_100K_2``
            is a training node for the qwen/OWL runs, so it is refused outright.
        num_images: images in the shard (``< 0`` = every eligible image).
        vocab_k: global synset vocabulary size (K=1000 covers 95.3% of kept objects).
        min_area_frac: minimum box area as a fraction of the image.
        n_negatives: frozen sampled negatives per image (20 matches SACo-Gold's
            ``max_negatives``, so the candidate-set sizes are comparable).
        max_caption_regions: cap on region descriptions per image.
        dedup_iou: IoU at which two same-synset boxes are one object.
        seed: subset + negative-sampling + caption-sampling determinism.
        exclude_image_ids: image_ids to drop from the eligible pool *before*
            sampling — pass the DEV shard's ids when building the test/report shard.
            Two shards drawn from the same eligible pool with different seeds are
            **not** disjoint (independent samples overlap by ~|a|·|b|/|eligible|; the
            500/1000 dev/test pair shared 11 images), and a "held-out" test shard
            that re-scores dev images hands the selected checkpoint an unearned edge.
            Excluding here makes disjointness a build guarantee, not luck.
    """
    if folder != VG_VAL_FOLDER:
        raise ValueError(
            f"VG dev-val must be built from {VG_VAL_FOLDER!r}, got {folder!r}. "
            f"{VG_TRAIN_FOLDER!r} is a *training* node "
            "(Visual Genome training uses it) — validating there would leak train into val."
        )
    ensure_wordnet()

    ann = Path(vg_root) / "annotations"
    image_index = read_image_index(ann / "image_data.json")
    logger.info("image_data: %d images indexed", len(image_index))

    objects, synset_counts, name_counts, annotated_synsets = read_objects(
        ann / "objects.json", image_index, folder=folder, min_area_frac=min_area_frac,
    )
    logger.info(
        "objects: %d %s images with >=1 kept object, %d distinct synsets",
        len(objects), folder, len(synset_counts),
    )

    vocab_synsets, vocab_names = build_vocabulary(synset_counts, name_counts, vocab_k)
    in_vocab = set(vocab_synsets)

    attributes = read_attributes(Path(attributes_path), image_index, folder=folder)
    captions = read_region_descriptions(
        Path(regions_path), image_index, folder=folder, min_area_frac=min_area_frac,
        max_per_image=max_caption_regions, seed=seed,
    )
    logger.info(
        "attributes: %d images; region descriptions: %d images",
        len(attributes), len(captions),
    )

    # Eligible = has >=1 in-vocabulary object after dedup. (Caption/attribute
    # probes tolerate an image contributing nothing; the naming probe is the
    # primary, so it defines eligibility.)
    eligible = sorted(
        iid for iid, objs in objects.items()
        if any(o["synset"] in in_vocab for o in objs)
    )
    # Disjointness guard: drop any image reserved for another shard (the dev
    # shard's ids when building the test shard) BEFORE sampling, so two shards
    # from the same pool cannot silently overlap — see `exclude_image_ids`.
    reserved = {int(i) for i in (exclude_image_ids or ())}
    if reserved:
        before = len(eligible)
        eligible = [iid for iid in eligible if iid not in reserved]
        logger.info(
            "excluded %d reserved image_ids → eligible %d → %d (disjoint from the "
            "reserved shard)", len(reserved), before, len(eligible),
        )
    if num_images is not None and 0 <= num_images < len(eligible):
        rng = random.Random(seed)
        chosen = sorted(rng.sample(eligible, num_images))
    else:
        chosen = eligible

    images: list[dict[str, Any]] = []
    for iid in chosen:
        meta = image_index[iid]
        w, h = meta["width"], meta["height"]
        objs = _dedup_objects(
            [o for o in objects[iid] if o["synset"] in in_vocab], dedup_iou,
        )
        if not objs:
            continue
        attrs_here = attributes.get(iid, {})
        present = {o["synset"] for o in objs}
        # Per-region unfair distractors: the image's OTHER present concepts that are
        # WordNet relatives of this region's own synset. VG annotates "man" and
        # "person" in one picture; since a man IS a person, offering "person" as a
        # distractor for the man region asks an unanswerable question. Excluding the
        # sampled negatives' relatives (below) does not cover this — these are
        # co-present positives, and they hit 8.8% of regions / 30% of images.
        out_objs = []
        for o in objs:
            x, y, bw, bh = o["box_px"]
            rel = wordnet_relatives(o["synset"])
            excluded = sorted(
                p for p in present if p != o["synset"] and p in rel
            )
            out_objs.append({
                "synset": o["synset"],
                "surface": o["surface"],
                "box": [x / w, y / h, bw / w, bh / h],
                "attributes": attrs_here.get(o["object_id"], {}),
                "excluded": excluded,   # synsets; the loader maps them to prompt names
            })
        # Negatives are excluded against everything VG ANNOTATES here, not just the
        # scored (kept, in-vocab, deduped) set: a dog dropped for being a 4-px speck
        # is still a dog in the picture, and offering "dog" as an absent negative for
        # that image would score a correct model wrong. ``present`` (scored) drives
        # the per-region exclusion above; ``annotated`` (all) drives the negatives.
        annotated = annotated_synsets.get(iid, set()) | present
        negatives = sample_negatives(
            annotated, vocab_synsets, n=n_negatives, seed=seed, image_id=iid,
        )
        out_caps = [
            {"text": c["text"],
             "box": [c["box_px"][0] / w, c["box_px"][1] / h,
                     c["box_px"][2] / w, c["box_px"][3] / h]}
            for c in captions.get(iid, [])
        ]
        images.append({
            "image_id": iid,
            "file": f"{folder}/{iid}.jpg",
            "width": w,
            "height": h,
            "objects": out_objs,
            "negatives": negatives,
            "captions": out_caps,
        })

    shard = {
        "schema_version": SHARD_VERSION,
        "meta": {
            "folder": folder,
            "num_images": len(images),
            "vocab_k": vocab_k,
            "min_area_frac": min_area_frac,
            "n_negatives": n_negatives,
            "max_caption_regions": max_caption_regions,
            "dedup_iou": dedup_iou,
            "seed": seed,
            # How many image_ids were reserved for another shard and dropped from
            # the eligible pool (0 for the dev shard; the dev-shard size for a
            # test shard built with exclude_shard). Records that this shard is
            # disjoint-by-construction, not by chance.
            "n_excluded": len(reserved),
            "n_objects": sum(len(i["objects"]) for i in images),
            "n_attributed_objects": sum(
                sum(1 for o in i["objects"] if o["attributes"]) for i in images
            ),
            "n_caption_regions": sum(len(i["captions"]) for i in images),
            # Regions with >=1 co-present WordNet relative masked out of their
            # candidate row (see the per-region exclusion above).
            "n_masked_objects": sum(
                sum(1 for o in i["objects"] if o["excluded"]) for i in images
            ),
        },
        "vocab": [{"synset": s, "name": n} for s, n in zip(vocab_synsets, vocab_names)],
        "images": images,
    }
    m = shard["meta"]
    logger.info(
        "shard: %d images | %d objects (%d with a masked co-present relative) | "
        "%d attributed | %d caption regions",
        len(images), m["n_objects"], m["n_masked_objects"],
        m["n_attributed_objects"], m["n_caption_regions"],
    )
    return shard
