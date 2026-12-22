"""Benchmark-sample loaders for the referring-expression datasets.

Normalises RefCOCO / RefCOCO+ / RefCOCOg and PhraseCut into one
:class:`RefExpSample` shape the two refexp task runners consume. The shape is
deliberately duck-compatible with ``evaluation.dense.samples.EvalSample`` where
the shared machinery needs it (``image_id`` / ``image_path`` / ``load_image`` /
``width`` / ``height``), so :class:`evaluation.dense.cache.FeatureCache` works
unchanged; the referring-expression-specific structure (per-image expressions +
candidate regions) lives in its own fields.

Coordinate conventions match the package (``evaluation/dense/samples.py``):
boxes are ``xywh`` normalised to ``[0, 1]`` by the original image size; masks
are boolean ``(H, W)`` in the original image frame.

Loaded per dataset entry:

- ``refcoco / refcoco+ / refcocog`` — expressions grouped per image; GT
  candidates = ALL annotated object boxes of the image (``instances.json``,
  crowd anns included — they are never referents but are part of the annotated
  box pool); MAttNet proposals attached when the ReCLIP dets file is on disk
  (``det_boxes_xywh_norm=None`` otherwise → the REC runner fails fast if the
  ``mattnet`` candidate source is requested).
- ``phrasecut`` — one expression per task (phrase); candidates = the image's
  task regions (each task's union mask / box hull) — the MaskInversion
  candidate-set convention of ranking the image's annotated regions.

Subsampling is the package's deterministic shuffle-truncate
(``samples._take``) at *image* level — never a head slice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from evaluation.dense.refexp import phrasecut_parser, refer_parser
from evaluation.dense.samples import _take, decode_segmentation


@dataclass
class CandidateRegion:
    """One candidate region of an image (GT object box / PhraseCut task region)."""

    region_id: int | str                                # ann_id (REC) / task_id (PhraseCut)
    box_xywh_norm: tuple[float, float, float, float]    # normalised xywh in [0, 1]
    mask: np.ndarray | None = None                      # bool (H, W), original frame


@dataclass
class RefExpression:
    """One reference: its sentences and the candidate region(s) it refers to."""

    ref_id: int | str
    sentences: list[str]
    gt_region_ids: tuple                                # ids into the sample's gt_candidates


@dataclass
class RefExpSample:
    """One image with its referring expressions and candidate regions."""

    image_id: int | str
    image_path: str
    width: int
    height: int
    expressions: list[RefExpression]
    gt_candidates: list[CandidateRegion]
    # MAttNet detection proposals (normalised xywh); None = dets file not on disk.
    det_boxes_xywh_norm: list[tuple[float, float, float, float]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    @property
    def uid(self) -> str:
        """Cache identity (matches ``EvalSample.uid``): the image file. Same file
        => same pixels/tokens, so repeat encoder calls for the same image within
        a benchmark's FeatureCache are served from cache."""
        return str(self.image_path)

    @property
    def instances(self) -> list[CandidateRegion]:
        """Duck-compat with ``EvalSample`` consumers that only count GT geometry
        (the runner's per-benchmark log line does ``len(s.instances)``)."""
        return self.gt_candidates

    def candidate_by_id(self, region_id) -> CandidateRegion:
        for c in self.gt_candidates:
            if c.region_id == region_id:
                return c
        raise KeyError(f"image {self.image_id!r}: no candidate region {region_id!r}")


# --------------------------------------------------------------------------- #
# RefCOCO / RefCOCO+ / RefCOCOg
# --------------------------------------------------------------------------- #

def load_refexp_dataset(
    root: Path,
    coco_root: Path,
    variant: str,
    split: str,
    *,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = False,
) -> tuple[list[RefExpSample], list[str]]:
    """Load one RefCOCO-family split grouped per image.

    Args:
        root: ``<cfg.path.data>/RefCOCO`` (holds ``refcoco/ refcoco+/ refcocog/``
            and, optionally, ``reclip_data/`` with the MAttNet dets).
        coco_root: ``<cfg.path.data>/COCO`` (2017-layout images).
        variant: ``refcoco`` | ``refcoco+`` | ``refcocog``.
        split: ``val``/``testA``/``testB`` (unc) or ``val``/``test`` (RefCOCOg, UMD).
        limit / seed: deterministic image-level subset (``< 0`` = all).
        load_masks: decode candidate polygon masks (needed by ``refexp_mask_cls``).

    Returns:
        ``(samples, [])`` — the second element mirrors the ``(samples, vocab)``
        loader contract; refexp tasks build per-image candidate sets, so there
        is no dataset-global vocabulary.
    """
    dataset_dir = root / variant
    refs = refer_parser.refs_of_split(
        refer_parser.load_refs(dataset_dir, variant), split, variant
    )
    inst = refer_parser.load_instances(dataset_dir)

    dets_path = root / "reclip_data" / f"{variant}_dets_dict.json"
    dets = refer_parser.load_reclip_dets(dets_path) if dets_path.is_file() else None

    refs_by_image: dict[int, list[dict]] = {}
    for r in refs:
        refs_by_image.setdefault(r["image_id"], []).append(r)

    chosen = _take(sorted(refs_by_image), limit, seed)
    samples: list[RefExpSample] = []
    for image_id in chosen:
        entry = inst["images_by_id"][image_id]
        w, h = int(entry["width"]), int(entry["height"])
        candidates: list[CandidateRegion] = []
        for ann in inst["anns_by_image"][image_id]:
            x, y, bw, bh = ann["bbox"]  # pixel xywh
            mask = decode_segmentation(ann.get("segmentation"), h, w) if load_masks else None
            candidates.append(
                CandidateRegion(
                    region_id=ann["id"],
                    box_xywh_norm=(x / w, y / h, bw / w, bh / h),
                    mask=mask,
                )
            )
        expressions = [
            RefExpression(
                ref_id=r["ref_id"],
                sentences=[s["sent"] for s in r["sentences"]],
                gt_region_ids=(r["ann_id"],),
            )
            for r in refs_by_image[image_id]
        ]
        det_boxes = None
        if dets is not None:
            det_boxes = [
                (x / w, y / h, bw / w, bh / h) for (x, y, bw, bh) in dets.get(image_id, [])
            ]
        samples.append(
            RefExpSample(
                # Namespaced id: raw VG ids overlap raw COCO ids, so keep ids
                # unique across all benchmarks of a run (image_path, not
                # image_id, is the cache-identity key — see RefExpSample.uid).
                image_id=f"coco/{image_id}",
                image_path=str(refer_parser.resolve_coco_image_path(image_id, coco_root)),
                width=w,
                height=h,
                expressions=expressions,
                gt_candidates=candidates,
                det_boxes_xywh_norm=det_boxes,
                meta={"variant": variant, "split": split},
            )
        )
    return samples, []


# --------------------------------------------------------------------------- #
# PhraseCut
# --------------------------------------------------------------------------- #

def load_phrasecut_dataset(
    root: Path,
    vg_images_root: Path,
    split: str,
    *,
    limit: int = 10,
    seed: int = 0,
    load_masks: bool = True,
) -> tuple[list[RefExpSample], list[str]]:
    """Load one PhraseCut split grouped per image (one candidate per task).

    Each task (phrase-region pair) contributes one expression *and* one
    candidate region; a phrase's GT candidate is its own region and the
    distractors are the image's other task regions.

    Args:
        root: ``<cfg.path.data>/PhraseCut``.
        vg_images_root: ``<cfg.path.data>/visual_genome/images``.
        split: ``val`` | ``test`` (``train``/``miniv`` not downloaded).
        limit / seed: deterministic image-level subset (``< 0`` = all).
        load_masks: rasterize task polygons (needed by ``refexp_mask_cls``).
    """
    tasks = phrasecut_parser.load_phrasecut_tasks(root, split)
    info = phrasecut_parser.load_image_info(root)

    by_image: dict[int, list[dict]] = {}
    for t in tasks:
        by_image.setdefault(int(t["image_id"]), []).append(t)

    chosen = _take(sorted(by_image), limit, seed)
    samples: list[RefExpSample] = []
    for image_id in chosen:
        entry = info[image_id]
        w, h = int(entry["width"]), int(entry["height"])
        candidates: list[CandidateRegion] = []
        expressions: list[RefExpression] = []
        for t in by_image[image_id]:
            x, y, bw, bh = phrasecut_parser.union_box_xywh(t["instance_boxes"])
            mask = (
                phrasecut_parser.rasterize_task_polygons(t["Polygons"], h, w)
                if load_masks
                else None
            )
            candidates.append(
                CandidateRegion(
                    region_id=t["task_id"],
                    box_xywh_norm=(x / w, y / h, bw / w, bh / h),
                    mask=mask,
                )
            )
            expressions.append(
                RefExpression(
                    ref_id=t["task_id"],
                    sentences=[t["phrase"]],
                    gt_region_ids=(t["task_id"],),
                )
            )
        samples.append(
            RefExpSample(
                # Namespaced id — see the RefCOCO loader note (VG ids overlap COCO ids).
                image_id=f"vg/{image_id}",
                image_path=str(phrasecut_parser.resolve_vg_image_path(image_id, vg_images_root)),
                width=w,
                height=h,
                expressions=expressions,
                gt_candidates=candidates,
                meta={"variant": "phrasecut", "split": split},
            )
        )
    return samples, []


# --------------------------------------------------------------------------- #
# Benchmark-entry adapter (plugged into samples._BENCH_LOADERS)
# --------------------------------------------------------------------------- #

def load_refexp_benchmark(
    bench, data_root: Path, *, limit: int, seed: int, load_masks: bool,
) -> tuple[list[RefExpSample], list[str]]:
    """One dispatch for all four refexp dataset keys (mirrors ``_BENCH_LOADERS``)."""
    name = str(bench["dataset"])
    split = str(bench["split"])
    if name == "phrasecut":
        return load_phrasecut_dataset(
            data_root / "PhraseCut", data_root / "visual_genome" / "images", split,
            limit=limit, seed=seed, load_masks=load_masks,
        )
    return load_refexp_dataset(
        data_root / "RefCOCO", data_root / "COCO", name, split,
        limit=limit, seed=seed, load_masks=load_masks,
    )
