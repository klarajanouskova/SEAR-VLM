"""Protocol A — open-vocabulary segmentation via region tokens (the method).

Pipeline (TextRegion's harness with our region-token computation swapped in):
SAM2.1 automatic mask generation → mask-conditioned region embedding (ONE
backbone forward per image, MAP head per region via ``Encoder.region_pool``)
→ classify each region against the dataset vocabulary → paste class scores
onto region pixels (TextRegion's soft-sum + softmax) → standard mIoU.

Parity with TextRegion (repo ``avaxiao/TextRegion`` @ ``e392cd2``):

- SAM2.1-hiera-large, grid AMG with their generator settings (see
  :class:`AmgParams`; ``points_per_side`` 16, 36 for Cityscapes) — pinned in
  the eval config because these hyperparameters dominate Protocol A variance.
- Pasting: ``seg_logits = Σ_r score_r ⊗ mask_r`` → ``softmax(× region_logit_
  scale=50)`` → argmax; background benchmarks reassign pixels below
  ``prob_thd`` to background (COCO-Object 0.5 / VOC-21 0.4).
- Their *multi-resolution feature* trick and *global-patch filtering* are
  implemented but **default OFF** (config flags): our region head is trained
  for mask pooling, so it should not need the attention-sink filter — showing
  that is a deliberate side-result, and single-forward keeps the "one backbone
  pass per image" story clean.

Stated divergences: single template ("This is a photo of {}.") instead of the
80-template OpenAI ensemble; SAM runs on the original image (not the
mmseg-resized one); regions are pooled through hard patch bags (our trained
MAP-head interface) instead of their soft-mask key-mean attention; region
scores are cosine similarities (their convention) rather than the calibrated
scaler. The ``conditioning: [mask, box]`` fan-out adds the box-conditioned row
(bbox of each SAM mask) for the mask-vs-box ablation.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.geometry import indices_to_bags
from evaluation.dense.ovseg.data import SegSample
from evaluation.dense.ovseg.miou import (
    IGNORE,
    ConfusionAccumulator,
    mask_to_grid_indices,
    paste_region_scores,
)
from evaluation.dense.predictions_sink import seg_confusion_record
from evaluation.dense.ovseg.vocab import (
    collapse_queries_to_classes,
    encode_queries,
    load_vocab,
)
from evaluation.dense.results import TaskResult, VizItem

logger = logging.getLogger(__name__)


# =========================================================================== #
# SAM2.1 automatic mask generation (grid prompts, transformers port) + cache
# =========================================================================== #

@dataclass(frozen=True)
class AmgParams:
    """Pinned AMG hyperparameters (defaults = TextRegion's generator)."""

    model_id: str = "facebook/sam2.1-hiera-large"
    points_per_side: int = 16
    points_per_batch: int = 256
    pred_iou_thresh: float = 0.6
    stability_score_thresh: float = 0.6
    stability_score_offset: float = 1.0
    mask_threshold: float = 0.0
    box_nms_thresh: float = 0.9
    fuse_mask: bool = True
    fuse_mask_threshold: float = 0.8
    multimask_output: bool = True

    def cache_key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return f"{self.model_id.split('/')[-1]}-{hashlib.sha1(blob).hexdigest()[:10]}"


@dataclass
class Proposal:
    mask: np.ndarray          # bool (H, W), original image frame
    pred_iou: float
    stability: float

    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        ys, xs = np.nonzero(self.mask)
        return float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1


def _mask_iou_matrix(masks: torch.Tensor) -> torch.Tensor:
    """(N, N) pairwise mask IoU for a bool tensor (N, H, W)."""
    flat = masks.flatten(1).float()
    inter = flat @ flat.T
    area = flat.sum(dim=1)
    union = area[:, None] + area[None, :] - inter
    return inter / union.clamp(min=1)


def _fuse_masks(
    masks: torch.Tensor, scores: torch.Tensor, thr: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy union-merge of masks with pairwise IoU > ``thr``, best score
    first — TextRegion's ``fuse_overlap_masks`` dedup-by-fusion step.

    Returns ``(fused_masks, seed_idx)`` — each fused mask keeps its seed
    (highest-scoring group member) index so quality scores stay aligned.
    """
    order = torch.argsort(scores, descending=True)
    iou = _mask_iou_matrix(masks)
    taken = torch.zeros(len(masks), dtype=torch.bool)
    fused: list[torch.Tensor] = []
    seeds: list[int] = []
    for i in order.tolist():
        if taken[i]:
            continue
        group = ((iou[i] > thr) & ~taken).nonzero(as_tuple=True)[0]
        taken[group] = True
        fused.append(masks[group].any(dim=0))
        seeds.append(i)
    return torch.stack(fused), torch.tensor(seeds, dtype=torch.long)


def _bbox_iou_xyxy(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def fuse_contained_proposals(
    proposals: list[Proposal], threshold: float, *, bbox_iou_gate: float = 0.2,
) -> list[Proposal]:
    """Released TextRegion-style greedy union using smaller-mask containment.

    The paper-protocol counterpart of :func:`_fuse_masks` (which implements the
    paper's mask-IoU wording): the released code instead uses a strict bbox-IoU
    ``> 0.2`` candidate gate before testing mask containment.
    Groups are seeded in descending SAM predicted-IoU order and retain the
    seed's quality values, matching the proposal cache's score semantics.
    """
    if len(proposals) < 2:
        return proposals
    order = sorted(range(len(proposals)), key=lambda i: proposals[i].pred_iou, reverse=True)
    # bbox_xyxy() and mask.sum() each scan the whole mask, so they are hoisted
    # out of the O(N^2) pair loop below: computing them per pair made the cheap
    # bbox gate cost as much as the containment test it exists to skip.
    boxes = [proposal.bbox_xyxy() for proposal in proposals]
    areas = [int(proposal.mask.sum()) for proposal in proposals]
    used: set[int] = set()
    fused: list[Proposal] = []
    for seed in order:
        if seed in used:
            continue
        group = [seed]
        used.add(seed)
        seed_mask = proposals[seed].mask
        for other in order:
            if (other in used or
                    _bbox_iou_xyxy(boxes[seed], boxes[other]) <= bbox_iou_gate):
                continue
            inter = int(np.logical_and(seed_mask, proposals[other].mask).sum())
            containment = inter / max(1, min(areas[seed], areas[other]))
            if containment > threshold:
                group.append(other)
                used.add(other)
        merged = np.logical_or.reduce([proposals[index].mask for index in group])
        fused.append(Proposal(
            mask=merged, pred_iou=proposals[seed].pred_iou,
            stability=proposals[seed].stability,
        ))
    return fused


def resize_keep_ratio(image: Image.Image, short_side: int, max_long_side: int) -> Image.Image:
    """mmcv ``imrescale`` geometry for a ``(max_long, short)`` scale tuple."""
    width, height = image.size
    scale = min(short_side / min(width, height), max_long_side / max(width, height))
    size = (int(width * scale + 0.5), int(height * scale + 0.5))
    return image.resize(size, Image.Resampling.BILINEAR)


class SamProposalGenerator:
    """Lazy SAM2 AMG: model built on first use; proposals cached per image.

    Cache layout: ``<cache_root>/<model>-<param-hash>/<image id>.npz`` with
    compressed-RLE masks + quality scores, so repeated runs (and the mask-vs-
    box conditioning ablation) never re-run SAM.
    """

    def __init__(self, params: AmgParams, device: torch.device, cache_root: Path):
        self.params = params
        self.device = device
        self.cache_dir = Path(cache_root) / params.cache_key()
        self._model = None
        self._processor = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        logger.info("Loading SAM2 %s on %s …", self.params.model_id, self.device)
        self._model = Sam2Model.from_pretrained(self.params.model_id).to(self.device).eval()
        self._processor = Sam2Processor.from_pretrained(self.params.model_id)

    def _process(self, image: Image.Image, points, labels):
        """Processor call without ``return_tensors`` (TF 5.0 + hub 1.2.4 break
        it — see project notes), then explicit tensor conversion."""
        enc = self._processor(images=image, input_points=points, input_labels=labels)
        return enc.convert_to_tensors("pt")

    @torch.no_grad()
    def _generate(self, image: Image.Image) -> list[Proposal]:
        self._ensure_model()
        p = self.params
        w, h = image.size
        n = p.points_per_side
        # Point grid at cell centres in the original frame (processor rescales).
        xs = (np.arange(n) + 0.5) / n * w
        ys = (np.arange(n) + 0.5) / n * h
        grid = [[float(x), float(y)] for y in ys for x in xs]
        inputs = self._process(image, [[[pt] for pt in grid]], [[[1]] * len(grid)])
        pixel_values = inputs["pixel_values"].to(self.device)
        all_points = inputs["input_points"].to(self.device)
        all_labels = inputs["input_labels"].to(self.device)
        embeddings = self._model.get_image_embeddings(pixel_values)

        logits_chunks, iou_chunks = [], []
        for i in range(0, all_points.shape[1], p.points_per_batch):
            out = self._model(
                image_embeddings=embeddings,
                input_points=all_points[:, i : i + p.points_per_batch],
                input_labels=all_labels[:, i : i + p.points_per_batch],
                multimask_output=p.multimask_output,
            )
            logits_chunks.append(out.pred_masks[0].flatten(0, 1).cpu())  # (b·3, h', w')
            iou_chunks.append(out.iou_scores[0].flatten().cpu())
        logits = torch.cat(logits_chunks)
        iou = torch.cat(iou_chunks)

        # Stability score on the low-res logits (SAM AMG definition).
        t, off = p.mask_threshold, p.stability_score_offset
        hi = (logits > (t + off)).flatten(1).sum(dim=1).float()
        lo = (logits > (t - off)).flatten(1).sum(dim=1).float()
        stability = hi / lo.clamp(min=1)

        keep = (iou > p.pred_iou_thresh) & (stability > p.stability_score_thresh)
        keep &= (logits > t).flatten(1).any(dim=1)
        logits, iou, stability = logits[keep], iou[keep], stability[keep]
        if len(logits) == 0:
            return []

        masks = F.interpolate(logits[:, None], size=(h, w), mode="bilinear",
                              align_corners=False)[:, 0] > t
        nonempty = masks.flatten(1).any(dim=1)
        masks, iou, stability = masks[nonempty], iou[nonempty], stability[nonempty]
        if len(masks) == 0:
            return []

        from torchvision.ops import masks_to_boxes, nms

        boxes = masks_to_boxes(masks)
        keep_idx = nms(boxes.float(), iou.float(), p.box_nms_thresh)
        masks, iou, stability = masks[keep_idx], iou[keep_idx], stability[keep_idx]

        if p.fuse_mask and len(masks) > 1:
            masks, seeds = _fuse_masks(masks, iou, p.fuse_mask_threshold)
            iou, stability = iou[seeds], stability[seeds]

        return [
            Proposal(mask=m.numpy().astype(bool), pred_iou=float(i), stability=float(s))
            for m, i, s in zip(masks, iou, stability)
        ]

    def proposals(self, image_id: str, image: Image.Image) -> list[Proposal]:
        path = self.cache_dir / f"{image_id.replace('/', '__')}.npz"
        if path.is_file():
            return _load_proposals(path)
        props = self._generate(image)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _save_proposals(path, props)
        return props


def _save_proposals(path: Path, props: list[Proposal]) -> None:
    rles = [coco_mask.encode(np.asfortranarray(p.mask.astype(np.uint8))) for p in props]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        counts=np.array([r["counts"] for r in rles], dtype=object),
        height=np.array([r["size"][0] for r in rles], dtype=np.int64),
        width=np.array([r["size"][1] for r in rles], dtype=np.int64),
        pred_iou=np.array([p.pred_iou for p in props]),
        stability=np.array([p.stability for p in props]),
    )
    tmp.replace(path)  # readers never see a partial file


def _load_proposals(path: Path) -> list[Proposal]:
    z = np.load(path, allow_pickle=True)
    return [
        Proposal(
            mask=coco_mask.decode({"size": [int(h), int(w)], "counts": c}).astype(bool),
            pred_iou=float(i), stability=float(s),
        )
        for c, h, w, i, s in zip(z["counts"], z["height"], z["width"],
                                 z["pred_iou"], z["stability"])
    ]


# =========================================================================== #
# Optional TextRegion tricks (config flags, DEFAULT OFF)
# =========================================================================== #

def _multi_resolution_tokens(enc, s: SegSample, cache: FeatureCache) -> tuple[torch.Tensor, int, int]:
    """TextRegion's multi-resolution feature grid → ``((1, P', D), gh, gw)``.

    The image is tiled into ``max(dim // input_size, 1)`` crops per axis; each
    crop gets its own warped forward, stitched into a ``(ch·g, cw·g)`` patch
    grid, blended with the upsampled global-view features as
    ``0.5 · global + crop`` (their exact asymmetric blend).
    """
    g = enc.grid_size
    img = cache.image(s)
    w, h = img.size
    size = enc.image_size
    ch, cw = max(h // size, 1), max(w // size, 1)
    if ch == 1 and cw == 1:
        return cache.tokens(enc, s), g, g
    tf = cache.transform(enc)
    global_tokens = cache.tokens(enc, s)[0].reshape(g, g, -1)          # (g, g, D)
    gh, gw = ch * g, cw * g
    grid = F.interpolate(global_tokens.permute(2, 0, 1)[None], size=(gh, gw),
                         mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    grid = 0.5 * grid
    crop_h, crop_w = int(np.ceil(h / ch)), int(np.ceil(w / cw))
    for yi in range(ch):
        for xi in range(cw):
            y2, x2 = min((yi + 1) * crop_h, h), min((xi + 1) * crop_w, w)
            y1, x1 = max(y2 - crop_h, 0), max(x2 - crop_w, 0)
            pv = tf(img.crop((x1, y1, x2, y2))).unsqueeze(0).to(enc.device)
            crop_tokens = enc.patch_tokens(pv)[0].reshape(g, g, -1)
            grid[yi * g : (yi + 1) * g, xi * g : (xi + 1) * g] += crop_tokens
    return grid.reshape(1, gh * gw, -1), gh, gw


def _global_patch_filter(
    tokens: torch.Tensor, bags: list[list[int]], threshold: float
) -> list[list[int]]:
    """TextRegion's global-patch (attention-sink) filter on hard patch bags.

    Per patch: mean similarity to the regions it belongs to minus mean
    similarity to the regions it does not; patches below ``threshold`` are
    removed from EVERY bag (they behave like global/sink tokens, not local
    evidence). Regions whose bag empties are dropped by the caller.
    """
    n_patches = tokens.shape[1]
    feats = F.normalize(tokens[0].float(), dim=-1)                    # (P, D)
    sim = feats @ feats.T                                             # (P, P)
    m = torch.zeros(len(bags), n_patches, device=tokens.device)
    for r, bag in enumerate(bags):
        m[r, bag] = 1.0
    patch2region = (sim @ m.T) / m.sum(dim=1).clamp(min=1)            # (P, R)
    blong = (patch2region * m.T).sum(dim=1) / m.sum(dim=0).clamp(min=1)
    outside = (patch2region * (1 - m.T)).sum(dim=1) / (1 - m).sum(dim=0).clamp(min=1)
    bad = ((blong - outside) < threshold).nonzero(as_tuple=True)[0].tolist()
    bad_set = set(bad)
    return [[i for i in bag if i not in bad_set] for bag in bags]


# =========================================================================== #
# The task runner
# =========================================================================== #

def _proposal_bags(
    props: list[Proposal], gh: int, gw: int, *, conditioning: str, mask_threshold: float
) -> tuple[list[list[int]], list[Proposal]]:
    """Patch bags for the kept proposals (empty-at-grid-resolution → dropped,
    mirroring TextRegion's ``keep_masks``)."""
    h, w = props[0].mask.shape
    bags, kept = [], []
    for pr in props:
        if conditioning == "mask":
            bag = mask_to_grid_indices(pr.mask, gh, gw, mask_threshold)
        elif conditioning == "box":
            x1, y1, x2, y2 = pr.bbox_xyxy()
            box = np.zeros((h, w), dtype=bool)
            box[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))] = True
            bag = mask_to_grid_indices(box, gh, gw, mask_threshold)
        else:
            raise ValueError(f"unknown conditioning {conditioning!r} (mask|box)")
        if bag:
            bags.append(bag)
            kept.append(pr)
    return bags, kept


def task_ovseg_regions(
    encoders: list,
    samples: list[SegSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    sam: dict,
    sam_cache_root: Path,
    device: torch.device,
    conditioning: str = "mask",
    mask_threshold: float = 0.0,
    region_logit_scale: float = 50.0,
    prob_thd: float = 0.0,
    multi_resolution: bool = False,
    global_patch_filter: bool = False,
    global_patch_threshold: float = 0.07,
    viz_examples: int = 4,
    open_predictions=None,
) -> TaskResult:
    """Six-benchmark open-vocab segmentation via region tokens (one variant =
    one conditioning mode; the runner fans out over ``conditioning``).

    ``open_predictions`` is :meth:`evaluation.dense.runner._TaskCtx.open_predictions`
    (or ``None`` — then nothing is recorded). Each image contributes its sparse
    confusion rows, which sum back to ``accum.cm`` exactly, so mIoU/mAcc/aAcc
    recompute bit-exact on any image subset offline.
    """
    vocab = load_vocab(samples[0].benchmark)
    params = AmgParams(**dict(sam))
    generator = SamProposalGenerator(params, device, Path(sam_cache_root))
    metrics: dict[str, dict[str, float]] = {}
    viz_store: dict[str, list] = {}
    # One cell per encoder; `conditioning` is this call's variant (the runner
    # calls us once per mode), matching the TaskResult variant below.
    rec_lists: dict[str, list | None] = {}
    if open_predictions is not None:
        for enc in encoders:
            rec_lists[enc.name] = open_predictions(
                "ovseg_regions", enc.name, variant=str(conditioning),
                kind="seg_confusion", vocab=list(vocab.class_names),
            )

    for enc in encoders:
        emb = text_embedder(enc)
        txt = F.normalize(encode_queries(enc, vocab, emb).float(), dim=-1)  # (Q, D)
        accum = ConfusionAccumulator(vocab.num_classes)
        n_props, n_dropped = 0, 0
        viz_store[enc.name] = []
        recs = rec_lists.get(enc.name)
        for i, s in enumerate(samples):
            lbl = s.label_map()
            props = generator.proposals(s.image_id, cache.image(s))
            if multi_resolution:
                tokens, gh, gw = _multi_resolution_tokens(enc, s, cache)
            else:
                tokens, gh, gw = cache.tokens(enc, s), enc.grid_size, enc.grid_size
            if props:
                bags, kept = _proposal_bags(
                    props, gh, gw, conditioning=conditioning, mask_threshold=mask_threshold)
            else:
                bags, kept = [], []
            if global_patch_filter and bags:
                bags = _global_patch_filter(tokens, bags, global_patch_threshold)
                kept = [p for p, b in zip(kept, bags) if b]
                bags = [b for b in bags if b]
            n_props += len(props)
            n_dropped += len(props) - len(kept)
            if bags:
                pad, mask, img_idx = indices_to_bags(bags, [0] * len(bags), enc.device)
                sem = F.normalize(enc.region_pool(tokens, pad, mask, img_idx).float(), dim=-1)
                scores = collapse_queries_to_classes(sem @ txt.T, vocab)   # (R, C) cosine
                pred = paste_region_scores(
                    scores, [p.mask for p in kept], lbl.shape,
                    logit_scale=region_logit_scale, prob_thd=prob_thd,
                    has_background=vocab.has_background,
                )
            else:
                pred = np.full(lbl.shape, 0 if vocab.has_background else -1, dtype=np.int32)
            accum.update(pred, lbl)
            if recs is not None:
                # Same (pred, lbl) arrays the accumulator just consumed. `extra`
                # keeps this image's contribution to the proposals_per_image /
                # dropped_regions_per_image aggregates: those explain per-image
                # mIoU swings (an image with zero surviving proposals predicts
                # background/-1 everywhere) and are unrecoverable from the mean.
                recs.append(seg_confusion_record(
                    s.image_id, pred, lbl, ignore=IGNORE,
                    extra={"n_proposals": len(props), "n_dropped": len(props) - len(kept)},
                ))
            if i < viz_examples:
                viz_store[enc.name].append((s, pred))
        metrics[enc.name] = {
            **accum.compute(),
            "n_images": float(len(samples)),
            "proposals_per_image": n_props / max(len(samples), 1),
            "dropped_regions_per_image": n_dropped / max(len(samples), 1),
        }
        logger.info("ovseg_regions[%s] %s / %s: %s", conditioning, dataset_label,
                    enc.name, metrics[enc.name])

    viz_items: list[VizItem] = []
    names = list(vocab.class_names)
    for i, s in enumerate(samples[:viz_examples]):
        panels = [("original", viz.plain(cache.image(s), title="image")),
                  ("GT", viz.argmax_seg_overlay(
                      cache.image(s), s.label_map().astype(np.int32), names, title="GT"))]
        for enc in encoders:
            store = viz_store.get(enc.name, [])
            if i < len(store):
                panels.append((enc.name, viz.argmax_seg_overlay(
                    cache.image(s), store[i][1], names, title=enc.name)))
        viz_items.append(VizItem(
            title=f"image {s.image_id} — region-token segmentation ({conditioning})",
            caption="SAM2.1 proposals → MAP-head region embedding → vocabulary argmax → "
                    "TextRegion-style pasting (softmax over summed region scores).",
            panels=panels))

    note = (
        f"Open-vocab segmentation via region tokens on {vocab.name} ({vocab.num_classes} "
        f"classes): SAM2.1 AMG ({params.model_id}, points/side={params.points_per_side}, "
        f"iou>{params.pred_iou_thresh}, stab>{params.stability_score_thresh}, "
        f"nms={params.box_nms_thresh}, fuse@{params.fuse_mask_threshold}) → "
        f"{conditioning}-conditioned MAP-head region embeddings (one backbone forward/image) "
        f"→ cosine vs “This is a photo of {{}}.” queries → paste (softmax × "
        f"{region_logit_scale:g}"
        + (f", prob<{prob_thd:g}→background" if prob_thd else "")
        + "). "
        + ("Multi-resolution feature grid ON. " if multi_resolution else "")
        + (f"Global-patch filter ON (thr {global_patch_threshold:g}). "
           if global_patch_filter else
           "TextRegion's global-patch filter and multi-resolution trick are OFF "
           "(deliberate divergence — the trained head should not need the sink-token fix). ")
        + "Proposals dropped when empty at patch-grid resolution (TextRegion keep_masks)."
    )
    return TaskResult("ovseg_regions", dataset_label, metrics, note, viz_items,
                      variant=conditioning)
