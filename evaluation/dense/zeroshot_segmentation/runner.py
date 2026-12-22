"""Zero-shot segmentation (positive mIoU + negative false-positive area).

Per-patch feature↔text cosine, upsampled to image resolution, thresholded.
Two mIoU flavours make the threshold provenance explicit:

- ``mIoU_oracle`` — the threshold is swept on the SAME positives it scores
  (an upper bound; per-encoder thresholds, so treat cross-encoder gaps with
  care). ``seg_threshold_oracle`` is the chosen cut; ``neg_fp_*`` fire at it.
- ``mIoU_heldout`` — the threshold is selected on the first
  ``threshold_split`` fraction of samples (deterministic loader order) and
  scored on the REST (``n_heldout`` positive pairs) — the honest,
  cross-encoder-comparable number.

``neg_fp_area`` / ``neg_fp_rate`` measure firing on absent concepts (lower =
better). The sweep is deliberately in-repo: raw cosine keeps absolute scale
(an absent concept's low activations stay below a positive-tuned threshold),
which library mIoU implementations that expect normalized class scores
don't model.
"""

from __future__ import annotations

import numpy as np

from dense.segmentation import dense_text_similarity, upsample_map

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample
from evaluation.dense.zeroshot_segmentation.metrics import segmentation_metrics

_SEG_WINDOW = {"window3": 3, "window5": 5, "window9": 9}
_SEG_DESC = {
    "perpatch": "per-patch (per_token's trained head, else the global-pool projection fallback)",
    "window3": "3×3 MAP-head sliding window (the region-pool training operation)",
    "window5": "5×5 MAP-head sliding window",
    "window9": "9×9 MAP-head sliding window",
}


def _seg_feature_map(enc, tokens, mode: str):
    """(g, g, D) dense text-comparable feature map for a segmentation mode."""
    g = enc.grid_size
    if mode in _SEG_WINDOW:
        return enc.windowed_dense_features(tokens, _SEG_WINDOW[mode])  # (g, g, D)
    return enc.dense_patch_features(tokens).reshape(g, g, -1)           # per-patch (best path)


def task_zeroshot_segmentation(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    n_thresholds: int = 21,
    threshold_split: float = 0.5,
    viz_examples: int = 4,
    mode: str = "perpatch",
) -> TaskResult:
    metrics: dict[str, dict[str, float]] = {}
    pos_store: dict[str, list] = {}
    neg_store: dict[str, list] = {}
    # Sample-level partition for the held-out threshold: select on the first
    # fraction (deterministic loader order), score on the rest. Split by IMAGE,
    # not by (image, label) pair, so no image leaks into both sides.
    n_select = int(round(float(threshold_split) * len(samples)))
    select_uids = {s.uid for s in samples[:n_select]}

    for enc in encoders:
        emb = cache.text_embedder(enc)
        # One warm covers positives and negatives; a second seg mode re-runs
        # this task with the same cache, so its warm is all cache hits.
        emb.warm([l for s in samples for l in (*s.positive_labels, *s.negative_labels)])
        pos: list = []  # (sim_up, gt, sample, label)
        neg: list = []  # (sim_up, sample, label)
        smin, smax = np.inf, -np.inf
        for s in samples:
            fmap = _seg_feature_map(enc, cache.tokens(enc, s), mode)  # (g, g, D)
            for label in s.positive_labels:
                gt = s.union_mask(label)
                if gt is None:
                    continue
                sim = dense_text_similarity(fmap, {label: emb([label])[0]})[label]
                su = upsample_map(sim, (s.height, s.width), mode="bilinear")
                pos.append((su, gt.astype(bool), s, label))
                smin, smax = min(smin, float(su.min())), max(smax, float(su.max()))
            for label in s.negative_labels:
                sim = dense_text_similarity(fmap, {label: emb([label])[0]})[label]
                su = upsample_map(sim, (s.height, s.width), mode="bilinear")
                neg.append((su, s, label))
                smin, smax = min(smin, float(su.min())), max(smax, float(su.max()))

        # Sweep a single global cosine threshold (absolute scale preserved → an
        # absent concept's low activations stay below a positive-tuned threshold).
        if not np.isfinite(smin) or smax <= smin:
            smax = (smin if np.isfinite(smin) else 0.0) + 1e-3
            smin = smax - 1.0
        thresholds = np.linspace(smin, smax, n_thresholds)
        # Held-out split by IMAGE (not by (image, label) pair): pick the
        # threshold on the first-fraction images, score the rest at that fixed
        # cut. See metrics.segmentation_metrics for oracle/held-out/neg-fp.
        pos_sel = [p for p in pos if p[2].uid in select_uids]
        pos_held = [p for p in pos if p[2].uid not in select_uids]
        metrics[enc.name] = segmentation_metrics(pos, pos_sel, pos_held, neg, thresholds)
        pos_store[enc.name], neg_store[enc.name] = pos, neg

    # Viz: positive heatmaps (GT contour) across encoders; one negative example.
    viz_items: list[VizItem] = []
    ref = encoders[0].name
    for su, gt, s, label in pos_store.get(ref, [])[:viz_examples]:
        panels = [("original + GT", viz.mask_overlay(cache.image(s), gt, title="GT mask"))]
        for enc in encoders:
            match = next((e for e in pos_store[enc.name]
                          if e[2].uid == s.uid and e[3] == label), None)
            if match is not None:
                panels.append((enc.name, viz.heatmap_overlay(
                    cache.image(s), match[0], contour_mask=gt, title=f"“{label}”")))
        viz_items.append(VizItem(
            title=f"image {s.image_id} — present “{label}”",
            caption="Heatmap = patch↔text similarity; green contour = GT mask.",
            panels=panels))
    for su, s, label in neg_store.get(ref, [])[:max(1, viz_examples // 2)]:
        panels = [("original", viz.plain(cache.image(s), title="image"))]
        for enc in encoders:
            match = next((e for e in neg_store[enc.name]
                          if e[1].uid == s.uid and e[2] == label), None)
            if match is not None:
                panels.append((enc.name, viz.heatmap_overlay(
                    cache.image(s), match[0], title=f"ABSENT “{label}”")))
        viz_items.append(VizItem(
            title=f"image {s.image_id} — absent “{label}” (false-positive probe)",
            caption="Hard negative: concept is NOT in the image — an ideal model stays cold "
            "(no hot region). Hot blobs here are false positives.",
            panels=panels))

    # Per-patch argmax segmentation over each image's present classes (esp. COCO).
    seen: list = []
    for _, _, s, _ in pos_store.get(ref, []):
        if all(s.uid != x.uid for x in seen):
            seen.append(s)
        if len(seen) >= viz_examples:
            break
    for s in seen:
        panels = [("original", viz.plain(cache.image(s), title="image"))]
        for enc in encoders:
            by_label = {e[3]: e[0] for e in pos_store[enc.name] if e[2].uid == s.uid}
            labels = [l for l in s.positive_labels if l in by_label]
            if not labels:
                continue
            sims = np.stack([by_label[l] for l in labels], axis=0)  # (n, H, W)
            seg = sims.argmax(axis=0)
            thr = metrics[enc.name].get("seg_threshold_oracle", -1e9)
            seg = np.where(sims.max(axis=0) >= thr, seg, -1)
            panels.append((enc.name, viz.argmax_seg_overlay(cache.image(s), seg, labels, title=enc.name)))
        if panels:
            viz_items.append(VizItem(
                title=f"image {s.image_id} — per-patch argmax segmentation",
                caption="Per-patch argmax over the image's present classes (background where the top "
                "class falls below the segmentation threshold). Shows how cleanly each model assigns "
                "patches to classes — per_token uses its trained per-patch head, the others the "
                "global-pool fallback.",
                panels=panels))

    note = (
        f"Dense features = {_SEG_DESC.get(mode, mode)}. Per-patch feature↔text cosine, upsampled. "
        "mIoU_oracle sweeps the global cosine threshold on the SAME positives it scores (an upper "
        "bound; per-encoder thresholds — compare across encoders with care). mIoU_heldout selects "
        "the threshold on the first half of the images and scores the rest — the comparable number. "
        "neg_fp_area = mean image fraction predicted for ABSENT concepts at the oracle threshold; "
        "neg_fp_rate = fraction of absent probes firing >1% area (both lower = better)."
    )
    return TaskResult("zeroshot_segmentation", dataset_label, metrics, note,
                      viz_items, variant=mode)
