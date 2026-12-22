"""Protocol C — patch-text zero-shot semantic segmentation (motivation only).

TCL-convention readout: per-patch dense features matched to class-name text
embeddings, vocabulary **argmax per patch** (unlike the per-label threshold
sweep of ``evaluation.dense.zeroshot_segmentation``, which stays untouched),
bilinear-upsampled to GT resolution, standard semantic-seg mIoU. Purpose:
reproduce TIPSv2's SigLIP2 inverse-scaling observation in our own numbers —
scene-setting for the paper, not a contribution result.

Two inference modes:

- single pass (default): the image is warped to the encoder's square input,
  one ViT forward, per-patch features via each encoder's best dense path.
- ``sliding_window: true``: the image is resized so its SHORT side matches the
  encoder input, square windows (stride = half window) are each encoded at
  native resolution, and per-patch class logits are averaged on the stitched
  patch grid — the TIPSv2/TCL-style protocol for aspect-preserving inference.
  (TCL's exact crop/stride values are CLIP-specific; ours are tied to the
  encoder's native input size — documented divergence.)
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache, text_embedder
from evaluation.dense.ovseg.data import SegSample
from evaluation.dense.ovseg.miou import IGNORE, ConfusionAccumulator
from evaluation.dense.predictions_sink import seg_confusion_record
from evaluation.dense.ovseg.vocab import (
    collapse_queries_to_classes,
    encode_queries,
    load_vocab,
)
from evaluation.dense.results import TaskResult, VizItem
from dense.sliding_window import compute_window_positions

logger = logging.getLogger(__name__)


def _patch_class_logits(enc, tokens: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
    """(g, g, Q) calibrated per-patch↔query logits for one square forward."""
    g = enc.grid_size
    feats = enc.dense_patch_features(tokens)          # (P, D) best dense path
    return enc.score(feats, txt).reshape(g, g, -1)    # (g, g, Q)


def _single_pass_logits(enc, s: SegSample, cache: FeatureCache, txt: torch.Tensor):
    return _patch_class_logits(enc, cache.tokens(enc, s), txt)


def _sliding_window_logits(enc, s: SegSample, cache: FeatureCache, txt: torch.Tensor):
    """Average per-patch logits over half-stride square windows (short side =
    encoder input size). Returns ``(Hp, Wp, Q)``."""
    from PIL import Image

    img = cache.image(s)
    size = enc.image_size
    ps = enc.patch_size
    wpx, hpx = img.size
    scale = size / min(wpx, hpx)
    rw, rh = max(size, int(round(wpx * scale))), max(size, int(round(hpx * scale)))
    resized = img.resize((rw, rh), Image.BICUBIC)
    hp, wp = math.ceil(rh / ps), math.ceil(rw / ps)
    q = txt.shape[0]
    acc = torch.zeros(hp, wp, q)
    cnt = torch.zeros(hp, wp, 1)
    tf = cache.transform(enc)
    for win in compute_window_positions(rw, rh, size, size // 2):
        crop = resized.crop((win.x, win.y, win.x + size, win.y + size))
        pv = tf(crop).unsqueeze(0).to(enc.device)
        logits = _patch_class_logits(enc, enc.patch_tokens(pv), txt).cpu()  # (g,g,Q)
        y0, x0 = round(win.y / ps), round(win.x / ps)
        g = logits.shape[0]
        y1, x1 = min(y0 + g, hp), min(x0 + g, wp)
        acc[y0:y1, x0:x1] += logits[: y1 - y0, : x1 - x0]
        cnt[y0:y1, x0:x1] += 1
    return acc / cnt.clamp(min=1)


def _predict(enc, s, cache, txt, vocab, *, sliding_window: bool, prob_thd: float):
    """Per-pixel predicted labels ``(H, W) int32`` at GT resolution."""
    with torch.no_grad():
        logits = (_sliding_window_logits if sliding_window else _single_pass_logits)(
            enc, s, cache, txt)
    logits = collapse_queries_to_classes(logits, vocab)          # (h, w, C)
    lbl = s.label_map()
    up = F.interpolate(
        logits.permute(2, 0, 1)[None].float().cpu(),
        size=lbl.shape, mode="bilinear", align_corners=False,
    )[0]                                                          # (C, H, W)
    pred = up.argmax(dim=0).numpy().astype(np.int32)
    if vocab.has_background and prob_thd > 0:
        probs = torch.softmax(up, dim=0)
        pred[(probs.max(dim=0).values.numpy() < prob_thd)] = 0
    return pred, lbl


def task_patchtext_seg(
    encoders: list,
    samples: list[SegSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    sliding_window: bool = False,
    prob_thd: float = 0.0,
    viz_examples: int = 4,
    open_predictions=None,
) -> TaskResult:
    """``open_predictions`` is
    :meth:`evaluation.dense.runner._TaskCtx.open_predictions` (or ``None`` — then
    nothing is recorded). Segmentation has no per-image "top-k + target", so each
    image contributes its sparse confusion rows instead; summing them reproduces
    ``accum.cm`` exactly, which is what makes mIoU/mAcc/aAcc recompute bit-exact
    on any image subset offline.
    """
    vocab = load_vocab(samples[0].benchmark)
    metrics: dict[str, dict[str, float]] = {}
    viz_store: dict[str, list] = {}
    # One cell per encoder x inference mode. The variant must match the
    # TaskResult's below: single-pass and sliding-window are different protocols
    # over the same images, and one cell per encoder would interleave them.
    variant = "window" if sliding_window else "single"
    rec_lists: dict[str, list | None] = {}
    if open_predictions is not None:
        for enc in encoders:
            rec_lists[enc.name] = open_predictions(
                "patchtext_seg", enc.name, variant=variant, kind="seg_confusion",
                vocab=list(vocab.class_names),
            )

    for enc in encoders:
        emb = text_embedder(enc)
        txt = encode_queries(enc, vocab, emb)  # (Q, D)
        accum = ConfusionAccumulator(vocab.num_classes)
        viz_store[enc.name] = []
        recs = rec_lists.get(enc.name)
        for i, s in enumerate(samples):
            pred, lbl = _predict(enc, s, cache, txt, vocab,
                                 sliding_window=bool(sliding_window),
                                 prob_thd=float(prob_thd))
            accum.update(pred, lbl)
            if recs is not None:
                # Built from the SAME (pred, lbl) arrays the accumulator just
                # consumed — anything re-derived here could drift from the metric.
                recs.append(seg_confusion_record(s.image_id, pred, lbl, ignore=IGNORE))
            if i < viz_examples:
                viz_store[enc.name].append((s, pred))
        metrics[enc.name] = {**accum.compute(), "n_images": float(len(samples))}
        logger.info("patchtext_seg %s / %s: %s", dataset_label, enc.name,
                    metrics[enc.name])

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
            title=f"image {s.image_id} — patch-text argmax segmentation",
            caption="Vocabulary argmax per patch, bilinear-upsampled (255/ignore not shown).",
            panels=panels))

    note = (
        f"TCL-convention patch-text zero-shot segmentation over the {vocab.name} vocabulary "
        f"({vocab.num_classes} classes; template “This is a photo of {{}}.”, no ensemble): "
        "per-patch dense features (each encoder's best dense path) ↔ class-name embeddings, "
        f"argmax per patch, {'sliding-window (short side = input, half-stride)' if sliding_window else 'single warped forward'}, "
        "upsampled to GT resolution; standard confusion-matrix mIoU. MOTIVATION EVIDENCE "
        "ONLY (TIPSv2 inverse-scaling reproduction) — not a headline result; differs from "
        "the zeroshot_segmentation task's per-label threshold-sweep protocol."
    )
    return TaskResult(
        "patchtext_seg", dataset_label, metrics, note, viz_items, variant=variant,
    )
