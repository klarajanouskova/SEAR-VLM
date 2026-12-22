"""Masked classification on ImageNet-S: conditioning-type ablation rows.

Replicates the structure of Alpha-CLIP's Table 3 (zero-shot classification on
ImageNet-S with a GT-foreground prior) on a **frozen** backbone, where the
conditioning enters through the readout instead of a retrained alpha channel.
Every method below is one row (one :class:`TaskResult` variant); all rows run
in a single pass over the images so the ViT forward is shared.

Headline conditioning rows (the Alpha-CLIP protocol):

- ``full_image``      — no prior: MAP head over ALL patch tokens. Doubles as a
  built-in harness correctness check: the same batch is also scored through the
  plain :meth:`Encoder.global_image_features` path and the macro-top-1 delta is
  reported (``delta_macro_vs_global`` must be ~0 for the frozen model — the two
  are the same computation by construction).
- ``box_map``         — GT foreground **box** (tight around the mask): MAP head
  over the box's patch bag.
- ``mask_map``        — GT foreground **mask**: MAP head over the mask's patch
  bag. ``box_map`` → ``mask_map`` on identical images is the "what does mask
  precision buy" number.

Internal baseline rows (input-side vs output-side interventions, same frozen
backbone — the controlled comparison the Alpha-CLIP paper cannot provide):

- ``box_crop``        — input-side: crop+resize the mask's tight box through the
  vanilla global encode path.
- ``mask_crop``       — input-side: background blacked out (MaskAdaptedCLIP-style
  input intervention), then the same crop+resize + global encode.
- ``mask_gap``        — output-side: GAP (plain mean) over the mask's patch
  tokens (SigLIP2 hidden dim == embed dim, so the mean is text-comparable).
- ``mask_value_pool`` — output-side: TextRegion-style value pooling — each patch
  token projected through the pool head's value/output projections
  (:meth:`Encoder.per_patch_text_features`), then averaged over the mask.

The ImageNet-S mask is a single merged **semantic** foreground (possibly many
disconnected components on multi-instance images); every method consumes the
union transparently — patch bags are the union's covered patches, crops use
the union's tight box.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.dense import viz
from evaluation.dense.cache import FeatureCache
from evaluation.dense.geometry import (
    box_cxcywh_to_patch_indices,
    indices_to_bags,
    mask_to_patch_indices_safe,
    xywh_norm_to_cxcywh,
)
from evaluation.dense.imagenet_s.metrics import PerClassAccuracyMeter
from evaluation.dense.imagenet_s.samples import N_CLASSES, load_categories
from evaluation.dense.region_embedders import (
    RegionEmbedOptions,
    build_region_embedder,
    require_support,
)
from evaluation.dense.results import TaskResult, VizItem
from evaluation.dense.samples import EvalSample

logger = logging.getLogger(__name__)

# Row order is the report order: headline conditioning rows, then baselines.
METHODS: tuple[str, ...] = (
    "full_image", "box_map", "mask_map",
    "box_crop", "mask_crop", "mask_gap", "mask_value_pool", "alpha",
)
#: Rows that read the image's PATCH TOKENS. Everything else works off the pixels
#: (the two crops) or the backbone's own region path (`alpha`), so a config that
#: asks only for those must never trigger the token forward: Alpha-CLIP's
#: vendored tower has no patch-bag path and `enc.patch_tokens` raises on it.
_TOKEN_METHODS: frozenset[str] = frozenset({
    "full_image", "box_map", "mask_map", "mask_gap", "mask_value_pool",
})
# The auxiliary reconciliation column computed alongside full_image.
_GLOBAL_AUX = "_global"

_METHOD_NOTES: dict[str, str] = {
    "full_image": (
        "No prior: MAP head over all patch tokens. delta_macro_vs_global is the "
        "built-in correctness check against the plain global_image_features path "
        "(vanilla SigLIP2 zero-shot) — expect ~0 for a frozen model."
    ),
    "box_map": "GT foreground box conditioning: MAP head over the tight-box patch bag.",
    "mask_map": (
        "GT foreground mask conditioning: MAP head over the mask patch bag. "
        "Compare with box_map for the box-to-mask precision delta."
    ),
    "box_crop": "Input-side baseline: crop+resize of the mask's tight box, vanilla global encode.",
    "mask_crop": (
        "Input-side baseline: background blacked out (MaskAdaptedCLIP-style), "
        "then crop+resize + vanilla global encode."
    ),
    "mask_gap": "Output-side baseline: plain mean (GAP) over the mask's patch tokens.",
    "mask_value_pool": (
        "Output-side baseline: TextRegion-style value pooling — per-patch value/output "
        "projection of the pool head, averaged over the mask patches."
    ),
    "alpha": (
        "Model-native conditioning: the GT foreground mask enters Alpha-CLIP's "
        "ALPHA CHANNEL and the ViT is re-encoded per region — no patch bag is "
        "formed at all. Serveable only by an Alpha-CLIP-style column; this is "
        "the row Alpha-CLIP's own ImageNet-S table reports."
    ),
}


def _pixel_box(box_xywh_norm, width: int, height: int) -> tuple[int, int, int, int]:
    """Normalised xywh → integer pixel (x0, y0, x1, y1), at least 1×1."""
    x, y, w, h = box_xywh_norm
    x0 = max(0, int(np.floor(x * width)))
    y0 = max(0, int(np.floor(y * height)))
    x1 = min(width, int(np.ceil((x + w) * width)))
    y1 = min(height, int(np.ceil((y + h) * height)))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _method_features(
    method: str,
    enc,
    tf,
    images: list,
    batch: list[EvalSample],
    pix: torch.Tensor,
    tokens: torch.Tensor,
    bags: dict[str, list[list[int]]],
    alpha_embedder=None,
) -> torch.Tensor:
    """One (B, D) feature batch for ``method`` (see module docstring)."""
    n = len(batch)
    slots = list(range(n))
    if method == "alpha":
        # One ViT forward per image (one region each), through the backbone's own
        # alpha channel. `_AlphaEmbedder` returns (R, D) for ONE image's regions,
        # so the per-image calls are stacked back into the (B, D) this contract
        # promises. use_masks=True: this task's region IS the foreground mask —
        # the box rectangle is what `box_map` conditions on, not this row.
        return torch.cat([
            alpha_embedder(images[i], [batch[i].instances[0]], use_masks=True)
            for i in range(n)
        ], dim=0)
    if method in ("full_image", "box_map", "mask_map"):
        pad, mask, img_idx = indices_to_bags(bags[method], slots, enc.device)
        return enc.region_pool(tokens, pad, mask, img_idx)  # (B, D)
    if method == "mask_gap":
        # Plain mean over the mask's patch tokens (GAP) — no head at all.
        return torch.stack([tokens[i, bags["mask_map"][i]].mean(dim=0) for i in range(n)])
    if method == "mask_value_pool":
        feats = []
        # patch_only: the bags index the PATCH GRID while `tokens` carries the
        # encoder's prefix ([CLS, …] on CLIP/DINOv3), and this branch indexes the
        # PROJECTED tensor directly, so the prefix has to come off first. No-op
        # on SigLIP2 (no CLS), which is why the published SigLIP2 rows are exact.
        patches = enc.patch_only(tokens)
        for i in range(n):
            proj = enc.per_patch_text_features(patches[i])      # (N, D), per-token
            feats.append(F.normalize(proj[bags["mask_map"][i]].mean(dim=0), dim=-1))
        return torch.stack(feats)
    if method in ("box_crop", "mask_crop"):
        crops = []
        for i, s in enumerate(batch):
            img = np.asarray(images[i])
            if method == "mask_crop":
                fg = s.instances[0].mask
                img = img * fg[..., None].astype(img.dtype)      # black background
            x0, y0, x1, y1 = _pixel_box(s.instances[0].box_xywh_norm, s.width, s.height)
            from PIL import Image as PILImage
            crops.append(tf(PILImage.fromarray(img[y0:y1, x0:x1])))
        return enc.global_image_features(torch.stack(crops).to(enc.device))
    raise ValueError(f"unknown masked_classification method {method!r}; known: {METHODS}")


def task_masked_classification(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    vocab: list[str],
    *,
    cache: FeatureCache,
    wnids: list[str],
    methods: list[str],
    mask_threshold: float,
    prompt_template: str,
    batch_size: int,
    viz_examples: int = 4,
    dump_path: Path | None = None,
    predictions_path: Path | None = None,
) -> list[TaskResult]:
    """Run every conditioning/readout row in one pass; one TaskResult per row.

    ``vocab`` is the 919 display names index-aligned to ``class_id - 1``;
    ``wnids`` the matching wnid list. GT class indices are recovered from each
    sample's ``image_id`` wnid (never from the display name — ImageNet has
    duplicate names like the two "crane" classes).
    """
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"unknown method(s) {unknown}; known: {list(METHODS)}")
    if len(vocab) != N_CLASSES or len(wnids) != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES}-way vocab/wnids, got {len(vocab)}/{len(wnids)}")
    col = {w: i for i, w in enumerate(wnids)}
    gt_all = np.array([col[str(s.image_id).split("/")[0]] for s in samples], dtype=np.int64)

    # One frozen prompt convention, identical to the ImageNet per-class eval
    # (reconciliation requirement); lowercasing happens inside tokenize_text.
    prompts = [prompt_template.format(c=c) for c in vocab]

    meters: dict[str, dict[str, PerClassAccuracyMeter]] = {}
    viz_preds: dict[str, dict[str, list[str]]] = {}  # enc -> method -> per-viz-sample pred name
    # Per-image argmax indices, sample-order-aligned (only kept when dumping —
    # feeds the failure-gallery report, e.g. "base right, finetune wrong").
    preds_rec: dict[str, dict[str, list[np.ndarray]]] = {}

    for enc in encoders:
        logger.info("masked_classification: %s on %d images …", enc.name, len(samples))
        tf = cache.transform(enc)
        # Encode the 919 prompts in bounded chunks (mirrors encode_class_prompts).
        txt = torch.cat(
            [enc.text_features(prompts[i:i + 256]) for i in range(0, len(prompts), 256)]
        )  # (C, D), unnormalised — Encoder.score normalises.

        row_names = list(methods) + ([_GLOBAL_AUX] if "full_image" in methods else [])
        meters[enc.name] = {m: PerClassAccuracyMeter(N_CLASSES) for m in row_names}
        viz_preds[enc.name] = {m: [] for m in row_names}
        if predictions_path is not None:
            preds_rec[enc.name] = {m: [] for m in row_names}

        n_patches = enc.grid_size ** 2
        # Both built once per COLUMN, not per batch. `wants_tokens` decides
        # whether the patch-token forward runs at all: an Alpha-CLIP column
        # serves only the `alpha` row and `enc.patch_tokens` would raise on it,
        # so an alpha-only config must never reach that call. `alpha_embedder`
        # is likewise built only when the row was asked for — building it probes
        # the wrapper's alpha API, which an ordinary CLIP column does not have.
        wants_tokens = bool(_TOKEN_METHODS & set(row_names))
        alpha_embedder = None
        if "alpha" in row_names:
            require_support(enc, "alpha")   # fail loudly, before the first image
            alpha_embedder = build_region_embedder(
                enc, "alpha", options=RegionEmbedOptions(), transform=tf,
            )
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            gt = gt_all[start:start + len(batch)]
            # Images are loaded per batch and NOT memoized: FeatureCache would
            # otherwise pin ~12k PIL images + pixel tensors in RAM.
            images = [s.load_image() for s in batch]
            pix = torch.stack([tf(im) for im in images]).to(enc.device)
            tokens = enc.patch_tokens(pix) if wants_tokens else None  # (B, P, D)

            # Patch bags per conditioning type (mask bags fall back to the box,
            # then the centre patch, for masks thinner than one patch).
            bags: dict[str, list[list[int]]] = {"full_image": [list(range(n_patches))] * len(batch)}
            box_bags, mask_bags = [], []
            for s in batch:
                ins = s.instances[0]
                cxcywh = xywh_norm_to_cxcywh(ins.box_xywh_norm)
                box_bags.append(box_cxcywh_to_patch_indices(
                    cxcywh, image_size=enc.image_size, patch_size=enc.patch_size,
                    grid_size=enc.grid_size, min_overlap=0.0,
                ))
                mask_bags.append(mask_to_patch_indices_safe(
                    ins.mask, image_size=enc.image_size, patch_size=enc.patch_size,
                    grid_size=enc.grid_size, threshold=mask_threshold,
                    fallback_box_cxcywh=cxcywh,
                ))
            bags["box_map"], bags["mask_map"] = box_bags, mask_bags

            for method in row_names:
                if method == _GLOBAL_AUX:
                    feats = enc.global_image_features(pix)
                else:
                    feats = _method_features(method, enc, tf, images, batch, pix,
                                             tokens, bags, alpha_embedder)
                pred = enc.score(feats, txt).argmax(dim=-1).cpu().numpy()
                meters[enc.name][method].update(gt, pred)
                if predictions_path is not None:
                    preds_rec[enc.name][method].append(pred)
                if start < viz_examples:  # record names for the first few images
                    for p in pred[: max(0, viz_examples - start)]:
                        viz_preds[enc.name][method].append(vocab[int(p)])

    # ---- results: one TaskResult per method (variant = method) ----------- #
    results: list[TaskResult] = []
    for method in methods:
        metrics = {}
        for enc in encoders:
            m = meters[enc.name][method].compute()
            if method == "full_image":
                g = meters[enc.name][_GLOBAL_AUX].compute()
                m["top1_macro_global"] = g["top1_macro"]
                m["delta_macro_vs_global"] = m["top1_macro"] - g["top1_macro"]
            metrics[enc.name] = m
        note = (
            f"{_METHOD_NOTES[method]} Macro top-1 = mean of per-class accuracies "
            f"(Alpha-CLIP convention); prompt template {prompt_template!r} over the "
            "919 class names of the benchmark entry's `classnames` vocabulary "
            "(named in the dataset label; lowercased by tokenize_text). Foreground "
            "= the image's own class id in the semantic mask (merged, possibly "
            "disconnected; consumed as a union)."
        )
        viz_items: list[VizItem] = []
        if method == methods[0]:
            for i, s in enumerate(samples[:viz_examples]):
                ins = s.instances[0]
                panel = viz.mask_overlay(
                    s.load_image(), ins.mask, title=f"GT “{ins.label}” foreground",
                )
                lines = []
                for enc in encoders:
                    per_m = ", ".join(
                        f"{m}→“{viz_preds[enc.name][m][i]}”"
                        for m in methods if i < len(viz_preds[enc.name][m])
                    )
                    lines.append(f"<b>{enc.name}</b>: {per_m}")
                viz_items.append(VizItem(
                    title=f"image {s.image_id}", caption="<br>".join(lines),
                    panels=[("GT mask", panel)],
                ))
        results.append(TaskResult(
            "masked_classification", dataset_label, metrics, note, viz_items, variant=method,
        ))

    # ---- mandatory per-class dump (WordNet-depth granularity split) ------ #
    if dump_path is not None:
        dump = {
            "schema_version": 1,
            "dataset": dataset_label,
            "wnids": wnids,
            "class_names": vocab,
            "prompt_template": prompt_template,
            "results": {
                enc.name: {
                    method: meters[enc.name][method].per_class() for method in methods
                }
                for enc in encoders
            },
        }
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(json.dumps(dump))
        logger.info("Per-class accuracy dump written to %s", dump_path)

    # ---- optional per-image prediction dump (failure-gallery fodder) ------ #
    if predictions_path is not None:
        rec = {
            "schema_version": 1,
            "dataset": dataset_label,
            "prompt_template": prompt_template,
            "wnids": wnids,
            "class_names": vocab,
            "image_ids": [str(s.image_id) for s in samples],
            "image_paths": [str(s.image_path) for s in samples],
            "gt": gt_all.tolist(),
            "predictions": {
                enc: {m: np.concatenate(chunks).tolist() for m, chunks in rows.items()}
                for enc, rows in preds_rec.items()
            },
        }
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(json.dumps(rec))
        logger.info("Per-image prediction dump written to %s", predictions_path)

    return results


def run_masked_classification(opts, ctx) -> list[TaskResult]:
    """Dispatch adapter for :data:`evaluation.dense.runner._TASK_RUNNERS`.

    Lives here (not in ``runner.py``) so the shared driver only carries a
    one-line registration. ``ctx`` is duck-typed (``runner._TaskCtx``).
    """
    from util.path_config import report_out_dir

    # Only the wnids are needed here (GT recovery); the display names / prompt
    # vocabulary already arrived through ctx.vocab, built by the loader from
    # the benchmark entry's explicit `classnames` key.
    wnids = load_categories(Path(ctx.cfg.path.data) / "ImageNet-S")
    dump_path = None
    if bool(opts["dump_per_class"]):
        out_dir = report_out_dir(ctx.cfg, str(ctx.cfg.out_subdir))
        dump_path = out_dir / "imagenet_s_per_class.json"
    predictions_path = None
    if bool(opts["dump_predictions"]):
        out_dir = report_out_dir(ctx.cfg, str(ctx.cfg.out_subdir))
        predictions_path = out_dir / "imagenet_s_predictions.json"
    return task_masked_classification(
        ctx.encoders, ctx.samples, ctx.label, ctx.vocab, cache=ctx.cache,
        wnids=wnids,
        methods=[str(m) for m in opts["methods"]],
        mask_threshold=float(opts["mask_threshold"]),
        prompt_template=str(opts["prompt_template"]),
        batch_size=int(opts["batch_size"]),
        viz_examples=int(ctx.cfg.viz_examples),
        dump_path=dump_path,
        predictions_path=predictions_path,
    )
