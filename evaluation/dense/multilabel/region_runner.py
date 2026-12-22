"""Region-level multilabel — mirrors training ``val/mlc`` exactly.

Deliberately reuses :func:`evaluation.dense.multilabel.mlc.multilabel_classification`
(the shared ``val/mlc`` metric, byte-for-byte the same one training scores) rather
than an official library metric: the point of this task is a benchmark column
directly comparable to the ``val/mlc`` curves logged during finetuning, including
each model's own trained
:class:`~finetune.heads.contrastive_scaler.ContrastiveScaler` calibration.
"""

from __future__ import annotations

import torch

from evaluation.dense.cache import FeatureCache
from evaluation.dense.geometry import indices_to_bags
from evaluation.dense.multilabel.mlc import multilabel_classification
from evaluation.dense.region_recognition.runner import region_patch_indices
from evaluation.dense.region_source import RegionSourceOptions
from evaluation.dense.results import TaskResult
from evaluation.dense.samples import EvalSample


def task_region_multilabel(
    encoders: list,
    samples: list[EvalSample],
    dataset_label: str,
    *,
    cache: FeatureCache,
    source: str = "mask",
    mask_threshold: float = 0.25,
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    region_opts: RegionSourceOptions | None = None,
) -> TaskResult:
    """Region-level multilabel — mirrors training ``val/mlc``.

    Pools every GT region through the attention head and runs the *exact*
    training-time metric (:func:`evaluation.dense.multilabel.mlc.multilabel_classification`):
    each region is scored against the in-batch label vocabulary and "fires" a
    label when ``sigmoid(logit_scale·cos + logit_bias)`` clears a threshold, using
    each model's **own trained scaler**. This is where the finetuned models beat
    base — their region features are text-*calibrated*, while base's pretrained
    scaler has a strongly-negative ``logit_bias`` so almost nothing fires.

    ``region_opts`` (see :mod:`evaluation.dense.region_source`) routes each GT
    region through a predicted detector box/mask instead of the raw annotation
    — same knob as ``region_recognition``, shared via ``region_patch_indices``.
    """
    metrics: dict[str, dict[str, float]] = {}
    region_opts = region_opts or RegionSourceOptions()
    for enc in encoders:
        feats, labels = [], []
        n_miss = n_regions = 0
        for s in samples:
            tokens = cache.tokens(enc, s)
            per_idx, labs = [], []
            for i, ins in enumerate(s.instances):
                idx, miss = region_patch_indices(
                    enc, s, i, ins, source=source, mask_threshold=mask_threshold, region_opts=region_opts,
                )
                per_idx.append(idx)
                labs.append(ins.label)
                n_regions += 1
                n_miss += int(miss)
            if not per_idx:
                continue
            pad, mask, img_idx = indices_to_bags(per_idx, [0] * len(per_idx), enc.device)
            feats.append(enc.region_pool(tokens, pad, mask, img_idx))
            labels.extend(labs)
        if not feats:
            continue
        m = multilabel_classification(
            torch.cat(feats, dim=0), labels, enc.scaler, enc.text_features,
            thresholds=[float(t) for t in thresholds],
        )
        metrics[enc.name] = {k.replace("val/mlc_", ""): float(v) for k, v in m.items()}
        if region_opts.region_source != "gt":
            metrics[enc.name]["region_localization_miss_rate"] = n_miss / max(1, n_regions)

    note = (
        "Region-level multilabel — the SAME metric as training val/mlc. Each region (GT geometry, or "
        f"a predicted region_source={region_opts.region_source!r} region) is pooled "
        "via the attention head and scored against the in-batch label vocabulary; a region fires a "
        "label when sigmoid(logit_scale·cos + logit_bias) clears the threshold, using each model's "
        "OWN trained scaler. Finetuned region features are text-calibrated (fire correctly); base's "
        "pretrained scaler has a strongly-negative bias, so few regions fire (low recall)."
    )
    # See region_recognition/runner.py: (task, variant) is the report's grouping
    # key, so the region source must ride along or sources collapse into one row.
    variant = source if region_opts.region_source == "gt" else region_opts.region_source
    return TaskResult("region_multilabel", dataset_label, metrics, note, [], variant=variant)
