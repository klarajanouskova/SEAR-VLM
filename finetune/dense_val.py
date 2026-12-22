"""In-loop dev validation on the *downstream* benchmark (``val/dev/*``).

The problem this solves
-----------------------
Validating a region finetune on a held-out slice of its own annotation store
measures how well the model fits **the annotator**, not whether it transfers. It
is the same LLM, the same caption template, the same boxes, so every systematic
bias of the annotator sits in both halves and is invisible to the metric. And the
metric is scored diagonal-only over a label distribution with heavy duplication
("a photo of person" recurring dozens of times per batch), so correct predictions
are counted as errors.

Empirically it does not merely fail to help — it **inverts**. On a SigLIP2 region
finetune the in-domain caption retrieval climbed monotonically (4.78 → 6.30
i2t@1) while every downstream metric peaked around step 332-664 and then decayed
(COCO 80.9 → 80.3, ReImageNet 74.1 → 72.4, SACo 47.2 → 46.0). Selecting on it
picks a *worse* checkpoint than early stopping at random.

What this does instead
----------------------
Runs the real dense benchmark, in miniature, at every eval — the same
:func:`evaluation.dense.runner.run_benchmarks` the offline report calls, on the
same task runners and the same metric code. The dev metric is therefore not a
*proxy* for the test metric; it is the test metric, computed on held-out images.

Dev/test hygiene (this is the whole point — do not blur it):

- **dev** = SACo-Gold ``metaclip_a`` (606 images) + the frozen VG_100K shard.
  Selected on. Its numbers are contaminated by selection and must never be quoted
  as a result.
- **test** = SACo-Gold ``wiki_common_a`` (7 620 images) and the other domains.
  Never selected on, reported once.

The two SACo domains are different image files *and* different concept
distributions, so a checkpoint that wins on dev and holds up on test is robust
rather than domain-overfit.

DDP
---
Every rank runs the identical probe on the identical (replicated) model and gets
the identical numbers, so there are **no collectives here at all** — nothing to
gather, nothing to broadcast, no chance of a rank divergence hanging the run. It
costs a redundant forward pass per rank, which against a few hundred images is
noise next to the training step it sits between.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

# Dataset key → the short prefix used in the metric name. Kept short because
# these land in W&B panels: ``val/dev/saco/mask/region_top1`` reads better than
# ``val/dev/saco_gold_metaclip_a/mask/region_top1`` and is stable if the split changes.
_DATASET_PREFIX = {
    "saco_gold": "saco",
    "visual_genome": "vg",
    "coco": "coco",
}


def _live_encoder(adapter, scaler, device: torch.device, *, label: str = "live"):
    """Wrap the *in-training* adapter + scaler as a dense-benchmark ``Encoder``.

    No checkpoint round-trip: the benchmark's :class:`~evaluation.dense.encoders.Encoder`
    is a thin inference surface over exactly the objects the task already holds, so
    the probe reads the live weights (including the current LoRA deltas and pool
    head). Its methods are all ``@torch.no_grad``.

    A trained OWL detection head is deliberately NOT attached: the dev probe scores
    region *recognition*, and attaching the head would route
    ``dense_patch_features`` through the per-token path and quietly change what is
    being measured mid-run. Detection has its own metrics.
    """
    from evaluation.dense.encoders import Encoder

    return Encoder(
        name=label,
        vlm=adapter.vlm,
        adapter=adapter,
        scaler=scaler,
        device=device,
        head=None,
        has_detection=False,
    )


def _probe_cfg(cfg: DictConfig, benchmarks) -> DictConfig:
    """The minimal config ``run_benchmarks`` needs, carved from the training config.

    ``viz_examples=0`` skips the per-task viz panels (they render PIL overlays —
    pure waste inside a training loop).
    """
    return OmegaConf.create({
        "path": OmegaConf.to_container(cfg.path, resolve=True),
        "benchmarks": OmegaConf.to_container(benchmarks, resolve=True),
        "limit": -1,          # each entry carries its own `limit`
        # The run's seed, read explicitly (no hidden default): every finetune config
        # sets it via base.yaml, so a missing key is a real misconfiguration and
        # should fail loudly rather than silently seeding the probe with 0. It only
        # affects benchmark entries that subsample (limit >= 0); the shipped dev
        # config runs limit=-1 and the VG shard is frozen, so it is inert there.
        "seed": int(cfg.seed),
        "viz_examples": 0,
    })


def evaluate_dense_val(
    adapter,
    scaler,
    cfg: DictConfig,
    accelerator,
    *,
    cache: dict,
) -> dict[str, float]:
    """Run the dev benchmark on the live model → ``{"val/dev/<ds>/<metric>": float}``.

    Reads ``cfg.eval.dense_val``::

        eval:
          dense_val:
            enabled: true
            benchmarks:               # standard dense-bench entries (validated)
              - dataset: saco_gold
                split: metaclip_a     # DEV domain — never report as a headline
                max_negatives: 20
                limit: 300
                tasks:
                  region_recognition: {source: box, mask_threshold: 0.25}

    Args:
        adapter: the live (unwrapped) finetune adapter.
        scaler: the live :class:`ContrastiveScaler` (so logits are the run's own
            calibration, not the base backbone's).
        cfg: the training config.
        accelerator: the run's Accelerator (used only for the device).
        cache: a per-task dict, persisted across epochs by the caller. Holds the
            loaded samples so the shard/annotation JSON is parsed **once per run**
            rather than at every eval.

    Returns:
        Flat metrics dict, or ``{}`` when the block is absent or disabled.
    """
    ev = cfg.get("eval") or {}
    dense = ev.get("dense_val") or {}
    if not bool(dense.get("enabled", False)):
        return {}
    benchmarks = dense.get("benchmarks")
    if not benchmarks or not len(benchmarks):
        raise ValueError(
            "eval.dense_val.enabled=true but `eval.dense_val.benchmarks` is empty — "
            "declare at least one dev benchmark entry (fail-fast: no hidden default)."
        )

    from evaluation.dense.config import validate_eval_config
    from evaluation.dense.runner import run_benchmarks

    probe = _probe_cfg(cfg, benchmarks)
    # Same validation the offline bench uses: unknown dataset/task, missing or
    # unknown option key → raise here, at the first eval, not after an epoch of
    # training. `encoders` is a dense-bench-only requirement (we supply the live
    # model), so stub it to satisfy the shared validator.
    probe_for_validation = OmegaConf.create(
        {**OmegaConf.to_container(probe, resolve=True),
         "encoders": {"base": ["live"], "finetuned": []}}
    )
    validate_eval_config(probe_for_validation)

    encoder = _live_encoder(adapter, scaler, accelerator.device)
    # Run the probe's forwards under the run's autocast, exactly as the in-store
    # ``evaluate()`` wraps ``inbatch_retrieval``. Without it, under
    # ``mixed_precision: bf16`` the live backbone is bf16 while the eval pixels are
    # fp32, and the very first forward (``patch_tokens``) dies with
    # "mat1 and mat2 must have the same dtype, but got BFloat16 and Float" — which is
    # what an early run hit at its step-0 eval. The dense-bench Encoder methods
    # are @torch.no_grad but NOT autocast-aware, so the caller supplies the context.
    # ``pixel_cache`` persists the decoded+resized pixel tensors across evals: the
    # transform is invariant (it depends only on the fixed image_size), so without
    # this every eval re-decodes ~1k JPEGs to feed the forwards. Only the ViT
    # forward (``tokens``) is recomputed, on the live weights. CPU-resident and
    # bounded by the dev image count — safe against the GPU-cache OOM the offline
    # bench guards against. Persisted on ``cache`` so it survives across evals.
    with accelerator.autocast():
        results = run_benchmarks(
            probe, [encoder],
            load=_memoising_loader(cache),
            pixel_cache=cache.setdefault("pixels", {}),
        )

    out: dict[str, float] = {}
    for res in results:
        prefix = _DATASET_PREFIX.get(res.dataset_key, res.dataset_key)
        # A task that fans out returns one row per variant (for example the seg
        # `modes`), and every row carries the SAME metric names. Without the
        # variant in the key they overwrite each other and `monitor` silently tracks
        # whichever row came last (i.e. the order of `modes:` in the YAML).
        scope = f"{prefix}/{res.variant}" if res.variant else prefix
        for metric, value in res.metrics.get(encoder.name, {}).items():
            key = f"val/dev/{scope}/{metric}"
            if key in out:
                # e.g. two benchmark entries for different SACo splits: both map to
                # the `saco` prefix, so one's numbers would land under the other's
                # name and the monitored value would be neither. Fail rather than
                # select a checkpoint on a silently blended metric.
                raise ValueError(
                    f"eval.dense_val: duplicate metric key {key!r} (task {res.task!r} "
                    f"on {res.dataset!r}) — two benchmark entries emit the same name, "
                    "so one would silently overwrite the other. Declare at most one "
                    f"entry per dataset ({sorted(_DATASET_PREFIX)})."
                )
            out[key] = float(value)

    # Composite selection metric: emitted as ``val/dev/mean``. The trainer takes
    # exactly ONE monitor key, so selecting on several dev sets at once (SACo
    # metaclip_a AND the VG shard) means combining them here.
    #
    # ``mean_of`` entries are either a metric key or a LIST of keys — a list is
    # averaged first and contributes one value to the outer mean. The default groups
    # by CAPABILITY into two ½-weighted axes: ``mean( mean(saco_reg, vg_reg),
    # mean(vg_attr, vg_cap) )`` — basic-level naming (both datasets) vs fine-grained
    # understanding (attributes + region↔phrase captions). So a checkpoint that wins
    # naming by overfitting cannot own the mean while understanding drifts. The
    # grouping IS the weighting and lives in config, not code — nesting is the only
    # knob. Fail-fast on a missing key or empty group: a typo must not silently
    # shrink the mean to the surviving keys.
    #
    # CONSTRAINT (not enforced): every leaf key in ``mean_of`` must be
    # higher-is-better, because the trainer maximises ``val/dev/mean``
    # (``monitor_mode: max``). Listing a lower-is-better metric (``neg_outrank_rate``,
    # a ``*_chance`` diagnostic) would push selection the wrong way on that axis.
    # The shipped ``conf/eval/dense_val/default.yaml`` lists only accuracies; keep it
    # that way. This is deliberately a documented constraint rather than a validated
    # one — the leaf key set is open (new probes add keys), so an allowlist would go
    # stale; config review is the check.
    mean_of = dense.get("mean_of")
    if mean_of:
        out["val/dev/mean"] = _nested_mean(mean_of, out)
    return out


def _nested_mean(spec, metrics: dict[str, float]) -> float:
    """Mean over ``spec``, where each entry is a metric key or a list (sub-mean).

    Every leaf must name a **higher-is-better** metric: the result is maximised by
    the trainer (``monitor_mode: max``). Not validated here — see the constraint note
    at the call site.
    """
    if not len(spec):
        raise ValueError(
            "eval.dense_val.mean_of: empty group — every group must average at "
            "least one metric key."
        )
    values = []
    for item in spec:
        if isinstance(item, str):
            if item not in metrics:
                raise KeyError(
                    f"eval.dense_val.mean_of lists {item!r} but the probe produced "
                    f"{sorted(metrics)} — fix the key; a silently smaller mean would "
                    "select checkpoints on a different metric than the config claims."
                )
            values.append(metrics[item])
        else:
            values.append(_nested_mean(item, metrics))   # a group: average it first
    return sum(values) / len(values)


def _memoising_loader(cache: dict):
    """A ``run_benchmarks(load=...)`` that parses each dataset once per run.

    The annotation JSONs do not change during training, but ``run_benchmarks``
    reloads them on every call — and it is called at every eval. Re-parsing the
    SACo JSON (25 MB) and the VG shard each time would cost more than the forward
    passes they feed. Only the loading is cached; the encoder forwards and every
    metric are recomputed, which is the entire point of the probe.
    """
    from evaluation.dense.config import DATASETS
    from evaluation.dense.runner import _load_benchmark

    samples: dict = cache.setdefault("samples", {})

    def load(bench, data_root: Path, *, default_limit: int, seed: int):
        key = DATASETS[str(bench["dataset"])].key(bench)
        if key not in samples:
            samples[key] = _load_benchmark(
                bench, data_root, default_limit=default_limit, seed=seed,
            )
            label, loaded, _ = samples[key]
            logger.info(
                "dev-val: loaded %s (%d images, %d instances) — cached for this run",
                label, len(loaded), sum(len(s.instances) for s in loaded),
            )
        return samples[key]

    return load
