"""Dense / region / OWL benchmark over the declared task×dataset matrix.

Compares base SigLIP2 backbones against finetuned checkpoints on the benchmarks
declared in ``cfg.benchmarks`` (schema and dataset→task support matrix in
:mod:`evaluation.dense.config`) and writes a self-contained HTML report with
metrics and visualizations.

Run::

    python scripts/eval/dense_bench.py
    python scripts/eval/dense_bench.py limit=25 models.device=cuda
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from util.path_config import report_out_dir, setup
from util.torch_compat import cap_gpu_memory

from finetune.release import resolve_checkpoint

from evaluation.dense.config import validate_eval_config
from evaluation.dense.encoders import (
    build_base_encoder,
    build_finetuned_encoder,
    load_finetune_cfg,
)
from evaluation.dense.localizers import build_localizers
from evaluation.dense.predictions_sink import DenseBenchPredictions, config_fingerprint
from evaluation.dense.report import write_report
from evaluation.dense.results import TaskResult
from evaluation.dense.runner import run_benchmarks
from evaluation.dense.trunk_sharing import assign_trunk_keys

logger = logging.getLogger(__name__)


def _print_results(results: list[TaskResult]) -> None:
    for r in results:
        tm = f"  ({r.seconds:.1f}s)" if r.seconds > 0 else ""
        print(f"\n[{r.task}] {r.dataset}{tm}")
        for enc, m in r.metrics.items():
            flat = "  ".join(f"{k}={v:.4f}" for k, v in m.items())
            print(f"  {enc:28s} {flat}")


def _summarize_cfg(ft_cfg: DictConfig, run_dir: str) -> str:
    """One-line training-config summary for a finetuned column (shown in report)."""
    sel = lambda p: OmegaConf.select(ft_cfg, p, default=None)
    parts: list[str] = []
    if (bb := sel("models.default_backbone")):
        parts.append(str(bb))
    if (ad := sel("adapter.name")):
        k = sel("adapter.kwargs") or {}
        if "r" in k:
            parts.append(f"{ad}(r{k.get('r')}/α{k.get('alpha')}/last{k.get('num_last_layers')}"
                         f"/map_head={k.get('map_head')})")
        else:
            parts.append(str(ad))
    if sel("owl") is not None:
        parts.append(f"OWL detector · semantic={sel('owl.semantic_variant')} · "
                     f"label={sel('owl.label_source')}")
    elif str(sel("task.name")) == "region_contrastive":
        src = sel("text.source") or "template"
        if bool(sel("data.include_global") or False):
            g = f"global w={sel('data.global_loss_weight')}"
        else:
            g = "no global term"
        parts.append(f"region-pool contrastive · caption={src} · {g}")
    if (ep := sel("epochs")) is not None:
        parts.append(f"{ep} epochs")
    if run_dir:
        parts.append(f"ckpt={run_dir}")
    return " · ".join(parts)


def _build_encoders(cfg: DictConfig, device: torch.device) -> tuple[list, list[dict], object]:
    """Build every declared encoder column from ``cfg.encoders``.

    Returns ``(encoders, model_configs, owlv2_detector)`` — model_configs is a
    per-column ``{"label", "config"}`` list documenting each model's setup; the
    OWLv2 reference detector (if enabled) is returned separately because it is
    merged as an extra column of the detection table, not a full encoder.
    """
    ecfg = cfg.encoders
    encoders: list = []
    model_configs: list[dict] = []
    for b in ecfg.base or []:
        logger.info("Building base encoder %s (%s)…", b.label, b.backbone)
        encoders.append(build_base_encoder(cfg, device, backbone=str(b.backbone), label=str(b.label)))
        model_configs.append({"label": str(b.label),
                              "config": f"{b.backbone} · off-the-shelf (no finetuning)"})

    for m in ecfg.finetuned or []:
        ckpt_dir = resolve_checkpoint(m.ckpt_dir, str(m.ckpt_subdir))
        overrides = [f"models.device={cfg.models.device}"] + [str(o) for o in m.get("overrides", [])]
        # WiSE-FT column: `wise_ft: {alpha: 0.5}` on the entry interpolates this
        # checkpoint with its own base backbone at that alpha (alpha=1 == the
        # plain finetuned load; alpha=0 == the base backbone). A sweep is just
        # several entries pointing at the same ckpt with different alphas.
        wf = m.get("wise_ft")
        alpha = float(wf.alpha) if wf is not None else None
        try:
            logger.info("Rebuilding %s from %s (%s) overrides=%s wise_ft_alpha=%s…",
                        m.label, m.config_name, ckpt_dir, m.get("overrides", []), alpha)
            ft_cfg = load_finetune_cfg(
                _PROJECT_ROOT / "conf", str(m.config_name), cfg.path, overrides=overrides,
            )
            encoders.append(build_finetuned_encoder(
                ft_cfg, ckpt_dir, device, label=str(m.label), wise_ft_alpha=alpha))
            summary = _summarize_cfg(ft_cfg, Path(str(m.ckpt_dir)).name)
            if alpha is not None:
                summary += f" · WiSE-FT α={alpha:g}"
            model_configs.append({"label": str(m.label), "config": summary})
        except FileNotFoundError as exc:
            # Only a MISSING checkpoint is tolerable in a multi-model report;
            # anything else (shape mismatch from a bad override, corrupt
            # weights, config typos — RuntimeError/KeyError) must crash loudly
            # rather than silently omit a requested column.
            logger.warning("Skipping finetuned model %s: %s", m.label, exc)

    # Off-the-shelf OWLv2 as a per-token DENSE encoder (zero-shot segmentation
    # column). Appended to `encoders`; capability filtering keeps it out of the
    # region/detection/global tasks it has no heads for.
    oscfg = ecfg.get("owlv2_seg")
    if oscfg is not None and bool(oscfg.get("enabled", False)):
        from evaluation.dense.zeroshot_segmentation.owlv2_encoder import build_owlv2_seg_encoder
        cache_dir = cfg.models.get("cache_dir") or str(cfg.path.ckpt)
        logger.info("Building OWLv2 per-token seg encoder: %s", oscfg.model_id)
        os_enc = build_owlv2_seg_encoder(
            str(oscfg.model_id), device, label=str(oscfg.label),
            cache_dir=str(cache_dir), image_size=int(oscfg.get("image_size", 960)),
        )
        encoders.append(os_enc)
        model_configs.append({"label": str(oscfg.label),
                              "config": f"{oscfg.model_id} · off-the-shelf OWLv2 · per-patch dense "
                                        f"(class_head.dense0 ↔ text_projection) · {os_enc.image_size}px / "
                                        f"{os_enc.grid_size}² grid · square-resized (warp)"})

    # Off-the-shelf OWLv2 reference detector — an extra detection-table column.
    owlv2 = None
    ocfg = ecfg.get("owlv2_detector")
    if ocfg is not None and bool(ocfg.get("enabled", False)):
        from evaluation.dense.detection.owlv2_ref import build_owlv2_reference
        logger.info("Loading OWLv2 reference: %s", ocfg.model_id)
        cache_dir = cfg.models.get("cache_dir") or str(cfg.path.ckpt)
        owlv2 = build_owlv2_reference(str(ocfg.model_id), device, label=str(ocfg.label),
                                      cache_dir=str(cache_dir))
        model_configs.append({"label": str(ocfg.label),
                              "config": f"{ocfg.model_id} · off-the-shelf OWLv2 detector (reference)"})
    return encoders, model_configs, owlv2


def _model_fingerprints(cfg: DictConfig, encoders: list) -> dict[str, dict]:
    """``{encoder label: model_fingerprint(...)}`` for the prediction-store metas.

    Mirrors ``_build_encoders``' own view of the config: a base column is
    identified by its backbone, a finetuned one by its checkpoint directory
    (whose weight files are hashed, so a store cannot be silently reused across
    a retrained checkpoint). Encoders present at runtime but absent from the
    config — the duck-typed extras — fall back to a label-only descriptor.
    """
    from evaluation.predictions import model_fingerprint

    ecfg = cfg.encoders
    out: dict[str, dict] = {}
    for b in ecfg.base or []:
        out[str(b.label)] = model_fingerprint(
            label=str(b.label), kind="base", backbone=str(b.backbone), content_hash=False,
        )
    for m in ecfg.finetuned or []:
        out[str(m.label)] = model_fingerprint(
            label=str(m.label), kind="finetuned", recipe=str(m.config_name),
            ckpt_dir=resolve_checkpoint(m.ckpt_dir, str(m.ckpt_subdir)), content_hash=True,
        )
    for enc in encoders:
        out.setdefault(enc.name, model_fingerprint(
            label=enc.name, kind="dense_bench_encoder", content_hash=False,
        ))
    return out


def _apply_benchmarks_filter(cfg: DictConfig) -> None:
    """Keep only benchmark entries whose ``dataset`` matches ``cfg.benchmarks_filter``.

    Enables one-config, N-shard job-array runs: submit the same config N times,
    each with ``benchmarks_filter=[<dataset>]``, and each task processes only its
    slice — no per-shard config file, no drift. Absent or empty filter = no-op.
    """
    filt = cfg.get("benchmarks_filter", None)
    if filt is None:
        return
    keep = set(str(x) for x in filt)
    if not keep:
        return
    cfg.benchmarks = [b for b in cfg.benchmarks if str(b["dataset"]) in keep]
    if not cfg.benchmarks:
        raise ValueError(
            f"benchmarks_filter={sorted(keep)} matched no benchmark entry. "
            f"Available datasets in this config: "
            f"{sorted({str(b['dataset']) for b in cfg.get('benchmarks', [])})}"
        )


def _apply_sam_chunk_size_override(cfg: DictConfig) -> None:
    """Cap every benchmark entry's ``sam_chunk_size`` at ``cfg.sam_chunk_size_override``.

    SAM3 replicates vision features per prompt so peak memory scales linearly
    with the chunk. The bench's per-entry defaults were tuned for H200 (~141 GB);
    on a 32 GB V100 that OOMs at the very first detector_recognition forward.
    Rather than fork the config, the launch command sets this knob (e.g. 4) and
    both ``region_recognition`` and ``detector_recognition`` entries pick it up.

    None/absent: no-op. Applies only where a chunk size is already declared —
    entries that never set one (any task variant without the SAM3 field) are
    left untouched, so the walk is safe to run on every config.
    """
    override = cfg.get("sam_chunk_size_override", None)
    if override is None:
        return
    override = int(override)
    changed = 0
    for bench in cfg.benchmarks:
        tasks = bench.get("tasks", {})
        for task_name, opts in tasks.items():
            if opts is None or "sam_chunk_size" not in opts:
                continue
            if int(opts["sam_chunk_size"]) > override:
                opts["sam_chunk_size"] = override
                changed += 1
    if changed:
        logger.info(
            "sam_chunk_size_override=%d applied to %d benchmark task(s) (V100 memory guard).",
            override, changed,
        )


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"), config_name="eval/dense_bench")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)
    _apply_benchmarks_filter(cfg)
    _apply_sam_chunk_size_override(cfg)
    validate_eval_config(cfg)  # fail-fast before any model is built
    if not bool(cfg.get("cudnn_enabled", True)):
        # V100: SigLIP2 / OWLv2 patch-embed conv2d throws a cuDNN "no engine"
        # error; disabling cuDNN is free for a ViT and sidesteps it.
        torch.backends.cudnn.enabled = False
    # Shared GPUs: bound our slice so a long benchmark does not starve the
    # other users on the card. Leave unset when the GPU is exclusive.
    cap_gpu_memory(cfg.get("gpu_mem_cap_gb", None))
    device = torch.device(cfg.models.device)

    encoders, model_configs, owlv2 = _build_encoders(cfg, device)
    logger.info("Encoders: %s", [e.name for e in encoders])

    # Columns whose frozen ViT trunk is PROVABLY bit-identical (e.g. an
    # off-the-shelf backbone next to a pooling-head-only finetune of it) can
    # share one token cache entry: one ViT forward per image instead of one per
    # column, and one copy of the fp32 tokens instead of one per column. Purely a
    # performance change — the gate refuses unless every trunk tensor is equal
    # AND a probe forward is bit-identical, so no metric can move. Opt-in; see
    # the `share_trunk` knob doc in conf/eval/dense_bench.yaml.
    if bool(cfg.get("share_trunk", False)):
        assign_trunk_keys(encoders)

    # SAM3 / OWLv2-grounding are only loaded when some benchmark task actually
    # requests them (predicted region_source, or detector_recognition) — see
    # evaluation.dense.localizers.requested_localizers. Most configs (the
    # existing dense_bench*.yaml) request neither, so this is a no-op for them.
    localizers = build_localizers(cfg, device)
    if localizers.has_sam3:
        logger.info("SAM3 localizer loaded (%s)", cfg.encoders.sam3.model_id)
    if localizers.has_owlv2:
        logger.info("OWLv2 grounding localizer loaded (%s)", cfg.encoders.owlv2_grounding.model_id)

    # Write into the shared per-user report tree (cfg.path.report/<user>/...),
    # the single source of truth every other generator + the report index use.
    # Resolved BEFORE run_benchmarks so a `save_failures: true` config can pass
    # the per-instance JSONL sidecar dir straight into the task runners (see
    # evaluation.dense.failures / the `save_failures` knob doc in
    # conf/eval/dense_bench.yaml).
    out_dir = report_out_dir(cfg, str(cfg.out_subdir), _PROJECT_ROOT)
    save_failures_dir = out_dir / "failures" if bool(cfg.get("save_failures", False)) else None

    # Persistent detector-prediction store (shareable, validated by candidate
    # hash + thresholds) — the L2 behind the run-wide PredictedRegionCache. The
    # SAME store the detector precompute
    # fills, read through the SAME cached_* entry points, so precompute and eval
    # cannot diverge. ON by default; only consulted when the config actually
    # requests detector work (== some localizer was built), so GT-only configs
    # never care. A missing/empty tree then FAILS FAST with the precompute
    # command (open_populated) — silently burning hours of live SAM3 sweeps is
    # the surprise the store exists to prevent. use_prediction_store=false is
    # the explicit opt-out for a knowing live run.
    detection_store = None
    if bool(cfg.use_prediction_store) and (localizers.has_sam3 or localizers.has_owlv2):
        from localization.detection_store import DetectionStore
        detection_store = DetectionStore.open_populated(
            Path(str(cfg.path.predictions)) / "localization", Path(str(cfg.path.data)),
        )
        logger.info("Prediction store: %s", detection_store.root)

    # Per-image record sink. dense_bench runs a whole matrix (entry x task x
    # variant x encoder) in one process and otherwise persists only the aggregate
    # metrics.json, so without this every number below the mean dies with the job.
    # One store per cell, in the SAME format scripts/eval/run.py writes, so
    # recompute.py reads them with no special-casing.
    predictions = None
    if bool(cfg.get("save_predictions", False)):
        predictions = DenseBenchPredictions(
            out_dir / "predictions", topk=int(cfg.get("predictions_topk", 5)),
            limit=int(cfg.limit), seed=int(cfg.seed),
            config_fingerprint=config_fingerprint(cfg),
        )

    all_results = run_benchmarks(
        cfg, encoders, owlv2=owlv2, localizers=localizers, save_failures_dir=save_failures_dir,
        detection_store=detection_store, predictions=predictions,
    )
    _print_results(all_results)

    if predictions is not None:
        logger.info("%s", predictions.summary())
        written = predictions.flush(model_desc=_model_fingerprints(cfg, encoders))
        logger.info("Per-image predictions: %d store(s) under %s",
                    len(written), out_dir / "predictions")

    meta = {
        "encoders": ", ".join(e.name for e in encoders),
        "device": str(cfg.models.device),
        "images_per_dataset": int(cfg.limit),
    }
    report_path = write_report(all_results, out_dir, meta, model_configs)
    logger.info("Report written to %s", report_path)
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
