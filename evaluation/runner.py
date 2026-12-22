"""Task-based evaluation runner.

``run_eval(cfg)`` evaluates one model on one task across every dataset that
supports it: dataset specs live under ``cfg.datasets`` (the
``conf/eval/dataset/`` group), each declaring the tasks it supports and its
per-task options. ``cfg.datasets_filter`` narrows the sweep to an explicit
list — requesting a (dataset, task) pair the spec doesn't support is a hard
error, not a silent skip.

Results land in one consistent layout::

    <path.out>/<out_subdir>/<task>/<dataset>/<model.label>/results.json
    <path.out>/<out_subdir>/<task>/<dataset>/<model.label>/cfg.yaml

``limit=N`` runs write under a ``limit<N>/`` subdir of the model-label dir
instead, so a smoke never overwrites a full run's results.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from evaluation.model_loading import load_eval_model
from evaluation.predictions import (
    PredictionsMeta,
    PredictionsStore,
    is_lossless,
    model_fingerprint,
    stable_hash,
)
from evaluation.tasks import TASKS
from evaluation.tasks.base import (
    make_result,
    recompute_task_metrics,
    validate_task_options,
)

logger = logging.getLogger(__name__)


def select_datasets(cfg: DictConfig, task_name: str) -> list[str]:
    """Dataset spec names to run for ``task_name``.

    Config order when unfiltered; ``cfg.datasets_filter`` order when set.
    """
    supporting = [
        name for name, spec in cfg.datasets.items() if task_name in (spec.tasks or {})
    ]
    wanted = cfg.get("datasets_filter")
    if wanted is None:
        if not supporting:
            raise ValueError(f"No dataset spec supports task {task_name!r}.")
        return supporting
    wanted = [str(w) for w in wanted]
    for name in wanted:
        if name not in cfg.datasets:
            raise ValueError(
                f"Unknown dataset spec {name!r}; available: {sorted(cfg.datasets)}"
            )
        if name not in supporting:
            raise ValueError(
                f"Dataset {name!r} does not support task {task_name!r} "
                f"(supports: {sorted(cfg.datasets[name].tasks or {})})."
            )
    return wanted


def _eval_one(task, task_name, model, ds_name, spec, cfg, out_dir, *,
              store_enabled: bool, store_fresh: bool, store_topk: int, mfp) -> dict:
    """Evaluate one (task, dataset). Reuses a matching LOSSLESS prediction store to
    skip the model when ``predictions.fresh`` is off; otherwise runs the model and
    writes the store (top-k scores + target per image). Returns the result dict."""
    logger.info("evaluating %s/%s ...", task_name, ds_name)
    if not store_enabled:
        return task.run(model, ds_name, spec, cfg)

    cfp = stable_hash({
        "spec": OmegaConf.to_container(spec, resolve=True),
        "resize_mode": str(cfg.get("resize_mode", "")),
    })
    run_meta = PredictionsMeta(
        kind=getattr(task, "PREDICTIONS_KIND", "task_based"), task=task_name,
        dataset=ds_name, split=str(spec.split), model=mfp, topk=store_topk,
        n_candidates=0, target_kind="single",  # both refined post-run from records
        limit=int(cfg.limit), seed=int(cfg.seed), config_fingerprint=cfp,
    )
    store = PredictionsStore(out_dir)

    # Reuse a matching store — but only a LOSSLESS one, so the recomputed metrics
    # are identical to a model run (a truncated top-k would silently change
    # full-vocab metrics). Falls through to a model run otherwise.
    if store.reusable_for(run_meta, fresh=store_fresh):
        records, stored_meta = store.load()
        if is_lossless(stored_meta):
            metrics, n = recompute_task_metrics(records, stored_meta, spec, cfg)
            prior = out_dir / "results.json"
            score_space = (json.loads(prior.read_text()).get("score_space", "cosine")
                           if prior.exists() else "cosine")
            logger.info("reused prediction store %s — recomputed metrics, skipped model", out_dir)
            return make_result(task, ds_name, model, spec, cfg,
                               n_images=n, score_space=str(score_space), metrics=metrics)
        logger.info("prediction store %s is top-k truncated (lossy); running the model", out_dir)

    records: list = []
    result = task.run(model, ds_name, spec, cfg, records=records)
    run_meta.n_candidates = (
        records[0].n_candidates if records and records[0].candidates is None else 0
    )
    run_meta.target_kind = (
        "multi" if records and isinstance(records[0].target, list) else "single"
    )
    store.write(records, run_meta)
    return result


def run_eval(cfg: DictConfig) -> dict[str, dict]:
    """Run ``cfg.task`` over the selected dataset specs; save + return results."""
    task_name = str(cfg.task)
    if task_name not in TASKS:
        raise ValueError(f"Unknown task {task_name!r}; available: {sorted(TASKS)}")
    if task_name not in cfg.tasks_cfg:
        raise ValueError(
            f"No task config composed for {task_name!r} "
            f"(tasks_cfg has: {sorted(cfg.tasks_cfg)})."
        )
    selected = select_datasets(cfg, task_name)
    logger.info("task=%s datasets=%s", task_name, selected)
    # Config validation before the (slow) model load: unknown spec option
    # keys are typos, not extension points.
    for ds_name in selected:
        validate_task_options(TASKS[task_name], cfg.datasets[ds_name], ds_name, task_name)

    model = load_eval_model(cfg)
    task = TASKS[task_name]()
    if not task.supports(model):
        raise ValueError(
            f"Task {task_name!r} does not support model {model.label!r} "
            "(EvalTask.supports returned False)."
        )
    out_base = Path(cfg.path.out) / str(cfg.out_subdir) / task_name

    # Per-image prediction store settings + the model fingerprint (constant across
    # this run's datasets — same weights). See evaluation/predictions.py.
    # Absent node => off (real runs get it from conf/eval/run.yaml, enabled: true).
    pcfg = cfg.get("predictions", {}) or {}
    store_enabled = bool(pcfg.get("enabled", False)) and getattr(task, "SUPPORTS_PREDICTIONS", False)
    store_fresh = bool(pcfg.get("fresh", False))
    store_topk = int(pcfg.get("topk", 20))
    mfp = None
    if store_enabled:
        mc = cfg.model
        mfp = model_fingerprint(
            label=model.label, kind=str(mc.kind), backbone=mc.get("backbone"),
            recipe=mc.get("recipe"), ckpt_dir=mc.get("ckpt_dir"),
            content_hash=bool(pcfg.get("content_hash", True)),
        )

    results: dict[str, dict] = {}
    for ds_name in selected:
        spec = cfg.datasets[ds_name]
        out_dir = out_base / ds_name / model.label
        if int(cfg.limit) > 0:
            out_dir = out_dir / f"limit{int(cfg.limit)}"
        out_dir.mkdir(parents=True, exist_ok=True)

        result = _eval_one(
            task, task_name, model, ds_name, spec, cfg, out_dir,
            store_enabled=store_enabled, store_fresh=store_fresh,
            store_topk=store_topk, mfp=mfp,
        )
        results[ds_name] = result

        (out_dir / "results.json").write_text(json.dumps(result, indent=2))
        OmegaConf.save(cfg, out_dir / "cfg.yaml", resolve=True)
        logger.info("wrote %s", out_dir / "results.json")

    _print_summary(results)
    return results


def _print_summary(results: dict[str, dict]) -> None:
    for ds_name, result in results.items():
        print(f"\n== {result['task']}/{ds_name}  model={result['model']} "
              f"split={result['split']}  n={result['n_images']} "
              f"score_space={result['score_space']}")
        for key in sorted(result["metrics"]):
            print(f"  {key:28s} {result['metrics'][key]:.4f}")
