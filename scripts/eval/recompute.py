"""Recompute task metrics from a per-image prediction store — WITHOUT the model.

Fast subset evaluation / metric recompute / provenance inspection over a
``predictions.jsonl`` written by ``scripts/eval/run.py`` (evaluation/predictions.py).
The store's sibling ``cfg.yaml`` supplies the metric config + dataset spec, so the
recompute uses the SAME metrics as the original run.

    python scripts/eval/recompute.py store_dir=<out>/eval/classification/imagenet/<label>
    python scripts/eval/recompute.py store_dir=<...> subset=/path/to/ids.txt
    python scripts/eval/recompute.py store_dir=<...> 'subset=[/data/a.jpg,/data/b.jpg]' save=true

Metrics are EXACT only when the store is lossless (topk >= n_candidates); a
truncated top-k reconstructs the un-stored class scores as -inf, so only rank /
top-k metrics stay correct (a warning is logged).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from evaluation.predictions import PredictionsStore, is_lossless
from evaluation.tasks.base import recompute_task_metrics

logger = logging.getLogger(__name__)


def _load_subset(subset) -> list[str] | None:
    """``subset`` is a path to a file of ids (one per line), an explicit list, or
    a single id string. ``None`` means every record."""
    if subset is None:
        return None
    if isinstance(subset, str):
        p = Path(subset)
        if p.exists():
            return [line.strip() for line in p.read_text().splitlines() if line.strip()]
        return [subset]
    return [str(s) for s in subset]


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/recompute")
def main(cfg: DictConfig) -> None:
    store_dir = Path(str(cfg.store_dir))
    store = PredictionsStore(store_dir)
    if not store.exists():
        raise FileNotFoundError(
            f"no prediction store at {store_dir} "
            f"(need {store.jsonl_path.name} + {store.meta_path.name})"
        )
    records, meta = store.load()

    cfg_path = store_dir / "cfg.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"{cfg_path} not found — the original run's config supplies the metric "
            "spec; recompute cannot proceed without it."
        )
    run_cfg = OmegaConf.load(cfg_path)
    spec = run_cfg.datasets[meta.dataset]

    subset = _load_subset(cfg.get("subset"))
    if not is_lossless(meta):
        logger.warning(
            "store is top-k truncated (topk=%d < n_candidates=%d) — only rank / "
            "top-k metrics are exact", meta.topk, meta.n_candidates,
        )
    metrics, n = recompute_task_metrics(records, meta, spec, run_cfg, subset=subset)

    out = {
        "task": meta.task, "dataset": meta.dataset,
        "model": meta.model.get("label"), "model_hash": meta.model.get("hash"),
        "n_images": n, "subset": subset is not None, "lossless": is_lossless(meta),
        "git": meta.git, "metrics": metrics,
    }
    print(json.dumps(out, indent=2))
    if bool(cfg.get("save", False)):
        dest = Path(str(cfg.out)) if cfg.get("out") else store_dir / "results_recomputed.json"
        dest.write_text(json.dumps(out, indent=2))
        logger.info("wrote %s", dest)


if __name__ == "__main__":
    main()
