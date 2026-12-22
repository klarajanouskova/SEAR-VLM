"""Recompute region-recognition metrics from the prediction store — NO GPU.

Every row of ``scripts/eval/alphaclip_region.py`` writes a per-region
:mod:`evaluation.predictions` store (top-k candidates + the per-image candidate
set + the admissible target columns). This reads those back and recomputes
micro/macro top-1/5/10, so metric questions ("what is this in MACRO?", "how does
it look on a subset?") never need the model again.

    python scripts/eval/alphaclip_region_recompute.py \
        store_root=<report root>/<user>/alphaclip_region/predictions
    python scripts/eval/alphaclip_region_recompute.py store_root=... 'datasets=[coco]'

EXACT for rank metrics as long as the stored k covers the requested top-k
(k=10 by default, so top-1/5/10 are exact even though the store is truncated).
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup


def _metrics(records, ks=(1, 5, 10)) -> dict:
    """Micro + macro top-k from stored records (targets are column indices)."""
    per_class: dict[str, list] = {}
    micro = {k: 0 for k in ks}
    n = 0
    for rec in records:
        gt = set(rec.target if isinstance(rec.target, list) else [rec.target])
        if not gt:
            continue
        n += 1
        label = rec.extra.get("label", "?")
        e = per_class.setdefault(label, {k: 0 for k in ks} | {"tot": 0})
        e["tot"] += 1
        for k in ks:
            hit = int(any(i in gt for i in rec.topk_idx[:k]))
            micro[k] += hit
            e[k] += hit
    if not n:
        return {}
    out = {f"top{k}_micro": micro[k] / n for k in ks}
    for k in ks:
        out[f"top{k}_macro"] = sum(e[k] / e["tot"] for e in per_class.values()) / len(per_class)
    out["n_regions"] = n
    out["n_classes"] = len(per_class)
    # A stored k smaller than the requested k would silently under-count.
    out["exact_up_to_k"] = min((len(r.topk_idx) for r in records), default=0)
    return out


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/alphaclip_region_recompute")
def main(cfg: DictConfig) -> None:
    from evaluation.predictions import PredictionsStore

    # Loads cfg.path (the default store_root reads ${path.report}) and registers
    # the ${sear_user:} resolver.
    setup(cfg, _PROJECT_ROOT)

    root = Path(str(cfg.store_root))
    wanted = None if cfg.get("datasets") is None else {str(d) for d in cfg.datasets}
    # Walk recursively: stores are nested <run_tag>/<dataset>/<row>, but older
    # trees are <dataset>/<row> — deriving both from the jsonl's own path keeps
    # this working either way.
    by_ds: dict[str, list[Path]] = {}
    for jsonl in sorted(root.rglob("predictions.jsonl")):
        row_dir = jsonl.parent
        by_ds.setdefault(row_dir.parent.name, []).append(row_dir)
    if not by_ds:
        raise SystemExit(f"no predictions.jsonl found under {root}")
    for ds, row_dirs in sorted(by_ds.items()):
        if wanted is not None and ds not in wanted:
            continue
        print(f"\n== {ds} ==")
        print(f"{'row':<17}{'top1':>8}{'top5':>8}{'top1_mac':>10}{'top5_mac':>10}{'regions':>9}")
        for row_dir in sorted(row_dirs):
            store = PredictionsStore(row_dir)
            if not store.exists():
                continue
            records, _meta = store.load()
            m = _metrics(records)
            if not m:
                continue
            print(f"{row_dir.name:<17}{m['top1_micro']:>8.4f}{m['top5_micro']:>8.4f}"
                  f"{m['top1_macro']:>10.4f}{m['top5_macro']:>10.4f}{m['n_regions']:>9}")


if __name__ == "__main__":
    main()
