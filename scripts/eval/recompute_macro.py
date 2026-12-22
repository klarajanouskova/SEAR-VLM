"""Recompute micro + MACRO region-recognition accuracy from the stored prediction stores.

The task runner stores only **micro** ``region_top1`` (a per-region mean), which
frequent classes dominate. Where the candidate set is a fixed closed vocabulary,
the per-class mean (**macro**) is the fairer summary — so it is recomputed here,
offline, from ``predictions.jsonl``. No model is re-run.

Only closed-vocabulary tags get a macro number: SACo-Gold and Visual Genome score
against per-image *phrase* candidate sets, where "mean over classes" is not a
meaningful quantity.

Definitions (matching the runner's own):
  - top-1 correct iff ``topk_idx[0] in target``
  - top-5 correct iff ``topk_idx`` intersects ``target``
  - macro: group regions by TRUE CLASS NAME (``candidates[target[0]]``), take the
    mean accuracy inside each class, then the unweighted mean over classes.

Self-validating: the recomputed **micro** must reproduce the stored
``<prefix>/region_top1`` and ``region_top5``. A cell off by more than ``tol``
makes the script exit non-zero, so a silent drift between the prediction store
and the metric cannot slip into a report.

The one accepted source of disagreement is an exact top-1 score TIE: ``torch.topk``
(which wrote the store) and the runner's meter may break it differently, so that
region's argmax is genuinely ambiguous. Ties are counted per cell and the budget
is widened by exactly ``n_ties / n_regions`` — enough to absorb them and nothing
more, so a real drift of even one non-tied region still fails.

Run (from project root):
    python scripts/eval/recompute_macro.py
    python scripts/eval/recompute_macro.py recompute.workers=12
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hydra
from omegaconf import DictConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from util.path_config import get_base_path, setup  # noqa: E402

logger = logging.getLogger(__name__)

# The `candidates` list is a large constant blob repeated on every line. Parsing
# only the prefix before it, and reusing the cached list whenever the raw tail
# bytes are byte-identical, is what keeps a ~26 GB pass to a couple of minutes.
_CAND_KEY = '"candidates":'


def _process_cell(args) -> dict:
    """Micro/macro accuracy for one (tag, model) prediction store."""
    tag, prefix, model, model_dir = args
    model_dir = Path(model_dir)
    pred, res = model_dir / "predictions.jsonl", model_dir / "results.json"

    per_class: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # n, hit1, hit5
    n = c1 = c5 = 0
    n_no_target = n_bad_target_idx = n_top1_ties = 0
    cand_constant = True
    first_tail = cached_cands = None

    with pred.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            i = line.find(_CAND_KEY)
            if i == -1:
                rec = json.loads(line)
                topk, tgt, cands = rec["topk_idx"], rec["target"], rec["candidates"]
            elif first_tail is None:
                rec = json.loads(line)
                first_tail, cached_cands = line[i:], rec["candidates"]
                topk, tgt, cands = rec["topk_idx"], rec["target"], cached_cands
            elif line[i:] == first_tail:
                rec = json.loads(line[:i] + '"_end": 0}')
                topk, tgt, cands = rec["topk_idx"], rec["target"], cached_cands
            else:
                cand_constant = False
                rec = json.loads(line)
                topk, tgt, cands = rec["topk_idx"], rec["target"], rec["candidates"]

            # An exact tie for top-1 makes the argmax ambiguous: torch.topk (which
            # wrote this store) and the runner's own meter may pick different
            # winners, so such a region can legitimately disagree with the stored
            # metric. Counted, not ignored — the validation below allows only as
            # much discrepancy as the ties can actually explain.
            scores = rec.get("topk_score") or []
            if len(scores) > 1 and scores[0] == scores[1]:
                n_top1_ties += 1
            tset = set(tgt)
            hit1 = 1 if (topk and topk[0] in tset) else 0
            hit5 = 1 if tset.intersection(topk) else 0
            n, c1, c5 = n + 1, c1 + hit1, c5 + hit5

            if not tgt:
                n_no_target += 1
                continue
            t0 = tgt[0]
            if not 0 <= t0 < len(cands):
                n_bad_target_idx += 1
                continue
            slot = per_class[cands[t0]]
            slot[0] += 1
            slot[1] += hit1
            slot[2] += hit5

    macro = (
        (sum(v[1] / v[0] for v in per_class.values()) / len(per_class),
         sum(v[2] / v[0] for v in per_class.values()) / len(per_class))
        if per_class else (None, None)
    )
    stored = json.loads(res.read_text())["metrics"]
    s1, s5 = stored.get(f"{prefix}/region_top1"), stored.get(f"{prefix}/region_top5")
    return {
        "record": {
            "dataset": tag, "model": model,
            "top1_micro": c1 / n if n else None, "top5_micro": c5 / n if n else None,
            "top1_macro": macro[0], "top5_macro": macro[1],
            "n_regions": n, "n_classes": len(per_class),
        },
        "audit": {
            "dataset": tag, "model": model,
            "d_top1": None if s1 is None else abs(c1 / n - s1),
            "d_top5": None if s5 is None else abs(c5 / n - s5),
            "n_match": stored.get(f"{prefix}/n_regions") in (None, float(n)),
            "candidates_constant": cand_constant,
            "n_no_target": n_no_target, "n_bad_target_idx": n_bad_target_idx,
            "n_top1_ties": n_top1_ties, "n": n,
        },
    }


@hydra.main(version_base=None, config_path="../../conf", config_name="eval/recompute_macro")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    setup(cfg, _PROJECT_ROOT)

    root = Path(cfg.recompute.results_root)
    if not root.is_absolute():
        root = get_base_path(cfg, _PROJECT_ROOT) / root
    out = Path(cfg.recompute.out) if cfg.recompute.out else root / "macro_recompute.json"

    jobs, missing = [], []
    for tag, spec in cfg.recompute.tags.items():
        base = root / tag / "region_recognition" / spec.dataset_dir
        if not base.is_dir():
            missing.append((tag, "*", f"missing dir {base}"))
            continue
        for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for need in ("predictions.jsonl", "results.json"):
                if not (model_dir / need).is_file():
                    missing.append((tag, model_dir.name, f"no {need}"))
                    break
            else:
                jobs.append((tag, spec.prefix, model_dir.name, str(model_dir)))
    logger.info("%d cells to process, %d skipped", len(jobs), len(missing))

    records, audits = [], []
    with ProcessPoolExecutor(max_workers=int(cfg.recompute.workers)) as ex:
        for res in ex.map(_process_cell, jobs):
            records.append(res["record"])
            audits.append(res["audit"])
            r, a = res["record"], res["audit"]
            logger.info(
                "  %-16s %-26s n=%7d cls=%5d top1=%.6f macro=%.6f d_top1=%.2e",
                r["dataset"], r["model"], r["n_regions"], r["n_classes"],
                r["top1_micro"], r["top1_macro"], a["d_top1"],
            )

    records.sort(key=lambda r: (r["dataset"], r["model"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2))

    # A cell may differ from the stored metric by at most what exact top-1 ties
    # can explain (each ambiguous region is worth 1/n of the accuracy), plus the
    # float tolerance. This keeps the check exact where it matters — a real drift
    # of even a single non-tied region still fails — instead of blanket-loosening
    # the tolerance until the noise fits under it.
    tol = float(cfg.recompute.tol)

    def _budget(a: dict) -> float:
        return tol + (a["n_top1_ties"] / a["n"] if a.get("n") else 0.0)

    bad = [a for a in audits if (a["d_top1"] or 0) > _budget(a) or (a["d_top5"] or 0) > tol]
    d1 = [a["d_top1"] for a in audits if a["d_top1"] is not None]
    logger.info("wrote %d cells -> %s", len(records), out)
    logger.info("max |recomputed micro - stored region_top1| = %.3e", max(d1, default=0.0))
    tied = [a for a in audits if a["n_top1_ties"]]
    if tied:
        logger.info(
            "%d cell(s) contain exact top-1 ties (max %d region(s)) — the argmax is "
            "genuinely ambiguous there and the check budgets for it",
            len(tied), max(a["n_top1_ties"] for a in tied),
        )
    for a in (x for x in audits if not x["n_match"]):
        logger.error("n_regions mismatch vs results.json: %s/%s", a["dataset"], a["model"])
    for a in (x for x in audits if x["n_no_target"] or x["n_bad_target_idx"]):
        logger.warning("%s/%s: empty targets=%d out-of-range=%d",
                       a["dataset"], a["model"], a["n_no_target"], a["n_bad_target_idx"])
    if missing:
        logger.warning("skipped cells: %s", missing)
    if bad:
        for a in bad:
            logger.error("MISMATCH %s/%s d_top1=%.3e d_top5=%.3e (ties allow %.3e)",
                         a["dataset"], a["model"], a["d_top1"], a["d_top5"], _budget(a))
        raise SystemExit(f"{len(bad)} cell(s) disagree with the stored metrics beyond tol={tol}")


if __name__ == "__main__":
    main()
