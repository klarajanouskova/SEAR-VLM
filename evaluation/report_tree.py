"""Comparison report over the task-based eval results tree.

The eval runner writes one ``results.json`` per ``(task, dataset, model)``
(``<path.out>/<out_subdir>/<task>/<dataset>/<model label>/``). This module
renders N accumulated runs into one multi-column HTML report — the report
layer the dense-bench mega-run used to provide in-process, now decoupled:
run models one at a time (different nodes, different days), then build the
comparison from whatever the tree holds.

Column comparability is checked, not assumed: rows are grouped per
``(task, dataset)``, and columns whose ``(split, n_images, seed, limit)``
context differs from the first column's get a visible caveat — a limit=50
smoke next to a full run must not read as a fair comparison.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from util import html_kit as K

logger = logging.getLogger(__name__)

#: Context keys that must match across columns for a fair comparison.
_CONTEXT_KEYS = ("split", "n_images", "seed", "limit")


@dataclass
class RunResult:
    """One parsed ``results.json`` + where it came from."""

    path: Path
    task: str
    dataset: str
    model: str
    limited: bool                 # sat under a limit<N>/ subdir
    payload: dict

    @property
    def metrics(self) -> dict[str, float]:
        return self.payload["metrics"]

    @property
    def context(self) -> tuple:
        return tuple(self.payload.get(k) for k in _CONTEXT_KEYS)

    @property
    def column_label(self) -> str:
        limit = int(self.payload.get("limit", 0))
        return f"{self.model} (limit{limit})" if self.limited and limit else self.model


def collect_results(
    root: Path, *, include_limited: bool = False,
    tasks: list[str] | None = None,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
) -> list[RunResult]:
    """Parse every ``results.json`` under ``root`` (``<task>/<dataset>/<model>/``).

    ``include_limited`` also picks up ``limit<N>/`` smoke runs (labelled as
    such in the report). The optional filters narrow by directory name; an
    empty result is an error — a report of nothing is a silent failure mode.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"results root not found: {root}")
    out: list[RunResult] = []
    # Tag each path with its limited-ness from the GLOB that matched it — the
    # two globs are disjoint by depth (a real smoke run is one directory deeper:
    # ``<model>/limit<N>/results.json``). Re-inferring from the directory name
    # would misread a normal model whose label starts with "limit" (e.g.
    # ``limit_sweep``) as a smoke run and climb one level too far, mislabelling
    # its task/dataset/model.
    tagged = [(p, False) for p in sorted(root.glob("*/*/*/results.json"))]
    if include_limited:
        tagged += [(p, True) for p in sorted(root.glob("*/*/*/limit*/results.json"))]
    for path, limited in tagged:
        model_dir = path.parent.parent if limited else path.parent
        task, dataset, model = model_dir.parts[-3], model_dir.parts[-2], model_dir.parts[-1]
        if tasks and task not in tasks:
            continue
        if datasets and dataset not in datasets:
            continue
        if models and model not in models:
            continue
        payload = json.loads(path.read_text())
        if "metrics" not in payload:
            raise ValueError(f"{path}: no 'metrics' key — not an eval results file")
        out.append(RunResult(path, task, dataset, model, limited, payload))
    if not out:
        raise FileNotFoundError(
            f"no results.json found under {root} matching the filters "
            f"(tasks={tasks}, datasets={datasets}, models={models}, "
            f"include_limited={include_limited})."
        )
    return out


def render_tree_report(results: list[RunResult], *, title: str) -> str:
    """One page: a section per task, a model-column table per dataset."""
    # Formatting/highlight policy is shared with the dense-bench report so the
    # same metric renders identically in both places.
    from evaluation.dense.report import _fmt, _is_quality, _lower_better

    by_task: dict[str, dict[str, list[RunResult]]] = {}
    for r in results:
        by_task.setdefault(r.task, {}).setdefault(r.dataset, []).append(r)

    nav_items: list[tuple[str, str]] = []
    sections: list[str] = []
    for task, by_ds in sorted(by_task.items()):
        anchor = f"task-{task}"
        nav_items.append((f"#{anchor}", task))  # sidenav wants a full href
        blocks: list[str] = []
        for dataset, runs in sorted(by_ds.items()):
            runs = sorted(runs, key=lambda r: (r.limited, r.column_label))
            columns = {r.column_label: r.metrics for r in runs}
            block = [f"<h3>{K.esc(dataset)}</h3>"]
            ref_ctx = runs[0].context
            mismatched = [r.column_label for r in runs[1:] if r.context != ref_ctx]
            if mismatched:
                pairs = ", ".join(
                    f"{k}={v!r}" for k, v in zip(_CONTEXT_KEYS, ref_ctx)
                )
                block.append(K.callout(
                    f"<b>Not directly comparable:</b> {K.esc(', '.join(mismatched))} "
                    f"ran with a different ({', '.join(_CONTEXT_KEYS)}) context than "
                    f"{K.esc(runs[0].column_label)} ({K.esc(pairs)}). Re-run with "
                    "matching split/limit/seed before reading into differences."
                ))
            block.append(K.metrics_table(
                columns, fmt=_fmt, lower_better=_lower_better, highlight=_is_quality,
            ))
            notes = [r.payload.get("note") for r in runs if r.payload.get("note")]
            if notes:
                block.append(K.details(
                    "Metric notes", "".join(f"<p>{K.esc(n)}</p>" for n in dict.fromkeys(notes)),
                ))
            block.append(K.editable(
                "Add your notes here…", f"custom-{anchor}-{dataset}", tag="p", cls="note",
            ))
            blocks.append("".join(block))
        sections.append(
            f'<section id="{anchor}"><h2>{K.esc(task)}</h2>{"".join(blocks)}</section>'
        )

    body = (
        K.sidenav(nav_items, title="Tasks")
        + "<main>"
        + K.editable(title, "title", tag="h1")
        + f"<p class='meta'>{len(results)} runs, {len(by_task)} tasks. "
        "Built from the per-(task, dataset, model) results tree; every text "
        "block is editable and auto-saves in this browser.</p>"
        + "".join(sections)
        + "</main>"
    )
    return K.page(title, body, store_key="eval-results-tree")


def write_tree_report(results: list[RunResult], out_dir: Path, *, title: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "report.html"
    out.write_text(render_tree_report(results, title=title))
    logger.info("wrote %s (%d runs)", out, len(results))
    return out
