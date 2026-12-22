"""Self-contained HTML report for the dense benchmark.

Built on :mod:`util.html_kit` (the single report kit): centered layout, callout
boxes for caveats, base-vs-finetuned metric tables with best-cell highlighting,
and per-task visualizations. Every text block is ``contenteditable`` and
auto-saved to ``localStorage`` (kit semantics) so notes survive a reload.

This module owns only the dense-bench *policy*: which metric keys are
percentages / counts / lower-is-better / descriptive, and the section layout.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from evaluation.dense.results import METRICS_SCHEMA_VERSION, TaskResult
from util import html_kit as K

_TASK_TITLES = {
    # The region's geometry is no longer always GT — the variant says where it
    # came from (GT box/mask, or a predicted SAM3/OWLv2 region).
    "region_recognition": "A · Region recognition",
    "detection": "B · Detection (OWL heads)",
    "zeroshot_segmentation": "C · Zero-shot segmentation",
    "region_multilabel": "D · Region-level multi-label (val/mlc-faithful)",
    "multilabel": "E · Image-level multi-label classification",
    # Letters follow the TASKS registry order (config.py), which is the report's
    # execution/section order.
    "detector_recognition": "F · Detector-as-recognizer (no encoder; SAM3/OWLv2 vs GT)",
}
_VARIANT_TITLES = {
    "perpatch": "per-patch",
    "window3": "3×3 MAP-head window",
    "window5": "5×5 MAP-head window",
    "window9": "9×9 MAP-head window",
    "sam3": "SAM3",
    "owlv2": "OWLv2",
    # region sources: <detector>_<prompt>_<geometry> (see region_source). "box"/
    # "mask" are GT geometry (oracle); the rest are PREDICTED. The gtlabel/vocab
    # rows are all DETECTOR-RANKED (the detector's own top score clearing the IoU
    # bar), so an owlv2_* vs sam3_* gap is detector quality, not selection policy.
    "box": "GT box (oracle)",
    "mask": "GT mask (oracle)",
    "sam3_gtbox_mask": "SAM3 mask from the GT box (oracle box, predicted mask)",
    "sam3_gtlabel_box": "SAM3 box · prompted with the GT label (oracle label)",
    "sam3_gtlabel_mask": "SAM3 mask · prompted with the GT label (oracle label)",
    "sam3_vocab_box": "SAM3 box · zero-shot over the vocabulary",
    "sam3_vocab_mask": "SAM3 mask · zero-shot over the vocabulary",
    "owlv2_gtlabel_box": "OWLv2 box · prompted with the GT label (oracle label)",
    "owlv2_gtlabel_sam3_mask": "OWLv2 box → SAM3 mask · prompted with the GT label",
    "owlv2_vocab_box": "OWLv2 box · zero-shot over the vocabulary",
    "owlv2_vocab_sam3_mask": "OWLv2 box → SAM3 mask · zero-shot over the vocabulary",
}


def _section_title(task: str, variant: str) -> str:
    title = _TASK_TITLES.get(task, task)
    if variant:
        title += f" ({_VARIANT_TITLES.get(variant, variant)})"
    return title


_COUNT_KEYS = {"n_regions", "vocab_size", "n_targets", "n_gt", "n_pos", "n_neg",
               "n_heldout", "n_top5_regions"}
# Metrics shown as percentages (fractions in [0, 1]).
# "mrr": FG-OVD's metric after its `map` -> `mrr` rename.
_PCT_HINTS = ("top1", "top5", "recall", "precision", "f1", "miou", "map", "in_gt",
              "rate", "area", "outrank", "acc", "mrr")
# Lower-is-better metrics → the *min* cell is highlighted, not the max.
# "_rank" catches FG-OVD's median_rank/mean_rank (rank 1 = perfect) without
# matching the higher-is-better rank@1 (no leading underscore) or map.
_LOWER_BETTER = ("fp", "outrank", "loss", "drop", "_rank")
# Metrics that are descriptive, not a quality score → never highlighted.
_NO_HIGHLIGHT = ("threshold", "avg_candidates", "n_classes")


def _is_quality(key: str) -> bool:
    k = key.lower()
    if k in _COUNT_KEYS or k.startswith("n_"):
        return False
    return not any(h in k for h in _NO_HIGHLIGHT)


def _lower_better(key: str) -> bool:
    return any(h in key.lower() for h in _LOWER_BETTER)


def _fmt(key: str, val: float) -> str:
    k = key.lower()
    if k in _COUNT_KEYS or k.startswith("n_"):
        return str(int(val))
    if "threshold" in k:
        return f"{val:.3f}"
    if "avg_candidates" in k:
        return f"{val:.1f}"
    if any(h in k for h in _PCT_HINTS):
        return f"{val * 100:.1f}%"
    return f"{val:.4f}"


def _metrics_table(result: TaskResult) -> str:
    return K.metrics_table(
        result.metrics, fmt=_fmt, lower_better=_lower_better, highlight=_is_quality,
    )


def _viz_block(result: TaskResult) -> str:
    if not result.viz:
        return ""
    cards = []
    for item in result.viz:
        panels = "".join(
            f"<figure><img src='data:image/png;base64,{b64}'/>"
            f"<figcaption>{K.esc(lbl)}</figcaption></figure>"
            for lbl, b64 in item.panels
        )
        cards.append(
            f"<div class='vcard'><h4>{K.esc(item.title)}</h4>"
            f"<div class='panels'>{panels}</div>"
            f"<p class='cap'>{item.caption}</p></div>"
        )
    return f"<div class='viz'>{''.join(cards)}</div>"


def _model_config_section(model_configs: list[dict]) -> str:
    """Table documenting each model column's training configuration.

    ``model_configs`` is a list of ``{"label", "config"}`` dicts (one per column,
    base references included). Returns "" when empty so the section is omitted.
    """
    if not model_configs:
        return ""
    rows = "".join(
        f"<tr><th class='metric'>{K.esc(mc.get('label', ''))}</th>"
        f"<td>{K.esc(mc.get('config', ''))}</td></tr>"
        for mc in model_configs
    )
    return (
        "<section id='models'><h2>Model configurations</h2>"
        "<p class='note'>Training configuration behind each column in the tables "
        "below — backbone/resolution, adapter, objective, caption/label source, "
        "and checkpoint.</p>"
        "<table class='metrics'><thead><tr><th>column</th><th>configuration</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></section>"
    )


def render_report(results: list[TaskResult], meta: dict,
                  model_configs: list[dict] | None = None) -> str:
    # Group by task, then dataset. ALL variants of one (task, dataset) render as
    # ONE table: a variant (readout, region geometry, window size, region
    # source) is a COLUMN property ("encoder · variant"), not a section split —
    # so e.g. mask/box × pool/value readouts sit side by side and best-cell
    # highlighting compares across them. A single-variant task keeps the old
    # rendering exactly (variant in the section title, plain encoder columns).
    by_task: dict[str, list[TaskResult]] = {}
    for r in results:
        by_task.setdefault(r.task, []).append(r)

    sections = []
    section_meta: list[tuple[str, str]] = []   # (anchor, title) for the nav
    for task, task_results in by_task.items():
        variants = list(dict.fromkeys(r.variant for r in task_results))
        multi = len(variants) > 1
        title = (_section_title(task, task_results[0].variant) if not multi
                 else _TASK_TITLES.get(task, task))
        anchor = task if multi else (
            f"{task}-{variants[0]}" if variants[0] else task)
        section_meta.append((anchor, title))
        by_ds: dict[str, list[TaskResult]] = {}
        for r in task_results:
            by_ds.setdefault(r.dataset, []).append(r)
        blocks = []
        for ds, rs in by_ds.items():
            merged_cols = len(rs) > 1
            # Encoder-major column order: every readout/variant of one encoder
            # sits next to its siblings, so a model's readouts read as a group.
            enc_order: list[str] = []
            for r in rs:
                for enc in r.metrics:
                    if enc not in enc_order:
                        enc_order.append(enc)
            merged: dict[str, dict] = {}
            for enc in enc_order:
                for r in rs:
                    if enc in r.metrics:
                        col = f"{enc} · {r.variant}" if (merged_cols and r.variant) else enc
                        merged[col] = r.metrics[enc]
            notes, viz_html = [], []
            for r in rs:
                # Note ids keep the historical per-(task, variant, dataset)
                # scheme so notes saved on earlier builds still bind.
                v_anchor = f"{task}-{r.variant}" if r.variant else task
                ds_anchor = f"{v_anchor}-{r.dataset}".replace(" ", "_")
                note = K.editable(r.note, f"note-{ds_anchor}", tag="p", cls="note")
                if merged_cols:
                    vlabel = _VARIANT_TITLES.get(r.variant, r.variant) or ds
                    notes.append(
                        f"<details class='vnote'><summary><b>{K.esc(r.variant or ds)}"
                        f"</b> — {K.esc(vlabel)} · protocol note</summary>{note}</details>")
                else:
                    notes.append(note)
                if r.viz:
                    head = (f"<h4 class='vizhead'>{K.esc(r.variant)}</h4>"
                            if merged_cols and r.variant else "")
                    viz_html.append(head + _viz_block(r))
            total_s = sum(r.seconds for r in rs)
            timing = (f" <span class='timing'>⏱ {total_s:.1f}s</span>"
                      if total_s > 0 else "")
            table = K.metrics_table(
                merged, fmt=_fmt, lower_better=_lower_better, highlight=_is_quality,
            )
            blocks.append(
                f"<h3>{K.esc(ds)}{timing}</h3>{''.join(notes)}{table}{''.join(viz_html)}"
            )
        custom = K.editable("Add your notes here…", f"custom-{anchor}",
                            tag="div", cls="block")
        sections.append(
            f"<section id='{anchor}'><h2>{K.esc(title)}</h2>{''.join(blocks)}"
            f"<div class='callout'><b>Notes</b>{custom}</div></section>"
        )

    meta_rows = "".join(
        f"<dt>{K.esc(k)}</dt><dd>{K.esc(v)}</dd>" for k, v in meta.items()
    )
    models_section = _model_config_section(model_configs or [])
    nav = (("<a href='#models'>Model configs</a>" if model_configs else "")
           + "".join(f"<a href='#{a}'>{K.esc(t)}</a>" for a, t in section_meta))

    body = (
        K.editable("Dense · Region · OWL — SigLIP2 benchmark", "title", tag="h1")
        + f'<dl class="meta">{meta_rows}</dl>'
        + f'<nav class="bench">{nav}</nav>'
        + '<div class="callout intro">'
        + "<b>What this is.</b> A small-scale (10 images/dataset) comparison of the "
        + "<i>base</i> SigLIP2 backbone against an OWL region-pool finetuned checkpoint on "
        + "SACo-Gold and COCO. Green cells mark the better model per metric. Numbers are "
        + "preliminary — the subset is tiny and thresholds are oracle-picked where noted. "
        + "Every text block here is editable; your notes auto-save in this browser.</div>"
        + models_section + "".join(sections)
        + f'<p style="color:#999;font-size:.78rem;margin-top:3rem">generated '
        + f"{K.esc(meta.get('generated', ''))}</p>"
    )
    return K.page("Dense / region / OWL benchmark", body,
                  store_key="dense_bench_notes", extra_css=_EXTRA_CSS)


def write_report(results: list[TaskResult], out_dir: Path, meta: dict,
                 model_configs: list[dict] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "generated": datetime.now().strftime("%Y-%m-%d %H:%M")}
    html_str = render_report(results, meta, model_configs)
    path = out_dir / "report.html"
    path.write_text(html_str, encoding="utf-8")
    # Also dump raw metrics as JSON for downstream use. Schema v2: top-level
    # dict with a version stamp (v1 was a bare list with the pre-rename task
    # keys); readers should branch on the shape.
    metrics_json = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "results": [
            {"task": r.task, "variant": r.variant, "dataset": r.dataset,
             "seconds": round(r.seconds, 3), "metrics": r.metrics, "note": r.note}
            for r in results
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    return path


# Page-specific styles on top of the kit CSS (appended after, so these win):
# right-aligned metric cells + best-cell highlight, the sticky task nav, and
# the visualization card row.
_EXTRA_CSS = """
:root { --muted:#666; --line:#e3e3e3; --accent:#2a6db0; --best:#e7f6e7; }
h3 { font-size: 1.05rem; margin: 1.4rem 0 .4rem; color: var(--accent); }
h3 .timing { font-size: .75rem; font-weight: 400; color: var(--muted); }
h4 { font-size: .92rem; margin: 0 0 .4rem; }
nav.bench { position: sticky; top: 0; background: rgba(250,250,250,.95);
  backdrop-filter: blur(4px); padding: .6rem 0; border-bottom: 1px solid var(--line);
  display: flex; gap: 1rem; flex-wrap: wrap; font-size: .85rem; z-index: 10; }
nav.bench a { color: var(--accent); text-decoration: none; }
nav.bench a:hover { text-decoration: underline; }
dl.meta { display: grid; grid-template-columns: max-content 1fr; gap: .15rem 1rem;
  font-size: .85rem; color: var(--muted); margin: .5rem 0 0; }
dl.meta dt { font-weight: 600; } dl.meta dd { margin: 0; }
table.metrics { border-collapse: collapse; margin: .5rem auto 1rem; min-width: 60%; font-size: .9rem; }
table.metrics th, table.metrics td { border: 1px solid var(--line); padding: .35rem .7rem; text-align: right; }
table.metrics thead th { background: #f0f4f8; text-align: center; }
table.metrics th.metric { text-align: left; font-weight: 500; color: var(--muted); }
table.metrics td.best { background: var(--best); font-weight: 600; }
p.note { font-size: .88rem; color: var(--muted); max-width: 56rem; }
.callout.intro { background: #eef6ff; border-color: #bcd6ef; }
.viz { display: flex; flex-wrap: wrap; gap: 1rem; margin: .8rem 0; justify-content: center; }
.vcard { border: 1px solid var(--line); border-radius: 8px; padding: .7rem; background: #fff; max-width: 100%; }
.panels { display: flex; gap: .6rem; flex-wrap: wrap; justify-content: center; }
.panels figure { margin: 0; text-align: center; }
.panels img { max-width: 340px; height: auto; border-radius: 4px; display: block; }
.panels figcaption { font-size: .72rem; color: var(--muted); margin-top: .2rem; }
p.cap { font-size: .8rem; color: var(--muted); margin: .5rem 0 0; }
"""
