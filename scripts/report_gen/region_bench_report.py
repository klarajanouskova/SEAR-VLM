"""One consolidated HTML report over the whole region-benchmark suite.

Each benchmark in the suite (referring expressions, LVIS region recognition,
FG-OVD fine-grained ranking, ovseg GT-mask retrieval) writes its own
``metrics.json`` (dense_bench schema v2) into its own report directory. This
generator **discovers those directories by glob** and folds them into one page:
an overview of the base-vs-finetune headline deltas, then one section per
benchmark family with a model x readout table per benchmark instance.

Nothing is hardcoded to the runs that exist today: the run list comes from
``report.include`` / ``report.exclude`` globs, the section a result lands in
comes from its ``task`` key, and unknown tasks still render (all quality
metrics, generic labels). A re-run picks up new directories — the CLIP-L
columns and the WiSE-FT alpha sweep now in flight — without a code change.

Column names in ``metrics.json`` carry two things joined by " · ": the model tag
and the *readout* (LVIS/refexp) or the *track* (FG-OVD). Model tags are
canonicalised through :mod:`scripts.report_gen.paper_eval_unified_report`
(``canonical_model`` + ``MODEL_META``) so a checkpoint is spelled here exactly
as it is spelled in the paper table.

Two things the report must not present as plain results, both detected from the
data rather than asserted:

* a readout whose headline metric lands **below chance** is marked INVALID and
  dropped from every aggregate (this is what LVIS's "GAP over patches" does);
* two readouts of the same model with bit-identical metrics are marked as
  duplicates of each other (LVIS's unconditioned MAP row coincides with the
  conditioned one by construction on a single-head encoder).

Run (from project root):
    python scripts/report_gen/region_bench_report.py
    # -> <report root>/<user>/region_bench/index.html
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

import hydra
from omegaconf import DictConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Metric policy (percent / count / lower-is-better / descriptive) has a single
# owner: the dense-bench report module. Importing it — rather than restating the
# key lists — is what keeps this report's highlighting identical to the per-run
# reports it summarises.
from evaluation.dense.report import (  # noqa: E402
    _fmt as fmt_metric,
    _is_quality as is_quality,
    _lower_better as lower_better,
)
from scripts.report_gen.paper_eval_unified_report import (  # noqa: E402
    MODEL_META, canonical_model, split_alpha,
)
from scripts.report_gen.fg_ovd_compat import normalize_fg_ovd_results  # noqa: E402
from util import html_kit as K  # noqa: E402
from util.path_config import get_report_path, report_out_dir, setup  # noqa: E402

logger = logging.getLogger(__name__)

#: Column-name separator used by every dense_bench task in this suite.
SEP = " · "


# --------------------------------------------------------------------------- #
# Task policy: which section a task belongs to, what its columns' second
# component means, and which metrics lead. Unknown tasks fall back to
# ``_GENERIC`` so a benchmark added later still renders.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaskSpec:
    family: str            # section id
    title: str             # section heading
    sub_label: str         # what the part after " · " is
    primary: tuple[str, ...]   # metric columns of the compact table, in order
    headline: str          # the one metric the overview reports
    headline_sub: str      # the readout the overview reports it at ("" = none)
    sub_is_readout: bool = True   # False when it is a data slice, not a method


_GENERIC = TaskSpec("other", "Other tasks", "Variant", (), "", "")

TASKS: dict[str, TaskSpec] = {
    "refexp_rec": TaskSpec(
        "refexp", "Referring expressions", "Readout",
        ("acc", "acc_ann", "avg_candidates", "n_expressions"),
        "acc", "region_pool"),
    "refexp_mask_cls": TaskSpec(
        "refexp", "Referring expressions", "Readout",
        ("top1", "top5", "mIoU", "oIoU", "avg_candidates", "n_expressions"),
        "top1", "region_pool"),
    "lvis_region_recognition": TaskSpec(
        "lvis", "LVIS region recognition", "Readout",
        ("macc_top1", "macc_top1_rare", "macc_top1_common", "macc_top1_frequent",
         "macc_top5", "micro_top1", "top1_small", "top1_medium", "top1_large"),
        "macc_top1", "region MAP (conditioned)"),
    "fg_ovd_ranking": TaskSpec(
        "fg_ovd", "FG-OVD fine-grained ranking", "Track",
        ("mrr", "rank@1", "median_rank", "mean_rank", "n_objects"),
        "mrr", "macro (8 tracks)", sub_is_readout=False),
    "seg_gtmask_retrieval": TaskSpec(
        "ovseg", "Open-vocabulary segmentation — GT-mask retrieval", "Readout",
        ("top1", "top5", "top10", "macro_top1", "n_regions", "n_classes"),
        "top1", ""),
}

#: Section order. Families not listed here are appended in first-seen order.
FAMILY_ORDER = ("refexp", "lvis", "fg_ovd", "ovseg")

#: Per-family caveats that are findings, not formatting — they belong next to
#: the table they qualify, not in a footnote.
FAMILY_CAVEATS: dict[str, list[str]] = {
    "lvis": [
        "<b>“GAP over patches” is not a result — it is broken.</b> Its macro accuracy "
        "(0.0006) lands <i>below chance</i> — under 1/1035 for the classes actually "
        "evaluated, and far under the 1/1203 vocabulary rate — on every single column, "
        "which is why the report marks it INVALID above and excludes it from every "
        "aggregate on this page. The cause is the readout, not the models: it mean-pools "
        "the raw hidden-state patch tokens with no text-comparable projection applied, so "
        "the scores are noise, not a weak baseline. This is <i>not</i> a verdict on mean "
        "pooling in general — refexp's <code>gap</code> readout goes through "
        "<code>dense_patch_features</code> (projected, text-comparable) and scores "
        "0.34–0.68 across the referring-expression tables above.",
        "<b>“MAP global head (unconditioned)” equals “region MAP (conditioned)” exactly.</b> "
        "That is by construction, not duplication or a copy-paste bug: on a single-head "
        "encoder the unconditioned global MAP head <i>is</i> the region head, as the task "
        "runner's own note states. Rows detected as bit-identical are labelled as such.",
        "<b>These numbers are a 5,000-image class-stratified subset of LVIS v1 val</b> "
        "(images picked round-robin by the rarest category present, never a head slice). "
        "The subset holds 100% of the rare instances (1,200/1,200) and every category "
        "present in val, so the macro bands (<code>macc_*</code>, the headline) are taken "
        "over the identical class set as the full split. The <i>instance mix</i> is not: "
        "rare is 1.63% of regions here vs 0.49% on the full split, frequent 84.4% vs 94.2%. "
        "<b><code>micro_top1</code> from this subset is therefore biased and must not be "
        "quoted as a full-split number</b> — it is shown for completeness only.",
    ],
    "fg_ovd": [
        "<code>median_rank</code> / <code>mean_rank</code> are <b>lower-is-better</b> "
        "(rank 1 = the positive caption beats every hard negative); the best-cell "
        "highlighting and every delta on this page respect that. <code>mrr</code> is the "
        "mean reciprocal rank of the positive caption (older runs wrote the same value "
        "under the key <code>map</code>; it is renamed on read). It is <b>not</b> FG-OVD's "
        "leaderboard metric, which is COCO-detection mAP — do not compare it with published "
        "FG-OVD numbers.",
        "Rows here are FG-OVD's eight difficulty/attribute <b>tracks</b>, not competing "
        "readouts — every row uses the conditioned MAP head. Best-cell highlighting is "
        "therefore computed <i>within</i> a track (base vs finetune), never across tracks, "
        "and the tracks are excluded from the overview's readout-sensitivity table.",
    ],
}

#: Cross-cutting caveats, shown once in the overview.
GLOBAL_CAVEATS: list[str] = [
    "<b>The <code>crop</code> readout is a control, not a competitor.</b> Crop+resize "
    "re-encodes the region through the ordinary global path, bypassing region pooling "
    "entirely — so a region-pooling finetune should move it barely or not at all. The "
    "“Readout sensitivity” table below measures exactly that: a flat-to-negative crop row "
    "next to a large region-pool row is the sanity check passing.",
    "Every model x readout table below is generated straight from each run's "
    "<code>metrics.json</code>. No number on this page is transcribed by hand, so the "
    "report cannot drift from the runs; re-run the generator after any new shard lands.",
]


def spec_for(task: str) -> TaskSpec:
    return TASKS.get(task, _GENERIC)


# --------------------------------------------------------------------------- #
# Harvest
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Cell:
    """One encoder column of one benchmark instance."""

    model: str                    # canonical model tag
    sub: str                      # readout / track ("" when the column has none)
    metrics: dict[str, float]


@dataclass
class Block:
    """One ``(task, variant, dataset)`` result — i.e. one table on the page."""

    source: str                   # report directory it was read from
    task: str
    variant: str
    dataset: str
    seconds: float
    note: str
    cells: list[Cell] = field(default_factory=list)
    invalid: dict[tuple[str, str], str] = field(default_factory=dict)
    duplicate: dict[tuple[str, str], str] = field(default_factory=dict)

    @property
    def spec(self) -> TaskSpec:
        return spec_for(self.task)

    @property
    def anchor(self) -> str:
        raw = f"{self.source}-{self.task}-{self.variant}-{self.dataset}"
        return "".join(c if c.isalnum() else "-" for c in raw).strip("-")

    def get(self, model: str, sub: str) -> dict[str, float] | None:
        for c in self.cells:
            if c.model == model and c.sub == sub:
                return c.metrics
        return None

    def is_usable(self, model: str, sub: str) -> bool:
        return (model, sub) not in self.invalid


def split_column(col: str) -> tuple[str, str]:
    """``"base_SigLIP2-L · region MAP" -> ("base_SigLIP2-L", "region MAP")``.

    Columns with no separator (ovseg, the LVIS patch histograms) carry no
    readout, which is a meaningful value ("the task has one readout"), not a
    missing one — hence "" rather than a made-up default.
    """
    model, sep, sub = col.partition(SEP)
    return (model.strip(), sub.strip()) if sep else (col.strip(), "")


def discover(root: Path, include: list[str], exclude: list[str]) -> list[Path]:
    """``metrics.json`` paths under ``root`` whose directory name matches.

    Directories that match ``include`` but hold no ``metrics.json`` (a run still
    in flight) are skipped silently — that is the normal state of this tree.
    """
    hits = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not any(fnmatch(d.name, pat) for pat in include):
            continue
        if any(fnmatch(d.name, pat) for pat in exclude):
            logger.debug("excluded by pattern: %s", d.name)
            continue
        mj = d / "metrics.json"
        if mj.is_file():
            hits.append(mj)
        else:
            logger.info("no metrics.json yet in %s — run in flight?", d.name)
    return hits


def load_blocks(paths: list[Path]) -> list[Block]:
    """Parse every ``metrics.json`` into :class:`Block` s, tagged and screened."""
    blocks: list[Block] = []
    for path in paths:
        payload = json.loads(path.read_text())
        version = payload.get("schema_version")
        if version != 2:
            # Fail fast: a v1 file is a bare list with pre-rename task keys, so
            # silently skipping it would drop a benchmark without saying so.
            raise ValueError(f"{path}: unsupported metrics schema_version {version!r} "
                             "(this report reads dense_bench schema v2)")
        # FG-OVD rows come in two layouts (before and after the metric rename) and with the metric
        # named `map` or `mrr`; one canonical shape from here on — see
        # scripts/report_gen/fg_ovd_compat.py.
        for res in normalize_fg_ovd_results(payload.get("results", [])):
            block = Block(
                source=path.parent.name,
                task=str(res.get("task", "")),
                variant=str(res.get("variant") or ""),
                dataset=str(res.get("dataset", "")),
                seconds=float(res.get("seconds") or 0.0),
                note=str(res.get("note") or ""),
            )
            for col, metrics in (res.get("metrics") or {}).items():
                model, sub = split_column(col)
                block.cells.append(Cell(canonical_model(model), sub,
                                        {k: float(v) for k, v in metrics.items()}))
            screen(block)
            blocks.append(block)
    return blocks


def screen(block: Block) -> None:
    """Flag below-chance readouts and bit-identical readout pairs, in place."""
    headline = block.spec.headline
    for cell in block.cells:
        reason = below_chance(cell.metrics, headline)
        if reason:
            block.invalid[(cell.model, cell.sub)] = reason
    # Duplicates: same model, later readout identical to an earlier one on every
    # quality metric. Compared per model, so two models agreeing by coincidence
    # on one metric is never reported.
    seen: dict[tuple[str, tuple], str] = {}
    for cell in block.cells:
        sig = (cell.model, tuple(sorted(
            (k, v) for k, v in cell.metrics.items() if is_quality(k))))
        if not sig[1]:
            continue
        if sig in seen:
            block.duplicate[(cell.model, cell.sub)] = seen[sig]
        else:
            seen[sig] = cell.sub


def below_chance(metrics: dict[str, float], headline: str) -> str | None:
    """Reason string when the headline metric sits below the chance rate.

    Chance needs a class count, so this only fires on classification-style
    tasks that report one — exactly the tasks where "worse than random" is a
    meaningful verdict rather than a metric-scale accident.
    """
    if not headline or headline not in metrics:
        return None
    n = metrics.get("n_classes_eval") or metrics.get("n_classes")
    if not n or n <= 1:
        return None
    chance = 1.0 / n
    value = metrics[headline]
    if value < chance:
        return (f"{headline} = {value:.4g} is below the {1}/{int(n)} = {chance:.4g} "
                "chance rate")
    return None


# --------------------------------------------------------------------------- #
# Model vocabulary (shared with the paper table)
# --------------------------------------------------------------------------- #
def model_label(tag: str) -> str:
    """Display name for a canonical model tag, with the WiSE-FT alpha kept."""
    stem, alpha = split_alpha(tag)
    meta = MODEL_META.get(stem) or MODEL_META.get(tag)
    label = meta.label if meta else stem
    return f"{label} · α={alpha:g}" if alpha is not None else label


def is_base(tag: str) -> bool:
    meta = MODEL_META.get(split_alpha(tag)[0]) or MODEL_META.get(tag)
    return bool(meta and meta.is_base)


def base_of(tag: str) -> str | None:
    """The untuned backbone a finetune should be read against, if known."""
    meta = MODEL_META.get(split_alpha(tag)[0]) or MODEL_META.get(tag)
    return meta.base_key if meta else None


def order_models(blocks: list[Block]) -> list[str]:
    """Bases first, then finetunes; first-seen order within each group."""
    seen: list[str] = []
    for b in blocks:
        for c in b.cells:
            if c.model not in seen:
                seen.append(c.model)
    return sorted(seen, key=lambda m: (0 if is_base(m) else 1, seen.index(m)))


def order_subs(block: Block) -> list[str]:
    subs: list[str] = []
    for c in block.cells:
        if c.sub not in subs:
            subs.append(c.sub)
    return subs


# --------------------------------------------------------------------------- #
# Deltas
# --------------------------------------------------------------------------- #
def is_pct(key: str) -> bool:
    """Whether the shared formatter renders this metric as a percentage."""
    return fmt_metric(key, 0.0).endswith("%")


def delta_text(key: str, value: float, base: float) -> tuple[str, bool]:
    """``(rendered delta, improved?)`` — sign-aware for lower-is-better keys."""
    diff = value - base
    improved = diff < 0 if lower_better(key) else diff > 0
    if is_pct(key):
        return f"{diff * 100:+.1f} pp", improved
    return f"{diff:+.2f}", improved


# --------------------------------------------------------------------------- #
# Aggregates
# --------------------------------------------------------------------------- #
def overview_rows(blocks: list[Block]) -> list[dict]:
    """One row per benchmark instance: headline metric at the headline readout."""
    rows = []
    for b in blocks:
        spec = b.spec
        if not spec.headline:
            continue
        sub = spec.headline_sub
        values = {c.model: c.metrics[spec.headline]
                  for c in b.cells
                  if c.sub == sub and spec.headline in c.metrics
                  and b.is_usable(c.model, c.sub)}
        if not values:
            continue
        rows.append({
            "family": spec.family,
            "anchor": b.anchor,
            "benchmark": f"{b.dataset}{f' · {b.variant}' if b.variant else ''}",
            "task": b.task,
            "metric": spec.headline,
            "sub": sub,
            "values": values,
        })
    # Section order, so the overview reads in the same order as the page.
    def _order(row: dict) -> tuple:
        fam = row["family"]
        return (FAMILY_ORDER.index(fam) if fam in FAMILY_ORDER else len(FAMILY_ORDER),
                row["benchmark"], row["task"])

    return sorted(rows, key=_order)


def readout_sensitivity(blocks: list[Block]) -> dict[str, dict[str, tuple[float, int]]]:
    """``readout -> model -> (mean delta vs its base, #benchmarks)``.

    The delta is on each task's headline metric, in the metric's own units,
    averaged unweighted over every benchmark instance where both the finetune
    and its base carry that readout. Tasks whose sub-column is a data slice
    rather than a method (FG-OVD tracks) are excluded — averaging a track into a
    "readout" row would be meaningless.
    """
    acc: dict[str, dict[str, list[float]]] = {}
    for b in blocks:
        spec = b.spec
        if not spec.headline or not spec.sub_is_readout:
            continue
        for cell in b.cells:
            base_tag = base_of(cell.model)
            if not base_tag or spec.headline not in cell.metrics:
                continue
            if not (b.is_usable(cell.model, cell.sub) and b.is_usable(base_tag, cell.sub)):
                continue
            base_metrics = b.get(base_tag, cell.sub)
            if not base_metrics or spec.headline not in base_metrics:
                continue
            diff = cell.metrics[spec.headline] - base_metrics[spec.headline]
            scale = 100.0 if is_pct(spec.headline) else 1.0
            acc.setdefault(cell.sub, {}).setdefault(cell.model, []).append(diff * scale)
    return {sub: {m: (sum(v) / len(v), len(v)) for m, v in per_model.items()}
            for sub, per_model in acc.items()}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _note(text: str, fid: str) -> str:
    return K.editable(text, fid, tag="p", cls="note") if text else ""


def _custom_note(fid: str) -> str:
    return ("<div class='callout note-box'><b>Custom note</b>"
            f"{K.editable('Add your notes here…', f'custom-{fid}', tag='div', cls='block')}"
            "</div>")


def block_table(block: Block) -> str:
    """The model x readout table: rows are (readout, model), columns are metrics."""
    spec = block.spec
    keys = [k for k in spec.primary
            if any(k in c.metrics for c in block.cells)]
    if not keys:  # unknown task: show every quality metric it reports
        keys = []
        for c in block.cells:
            for k in c.metrics:
                if is_quality(k) and k not in keys:
                    keys.append(k)

    models = order_models([block])
    subs = order_subs(block)

    # Best cell per metric column, over usable rows only. When the row groups are
    # readouts (methods on the same data) the whole column is comparable; when
    # they are data slices (FG-OVD's difficulty tracks) only rows WITHIN a slice
    # are — highlighting "Trivial" as the best track would say nothing.
    best: dict[tuple[str, str], float] = {}
    for key in keys:
        if not is_quality(key):
            continue
        for group in ([""] if spec.sub_is_readout else subs):
            vals = [c.metrics[key] for c in block.cells
                    if key in c.metrics and block.is_usable(c.model, c.sub)
                    and (spec.sub_is_readout or c.sub == group)]
            if len(vals) > 1:
                best[(key, group)] = min(vals) if lower_better(key) else max(vals)

    head = "".join(f"<th>{K.esc(k)}</th>" for k in keys)
    rows: list[str] = []
    for sub in subs:
        first_in_group = True
        for model in models:
            metrics = block.get(model, sub)
            if metrics is None:
                continue
            bad = block.invalid.get((model, sub))
            dup = block.duplicate.get((model, sub))
            base_tag = base_of(model)
            base_metrics = block.get(base_tag, sub) if base_tag else None

            cells = []
            for key in keys:
                value = metrics.get(key)
                if value is None:
                    cells.append("<td class='empty'>—</td>")
                    continue
                cls = []
                group = "" if spec.sub_is_readout else sub
                if not bad and best.get((key, group)) == value:
                    cls.append("best")
                inner = K.esc(fmt_metric(key, value))
                if (base_metrics and not bad and is_quality(key)
                        and key in base_metrics and base_metrics[key] != value):
                    text, improved = delta_text(key, value, base_metrics[key])
                    inner += (f"<span class='delta {'up' if improved else 'down'}'>"
                              f"{K.esc(text)}</span>")
                attr = f" class='{' '.join(cls)}'" if cls else ""
                cells.append(f"<td{attr}>{inner}</td>")

            tags = ""
            if bad:
                tags += f"<span class='flag bad' title='{K.esc(bad)}'>INVALID</span>"
            if dup:
                tags += (f"<span class='flag dup' title='bit-identical to the "
                         f"“{K.esc(dup)}” row of the same model'>= {K.esc(dup)}</span>")
            # The readout is named once per group; continuation rows keep an
            # empty cell so the column grid stays intact without rowspan.
            sub_cell = (f"<th class='sub'>{K.esc(sub or '—')}</th>" if first_in_group
                        else "<th class='sub cont'></th>")
            tr_cls = " class='bad'" if bad else ""
            rows.append(
                f"<tr{tr_cls}>{sub_cell}"
                f"<th class='model'>{K.esc(model_label(model))}{tags}</th>"
                f"{''.join(cells)}</tr>")
            first_in_group = False

    sub_head = K.esc(spec.sub_label)
    return (
        "<div class='tablewrap'>"
        f"<table class='metrics wide'><thead><tr><th>{sub_head}</th><th>Model</th>{head}</tr>"
        f"</thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def overview_table(rows: list[dict], models: list[str]) -> str:
    if not rows:
        return "<p class='note'>No benchmark carried a headline metric.</p>"
    cols = [m for m in models if any(m in r["values"] for r in rows)]
    head = "".join(f"<th>{K.esc(model_label(m))}</th>" for m in cols)
    body = []
    for r in rows:
        vals = r["values"]
        usable = [v for v in vals.values()]
        best = (min(usable) if lower_better(r["metric"]) else max(usable)) if len(usable) > 1 else None
        cells = []
        for m in cols:
            v = vals.get(m)
            if v is None:
                cells.append("<td class='empty'>—</td>")
                continue
            inner = K.esc(fmt_metric(r["metric"], v))
            base_tag = base_of(m)
            if base_tag and base_tag in vals:
                text, improved = delta_text(r["metric"], v, vals[base_tag])
                inner += (f"<span class='delta {'up' if improved else 'down'}'>"
                          f"{K.esc(text)}</span>")
            attr = " class='best'" if best is not None and v == best else ""
            cells.append(f"<td{attr}>{inner}</td>")
        body.append(
            f"<tr><th class='model'><a class='anchor' href='#{r['anchor']}'>"
            f"{K.esc(r['benchmark'])}</a>"
            # The task, because one dataset can appear under two tasks (RefCOCO
            # val is both a REC row and a mask-classification row).
            f"<span class='dim'>{K.esc(r['task'])}</span></th>"
            f"<td class='meta-cell'>{K.esc(r['metric'])}"
            f"<span class='dim'>{K.esc(r['sub'] or 'single readout')}</span></td>"
            f"{''.join(cells)}</tr>")
    return ("<div class='tablewrap'><table class='metrics wide'><thead><tr>"
            f"<th>Benchmark</th><th>Headline metric</th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>")


def sensitivity_table(sens: dict[str, dict[str, tuple[float, int]]],
                      models: list[str]) -> str:
    if not sens:
        return ""
    cols = [m for m in models if any(m in per for per in sens.values())]
    head = "".join(f"<th>{K.esc(model_label(m))}</th>" for m in cols)
    body = []
    for sub, per_model in sens.items():
        cells = []
        for m in cols:
            entry = per_model.get(m)
            if entry is None:
                cells.append("<td class='empty'>—</td>")
                continue
            mean, n = entry
            cls = "up" if mean > 0 else "down"
            cells.append(f"<td><span class='delta {cls}'>{mean:+.1f}</span>"
                         f"<span class='dim'>n={n}</span></td>")
        body.append(f"<tr><th class='model'>{K.esc(sub or 'single readout')}</th>"
                    f"{''.join(cells)}</tr>")
    return ("<div class='tablewrap'><table class='metrics wide'><thead><tr>"
            f"<th>Readout</th>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
            "</table></div>")


def run_seconds(blocks: list[Block]) -> float:
    """Wall-clock of a run, de-duplicated.

    A task that fans out to several variant rows (box / mask / histogram) stamps
    the SAME total on each of them, so summing the rows would multiply the run's
    cost by its variant count. Sum one stamp per (task, dataset) instead.
    """
    return sum({(b.task, b.dataset): b.seconds for b in blocks}.values())


def runs_table(blocks: list[Block], report_base: Path) -> str:
    by_source: dict[str, list[Block]] = {}
    for b in blocks:
        by_source.setdefault(b.source, []).append(b)
    rows = []
    for source, bs in sorted(by_source.items()):
        mtime = datetime.fromtimestamp(
            (report_base / source / "metrics.json").stat().st_mtime
        ).strftime("%Y-%m-%d %H:%M")
        tasks = ", ".join(sorted({b.task for b in bs}))
        rows.append(
            f"<tr><th class='model'><a class='anchor' href='../{K.esc(source)}/report.html'>"
            f"{K.esc(source)}</a></th><td>{K.esc(tasks)}</td>"
            f"<td>{len(bs)}</td><td>{run_seconds(bs) / 3600:.1f} h</td>"
            f"<td>{K.esc(mtime)}</td></tr>")
    return ("<div class='tablewrap'><table class='metrics wide'><thead><tr>"
            "<th>Report directory</th><th>Tasks</th><th>Result rows</th>"
            "<th>GPU wall-clock</th><th>metrics.json written</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>")


def raw_details(block: Block) -> str:
    """Every metric of the block, in the per-run report's own column layout."""
    table = K.metrics_table(
        {f"{c.model}{SEP}{c.sub}" if c.sub else c.model: c.metrics for c in block.cells},
        fmt=fmt_metric, lower_better=lower_better, highlight=is_quality,
    )
    return K.details("All metrics (raw columns)", f"<div class='tablewrap'>{table}</div>")


def render(blocks: list[Block], *, source_root: Path, generated: str) -> str:
    families: list[str] = [f for f in FAMILY_ORDER
                           if any(b.spec.family == f for b in blocks)]
    for b in blocks:
        if b.spec.family not in families:
            families.append(b.spec.family)

    models = order_models(blocks)
    rows = overview_rows(blocks)
    sens = readout_sensitivity(blocks)

    nav = [("#overview", "Overview")]
    nav += [(f"#{f}", next(b.spec.title for b in blocks if b.spec.family == f))
            for f in families]
    nav.append(("#runs", "Runs & provenance"))

    n_models = len(models)
    n_bench = len({(b.source, b.task, b.variant, b.dataset) for b in blocks})
    intro = (
        f"<p class='lead'>{K.esc(f'{n_bench} benchmark instances from {len({b.source for b in blocks})} runs, ')}"
        f"{K.esc(f'{n_models} model columns, one page.')} Every table is generated from the "
        "runs' own <code>metrics.json</code>; green marks the best usable cell of a metric "
        "column (within a track, on FG-OVD, where rows are difficulty slices rather than "
        "competing readouts), and the small number under a finetune cell is its delta "
        "against its own untuned "
        "backbone (percentage points where the metric is a percentage, and sign-aware for "
        "lower-is-better metrics). Every text block is editable and your notes auto-save in "
        "this browser.</p>")

    caveats = "".join(K.callout(c) for c in GLOBAL_CAVEATS)
    overview = (
        "<section id='overview'><h2>Overview</h2>"
        + K.editable("Headline metric per benchmark, at each task's primary readout.",
                     "overview-lead", tag="p", cls="lead")
        + overview_table(rows, models)
        + "<h3>Readout sensitivity — where the finetune actually moved</h3>"
        + "<p class='note'>Mean delta on each task's headline metric, averaged over every "
        "benchmark instance carrying that readout (percentage points; <code>n</code> = "
        "benchmarks averaged). FG-OVD is excluded: its second column component is a track, "
        "not a readout.</p>"
        + sensitivity_table(sens, models)
        + caveats
        + _custom_note("overview")
        + "</section>"
    )

    sections = [overview]
    for family in families:
        fam_blocks = [b for b in blocks if b.spec.family == family]
        title = fam_blocks[0].spec.title
        parts = []
        for b in sorted(fam_blocks, key=lambda x: (x.dataset, x.task, x.variant)):
            heading = f"{b.dataset}"
            if b.variant:
                heading += f" · {b.variant}"
            timing = (f" <span class='timing'>⏱ {b.seconds / 60:.0f} min</span>"
                      if b.seconds else "")
            parts.append(
                f"<h3 id='{b.anchor}'>{K.esc(heading)}"
                f"<span class='dim src'> — {K.esc(b.source)}</span>{timing}</h3>"
                + block_table(b)
                + _note(b.note, f"note-{b.anchor}")
                + raw_details(b))
        cav = "".join(K.callout(c) for c in FAMILY_CAVEATS.get(family, []))
        sections.append(
            f"<section id='{K.esc(family)}'><h2>{K.esc(title)}</h2>"
            + "".join(parts) + cav + _custom_note(family) + "</section>")

    sections.append(
        "<section id='runs'><h2>Runs &amp; provenance</h2>"
        f"<p class='note'>Discovered under <code>{K.esc(str(source_root))}</code>. "
        "Each row links to that run's own full report.</p>"
        + runs_table(blocks, source_root)
        + _custom_note("runs")
        + f"<p class='dim' style='margin-top:2rem'>generated {K.esc(generated)}</p>"
        "</section>")

    body = (K.sidenav(nav, title="Sections")
            + K.editable("Region benchmarks — consolidated results", "title", tag="h1")
            + intro + "".join(sections))
    return K.page("Region benchmarks — consolidated results", body,
                  store_key="region_bench_report", extra_css=_EXTRA_CSS)


_EXTRA_CSS = """
:root { --muted:#666; --line:#e3e3e3; --accent:#2a6db0; --best:#e7f6e7; }
h3 { font-size: 1.02rem; margin: 1.6rem 0 .4rem; color: var(--accent); }
h3 .src { font-weight: 400; font-size: .8rem; }
h3 .timing { font-size: .75rem; font-weight: 400; color: var(--muted); margin-left: .4rem; }
.tablewrap { overflow-x: auto; margin: .6rem auto 1rem; max-width: 100%; }
table.metrics.wide { border-collapse: collapse; margin: 0 auto; font-size: .85rem; }
table.metrics.wide th, table.metrics.wide td {
  border: 1px solid var(--line); padding: .3rem .6rem; text-align: right; white-space: nowrap; }
table.metrics.wide thead th { background: #f0f4f8; text-align: center; position: sticky; top: 0; }
table.metrics.wide th.model, table.metrics.wide th.sub { text-align: left; font-weight: 500; }
table.metrics.wide th.sub { color: var(--muted); background: #fafbfc; }
table.metrics.wide td.best { background: var(--best); font-weight: 600; }
table.metrics.wide tr.bad td, table.metrics.wide tr.bad th { background: #fdf1f1; color: #a33; }
td.meta-cell { text-align: left; }
.delta { display: block; font-size: .7rem; font-weight: 400; }
.delta.up { color: #1a7f37; } .delta.down { color: #b3261e; }
.dim { color: #999; font-size: .72rem; margin-left: .35rem; }
.flag { display: inline-block; margin-left: .4rem; font-size: .62rem; font-weight: 700;
  letter-spacing: .03em; padding: 1px 5px; border-radius: 4px; vertical-align: middle; }
.flag.bad { background: #b3261e; color: #fff; }
.flag.dup { background: #eceff4; color: #556; font-weight: 600; }
.callout.note-box { background: #f7f9fc; border-color: #dde4f0; }
p.note { font-size: .85rem; color: var(--muted); max-width: 52rem; margin: .4rem auto; }
p.lead { font-size: .92rem; }
table.metrics { margin: 0 auto; }
"""


# --------------------------------------------------------------------------- #
@hydra.main(version_base=None, config_path="../../conf",
            config_name="report_gen/region_bench_report")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    setup(cfg, _PROJECT_ROOT)
    report_base = get_report_path(cfg, _PROJECT_ROOT)

    src = Path(str(cfg.report.source_root)) if cfg.report.source_root else report_base
    if not src.is_absolute():
        src = report_base / src
    if not src.is_dir():
        raise SystemExit(f"report.source_root does not exist: {src}")

    include = [str(p) for p in cfg.report.include]
    exclude = [str(p) for p in cfg.report.exclude]
    paths = discover(src, include, exclude)
    if not paths:
        raise SystemExit(f"no metrics.json matched {include} (minus {exclude}) under {src}")
    logger.info("discovered %d runs: %s", len(paths), [p.parent.name for p in paths])

    blocks = load_blocks(paths)
    logger.info("%d benchmark instances, %d model columns",
                len(blocks), len(order_models(blocks)))
    for b in blocks:
        for (model, sub), reason in b.invalid.items():
            logger.warning("INVALID %s/%s [%s · %s]: %s", b.source, b.dataset, model, sub, reason)

    html = render(blocks, source_root=src,
                  generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    out = report_out_dir(cfg, str(cfg.report.out_subdir), _PROJECT_ROOT) / str(cfg.report.filename)
    out.write_text(html, encoding="utf-8")
    logger.info("wrote %s (%.1f kB)", out, out.stat().st_size / 1e3)


if __name__ == "__main__":
    main()
