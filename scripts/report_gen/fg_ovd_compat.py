"""Read FG-OVD ``metrics.json`` rows written by either producer layout.

Why this exists
---------------
The FG-OVD metric rename changed how ``fg_ovd_ranking`` writes its
results, after older report directories had already been written the old way.
The *numbers* did not change (golden tests pin them byte-identical); only the
names and the table shape did. The report readers
(:mod:`paper_eval_unified_report`, :mod:`region_bench_report`) were written for
the old shape, so without this shim every FG-OVD cell from a run after the
rename would land in a blank or unlabelled column. The old ``metrics.json``
files are correct as written, so they are read through this shim rather than
rewritten.

The two layouts
---------------
Legacy (every report dir written before the rename) — one result per
``(source[, readout])``, every track a *column*::

    {"task": "fg_ovd_ranking", "variant": "box",            # or "box_alpha", ...
     "metrics": {"enc · Hard":             {"map": 0.41, "rank@1": ...},
                 "enc · Color":            {...},
                 "enc · macro (8 tracks)": {...}}}

After the rename — one result per ``(source, track)`` plus one ``<source>-macro`` result,
the encoder alone as the column, and ``map`` renamed to ``mrr``::

    {"variant": "box-hard",  "metrics": {"enc": {"mrr": 0.41, ...}}}
    {"variant": "box-macro", "metrics": {"enc": {"mrr": ..., "neg_per_obj_mean": ...}}}

The rename is a correction, not a cosmetic change: the value is the mean
reciprocal rank of the positive caption (``1/rank`` averaged over objects). In
the FG-OVD literature ``mAP`` means *detection* mAP, a different quantity, so a
column called AP invited a direct (wrong) comparison with published FG-OVD
numbers.

The canonical form this module produces
---------------------------------------
:func:`normalize_fg_ovd_results` maps **both** layouts onto one shape: the
legacy *table shape* (one entry per base variant, ``"<enc> · <Track>"`` /
``"<enc> · macro (N tracks)"`` columns — what the readers' grouping logic is
built around) with the **new metric name** ``mrr`` (legacy ``map`` is renamed;
the value is untouched). Readers call it once on a file's ``results`` list and
then only ever see ``mrr``.

Detection is structural, not date- or path-based: an FG-OVD entry is in the
new layout iff its column names carry no ``" · "`` separator. A new-layout
variant is ``"<base>-<suffix>"`` where ``suffix`` is a track key or ``macro``;
``<base>`` may itself carry a readout suffix (``box_mask_inversion``), which the
readers keep handling exactly as before.

Non-FG-OVD entries pass through untouched and in their original order.
"""

from __future__ import annotations

from evaluation.dense.fg_ovd.loader import TRACK_DISPLAY

TASK = "fg_ovd_ranking"
SEP = " · "
#: Legacy metric key → current one (same value, corrected name).
METRIC_RENAMES = {"map": "mrr"}


def _rename_metrics(metrics: dict) -> dict:
    return {METRIC_RENAMES.get(k, k): v for k, v in metrics.items()}


def _is_new_layout(entry: dict) -> bool:
    cols = list((entry.get("metrics") or {}).keys())
    return bool(cols) and not any(SEP in c for c in cols)


def _split_variant(variant: str) -> tuple[str, str]:
    """``"box-hard" -> ("box", "hard")``; fail fast on anything unexpected —
    a silently mis-split variant would put a track's numbers in the wrong row."""
    base, dash, suffix = variant.rpartition("-")
    if not dash or (suffix != "macro" and suffix not in TRACK_DISPLAY):
        raise ValueError(
            f"FG-OVD result variant {variant!r} has per-encoder columns (the renamed "
            f"layout) but no '-<track>' / '-macro' suffix; known tracks: "
            f"{sorted(TRACK_DISPLAY)}")
    return base, suffix


def normalize_fg_ovd_results(results: list[dict]) -> list[dict]:
    """Return ``results`` with every FG-OVD entry in the canonical form (see the
    module docstring). Input is not mutated."""
    out: list[dict] = []
    merged: dict[str, dict] = {}       # base variant -> the legacy-shaped entry
    n_tracks: dict[str, int] = {}
    macro_pending: dict[str, dict] = {}
    for entry in results:
        if not isinstance(entry, dict) or entry.get("task") != TASK:
            out.append(entry)
            continue
        if not _is_new_layout(entry):
            out.append({**entry, "metrics": {
                col: _rename_metrics(m) for col, m in (entry.get("metrics") or {}).items()}})
            continue
        base, suffix = _split_variant(str(entry.get("variant") or ""))
        legacy = merged.get(base)
        if legacy is None:
            # Keyed by first appearance so the table order follows the producer.
            legacy = {k: v for k, v in entry.items() if k != "metrics"}
            legacy.update(variant=base, metrics={}, seconds=0.0)
            merged[base] = legacy
            n_tracks[base] = 0
            out.append(legacy)
        # Every per-track result repeats the task's wall time; keep the max.
        legacy["seconds"] = max(float(legacy["seconds"]), float(entry.get("seconds") or 0.0))
        if suffix == "macro":
            # The macro entry carries the full protocol note (per-track notes
            # are one-liners), so it is the legacy entry's note.
            legacy["note"] = entry.get("note", legacy.get("note"))
            macro_pending[base] = entry["metrics"]
            continue
        n_tracks[base] += 1
        for enc, m in entry["metrics"].items():
            legacy["metrics"][f"{enc}{SEP}{TRACK_DISPLAY[suffix]}"] = _rename_metrics(m)
    # Macro columns last (legacy order), labelled with the track count the
    # producer actually averaged over.
    for base, metrics in macro_pending.items():
        for enc, m in metrics.items():
            merged[base]["metrics"][f"{enc}{SEP}macro ({n_tracks[base]} tracks)"] = (
                _rename_metrics(m))
    return out
