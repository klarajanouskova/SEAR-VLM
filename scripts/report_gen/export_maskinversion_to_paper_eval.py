"""Export the MaskInversion region results into the paper_eval unified-table tree.

Same mechanism as ``export_alphaclip_to_paper_eval.py``: the unified report
(``scripts/report_gen/paper_eval_unified_report.py``) builds its table by globbing
``<root>/<tag>/region_recognition/<ds>/<model>/results.json`` — never from a
hand-written table — so the way to get MaskInversion into that report is to write
our numbers into that layout.

MaskInversion (arXiv:2407.20034) does NOT change the weights: it optimises a
localized embedding per region at test time on a FROZEN CLIP-L/14@336, i.e. the
*same checkpoint* the report already carries as ``base_CLIP-L-336``. So this is
not a new model — it is a new READOUT of an existing one, and the report models
readout as a ROW property (``model::readout``). Hence ``ROWS`` maps our row onto
the existing ``base_CLIP-L-336`` model directory and lets the ``readout`` field
in each results.json split it into its own row. That also means no MODEL_META
entry is needed: ``_meta_key`` strips the readout back to ``base_CLIP-L-336``,
which the report already knows the provenance of.

    python scripts/report_gen/export_maskinversion_to_paper_eval.py

Only the ``mask_inversion`` row is exported. The run's two controls are left out
on purpose:
  * ``clip_full_image`` already exists in the tree from the Alpha-CLIP export,
    and reproduces it EXACTLY (COCO 25.9427, SACo metaclip 5.5600, wiki_common
    87.0347, crowded 12.2439, IN-A 49.8400, ObjectNet 43.8247 — identical to 4+
    decimals), so re-writing it would only risk clobbering another run's file.
  * ``clip_crop`` would fill a real gap (the report has no CLIP-L/336 crop
    column at all — see its "two families of cells are incomplete" caveat), but
    it is NOT the same protocol as the ``paper_eval_crop`` tree those columns
    come from, so filing it under the shared ``crop`` readout would fake an
    apples-to-apples comparison. It stays in the MaskInversion results json.

The hyperparameters are read out of the merged json's ``mask_inversion`` block
and rendered into the readout label, so the table always states the protocol the
numbers were actually produced under; a future run at other settings lands in
its own row rather than silently overwriting this one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

#: (our dataset, region_source) -> (paper_eval tag, metric SOURCE prefix).
#:
#: A column is keyed by (dataset, REGION SOURCE), never by dataset alone: two
#: runs over the same images with different region sources are looking at
#: different regions. This is deliberately the SAME mapping as
#: ``export_alphaclip_to_paper_eval.COLUMN`` — both runs come from the same
#: ``conf/eval/alphaclip_region.yaml`` dataset block, so a divergence here would
#: mean the two rows are not on the same regions.
#: Unmapped combinations raise rather than guess.
COLUMN = {
    ("coco", "gt"):                       ("coco_instances",     "mask"),
    ("saco_metaclip", "gt"):              ("saco_metaclip_a",    "mask"),
    ("saco_wiki_common", "gt"):           ("saco_wiki_common_a", "mask"),
    ("saco_crowded", "gt"):               ("saco_crowded_a",     "mask"),
    # The remaining SACo protocol-A domains (conf/eval/maskinversion_region_s2l_gaps.yaml),
    # which with the four above complete the six-domain SACo mean. Short config
    # names -> full split tags, exactly as in export_alphaclip_to_paper_eval.COLUMN.
    ("saco_sa1b", "gt"):                  ("saco_sa1b_a",        "mask"),
    ("saco_attributes", "gt"):            ("saco_attributes_a",  "mask"),
    ("saco_fg_food", "gt"):               ("saco_fg_food_a",     "mask"),
    ("saco_fg_sports", "gt"):             ("saco_fg_sports_equipment_a", "mask"),
    # ReImageNet ships BOXES; the column conditions on the SAM3 box-prompted mask
    # (min_distinct_classes: 2 hard subset), same contract as the Alpha-CLIP row.
    ("reimagenet", "sam3_gtbox_mask"):    ("reimagenet_hard",    "sam3_gtbox_mask"),
    # no GT region exists on these — SAM3 is text-prompted with the GT label
    ("imagenet_a", "sam3_gtlabel_mask"):  ("imagenet_a",         "sam3_gtlabel_mask"),
    ("objectnet", "sam3_gtlabel_mask"):   ("objectnet",          "sam3_gtlabel_mask"),
    # VG ships no masks. SAM3 box-prompted masks == the existing `vg` column;
    # the raw GT box as a rectangle is a DIFFERENT region -> its own column.
    ("visual_genome", "sam3_gtbox_mask"): ("vg",                 "sam3_gtbox_mask"),
    ("visual_genome_box", "gt"):          ("vg_box",             "mask"),
}

#: Datasets we never export.
#:
#: ImageNet-S is measured by this suite (and MaskInversion LOSES there — 67.25
#: vs 77.46 for the crop control), but the report's ``imagenet_s:*`` columns come
#: from a different runner and a different prompt template
#: (``report.imagenet_s_json`` -> masked-classification, "a photo of a {}."),
#: so those cells are not comparable with ours. Putting our number in one of
#: them would be wrong; inventing a parallel column family is a report-side
#: decision, not an export-side one. Alpha-CLIP is skipped for the same reason.
SKIP = {"imagenet_s"}

#: row name in the results json -> the model DIRECTORY it is written under.
#: MaskInversion leaves the weights untouched, so that is the base checkpoint.
#: our results-json row name -> the report's model directory. The DEFAULT is the
#: published CLIP-L column; a run over a different backbone (the SigLIP2-L ladder
#: of conf/eval/maskinversion_region_s2l.yaml) overrides it from its own export
#: config via `rows:`, so one script serves both without either hardcoding the
#: other's rows. Rows absent from a results file are skipped, so listing a row a
#: given run did not produce is harmless.
ROWS = {"mask_inversion": "base_CLIP-L-336"}

#: Rows whose label is NOT built from the `mask_inversion` hyperparameter block.
#: `key_bias_pool` optimises a per-key bias in the MAP attention, not the
#: query-side embedding, and its iteration count is its own — so it reads the
#: `key_bias` block instead, and gets a label that says so.
KEY_BIAS_ROWS = {"key_bias_pool"}

#: Row name -> the protocol-free base of its readout label. The resolution and
#: iteration count are appended from the run's own MEASURED hyperparameters, so a
#: shard can never be labelled with a protocol it did not run. Must stay in step
#: with `_MASKINV_LADDER` in paper_eval_unified_report.py — the bench shards of
#: the same ladder have to land on the same rows as these region-grid ones.
#: Keyed by the eval config's `methods[].name`. Both spellings of each rung are
#: listed because the row name and the readout KIND differ on this surface
#: (`mi_cropinit` names the `mask_inversion_cropinit` kind) and a config may
#: reasonably use either.
ROW_LABELS = {
    "mask_inversion": "MaskInversion",
    "mi_cropinit": "MaskInversion + crop init",
    "mask_inversion_cropinit": "MaskInversion + crop init",
    "mi_denoised": "MaskInversion + sink denoising",
    "mask_inversion_denoised": "MaskInversion + sink denoising",
    "mi_adapted": "MaskInversion + crop init + denoising",
    "mask_inversion_adapted": "MaskInversion + crop init + denoising",
    "key_bias_pool": "MAP key-bias pooling",
}

#: Tags where the report's macro columns are populated for the other rows
#: (``macro_recompute.json`` covers exactly coco_instances / imagenet_a /
#: reimagenet_hard). Our runner measures macro everywhere, but exporting it for
#: a tag no other row has would create a column with a single occupant, and on
#: SACo/VG a per-class mean over per-image phrase sets is not the same quantity
#: the report's macro metric describes.
MACRO_TAGS = {"coco_instances", "imagenet_a"}

#: our metric name -> the report's alias key (see ``_METRIC_ALIASES`` there).
#: ``region_top1_macro`` is NOT an alias the report knows; ``top1_macro`` is.
MACRO_KEYS = {"region_top1_macro": "top1_macro", "region_top5_macro": "top5_macro"}


def anchor_alpha(hp: dict, row: str = "mask_inversion") -> float:
    """The run's anchor regulariser, or 0.0 for a rung that does not use one.

    The anchor (paper 4.2: ``alpha * (1 - cos(LET, global))``) is a PROTOCOL
    knob — the RefCOCO sweep moves top-1 by 6.4 points and FG-OVD mAP by 11 —
    so two alphas are two readouts and must never share a row. It is REQUIRED to
    be present rather than defaulted: an absent key means the run predates the
    knob and we do not know which protocol produced the numbers.

    ``key_bias_pool`` optimises a per-key bias against the mask, not a query-side
    embedding anchored to the global token; there is no anchor term in its
    objective, so it reports none whatever the MaskInversion block says.
    """
    if row in KEY_BIAS_ROWS:
        return 0.0
    if hp.get("alpha") is None:
        raise KeyError(
            "mask_inversion block has no `alpha` — refusing to label the row with "
            "an unknown anchor regulariser"
        )
    return float(hp["alpha"])


def readout_label(hp: dict, row: str = "mask_inversion",
                  kb: dict | None = None) -> str:
    """Row label for the readout column, built from the MEASURED settings.

    ``row`` selects the ladder rung (see :data:`ROW_LABELS`). A ``key_bias_pool``
    row takes its iterations/lr from ``kb`` (the run's ``key_bias`` block) while
    still reporting the ``mask_inversion`` block's resolution — that rung shares
    the engine and the target masks, so the resolution is genuinely the same one.

    A non-zero anchor is spelled EXACTLY as the bench harvest spells it
    (``_MASKINV_ANCHOR_RE`` in paper_eval_unified_report.py, which reads it out
    of the shard's directory name), so the region-grid and refexp/FG-OVD cells of
    one alpha land on the SAME row. alpha=0 leaves the label byte-identical to
    the published one — every cell exported so far is alpha=0.
    """
    base = ROW_LABELS.get(row)
    if base is None:
        raise KeyError(f"no readout label for row {row!r} — add it to ROW_LABELS")
    missing = [k for k in ("iterations", "lr", "image_size") if hp.get(k) is None]
    if missing:
        raise KeyError(
            f"mask_inversion block is missing {missing} — refusing to label the row "
            "with an unknown protocol"
        )
    opt = hp
    if row in KEY_BIAS_ROWS:
        if not kb or kb.get("iterations") is None or kb.get("lr") is None:
            raise KeyError(
                f"row {row!r} needs the run's `key_bias` block (iterations/lr) — "
                "refusing to label it with MaskInversion's hyperparameters"
            )
        opt = kb
    alpha = anchor_alpha(hp, row)
    suffix = "" if alpha == 0.0 else f" · anchor α={alpha:g}"
    return (f"{base} ({opt['iterations']} it · lr {opt['lr']:g} · "
            f"{hp['image_size']}px{suffix})")


def dest_slug(ds: str, row: str, hp: dict) -> str:
    """Directory name for one (dataset, rung) cell — anchor-aware.

    The report keys a row by (model dir, readout label), so this directory is
    free — but it is also the only thing keeping two exports off each other's
    files. Two alphas produce two rows and therefore need two directories, or
    the second export would silently overwrite the first alpha's numbers under
    the first alpha's label. Kept 1:1 with :func:`readout_label`'s suffix.
    """
    alpha = anchor_alpha(hp, row)
    return f"{ds}__{row}" if alpha == 0.0 else f"{ds}__{row}_a{alpha:g}"


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="report_gen/export_maskinversion_to_paper_eval")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    # Sources are read in order and the FIRST file providing a dataset wins, so a
    # shard merged later cannot silently displace an already-exported column.
    sources = [Path(str(x)) for x in cfg.src_json]
    payload: dict = {"datasets": {}, "seed": 0}
    provenance: dict[str, str] = {}
    hp: dict | None = None
    kb: dict | None = None
    for src in sources:
        if not src.is_file():
            print(f"  (no {src.name})")
            continue
        blk = json.loads(src.read_text())
        if hp is None:
            hp = dict(blk["mask_inversion"])
        elif dict(blk["mask_inversion"]) != hp:
            raise ValueError(
                f"{src.name} was produced under different MaskInversion "
                f"hyperparameters:\n  {blk['mask_inversion']}\n  {hp}\n"
                "Refusing to put two protocols in one row."
            )
        if blk.get("key_bias") is not None:
            if kb is None:
                kb = dict(blk["key_bias"])
            elif dict(blk["key_bias"]) != kb:
                raise ValueError(
                    f"{src.name} was produced under different key-bias "
                    f"hyperparameters:\n  {blk['key_bias']}\n  {kb}\n"
                    "Refusing to put two protocols in one row."
                )
        payload["seed"] = blk.get("seed", 0)
        for ds, entry in blk["datasets"].items():
            if ds not in payload["datasets"]:
                payload["datasets"][ds] = entry
                provenance[ds] = src.name
    if not payload["datasets"]:
        raise FileNotFoundError(f"no MaskInversion results found in {sources}")

    # `rows:` lets a run over another backbone (the SigLIP2-L ladder) supply its
    # own row -> model mapping instead of the CLIP-L default.
    rows = ({str(k): str(v) for k, v in cfg.rows.items()}
            if cfg.get("rows") is not None else dict(ROWS))
    # Provenance for the per-cell note. Stated by the export config rather than
    # inferred, so a note can never claim a backbone the run did not use.
    backbone = str(cfg.get("backbone_note", "CLIP-L/14@336"))
    src_config = str(cfg.get("src_config", "conf/eval/maskinversion_region.yaml"))
    readouts = {row: readout_label(hp, row, kb) for row in rows}
    out_root = Path(str(cfg.path.out)) / str(cfg.results_root)
    for row, label in readouts.items():
        print(f"readout[{row}]: {label}")

    n = 0
    exported_rows: set[str] = set()
    for ds, blk in payload["datasets"].items():
        if ds in SKIP:
            print(f"  skip {ds} (not comparable with the report's columns)")
            continue
        src_key = str(blk.get("region_source", "gt"))
        entry = COLUMN.get((ds, src_key))
        if entry is None:
            raise KeyError(
                f"no column mapped for dataset={ds!r} region_source={src_key!r}. "
                "Add it to COLUMN — merging it into an existing column would put "
                "differently-conditioned regions in the same cell."
            )
        tag, source = entry
        for row, model in rows.items():
            res = blk["methods"].get(row)
            if res is None:
                continue
            m = res["metrics"]
            metrics = {
                f"{source}/region_top1": m["region_top1"],
                f"{source}/n_regions": float(m["n_regions"]),
                f"{source}/avg_candidates": m["avg_candidates"],
            }
            if m.get("region_top5") is not None:
                metrics[f"{source}/region_top5"] = m["region_top5"]
                metrics[f"{source}/n_top5_regions"] = float(
                    m.get("n_top5_regions", m["n_regions"]))
            if m.get("neg_outrank_rate") is not None:
                metrics[f"{source}/neg_outrank_rate"] = m["neg_outrank_rate"]
            if tag in MACRO_TAGS:
                for raw, key in MACRO_KEYS.items():
                    if m.get(raw) is not None:
                        metrics[f"{source}/{key}"] = m[raw]

            # `<ds>__<row>[_a<alpha>]` keeps this file off every other export's
            # path: the report keys the column by the TAG directory (parents[3])
            # and the row by (model dir, readout), so the directory in between is
            # free and is used here purely to avoid clobbering.
            dest = out_root / tag / "region_recognition" / dest_slug(ds, row, hp) / model
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "results.json").write_text(json.dumps({
                "schema_version": 1,
                "task": "region_recognition",
                "dataset": tag,
                "model": model,
                "split": src_key,
                "n_images": int(blk["n_images"]),
                "limit": 0,          # 0 = full split; every dataset ran limit=-1
                "seed": int(payload.get("seed", 0)),
                "score_space": "cosine",
                # Readout is a ROW property in the report: same eval, same
                # regions, same checkpoint — only the way the region is read out
                # of the frozen model differs.
                "readout": readouts[row],
                "metrics": metrics,
                "note": (
                    f"[{row}] MaskInversion (arXiv:2407.20034) and its SigLIP2 "
                    f"adaptations on a FROZEN {backbone}: a localized embedding is "
                    "optimised per region at test time against the region mask (no "
                    "weight update, no patch pooling); the key_bias_pool rung "
                    "instead optimises a per-key bias inside the MAP attention. "
                    f"Hyperparameters: {json.dumps(hp, sort_keys=True)}"
                    + (f", key_bias: {json.dumps(kb, sort_keys=True)}" if kb else "")
                    + f". Region source: {src_key}. Produced by "
                    f"{src_config}; merged by "
                    "scripts/eval/merge_maskinversion_region.py."
                ),
            }, indent=2))
            n += 1
            exported_rows.add(row)
            print(f"  {tag:<22} {row:<15} <- {provenance[ds]}")
    # A row declared in `rows:` that matched NO dataset is a silent data loss —
    # the loop above just `continue`s past a name the results json does not have,
    # so a stale or misspelled row (the eval config names the rung `mi_cropinit`
    # while its KIND is `mask_inversion_cropinit`) would drop a whole rung from
    # the table with no output at all. Fail instead.
    missing = sorted(set(rows) - exported_rows)
    if missing:
        seen = sorted({r for blk in payload["datasets"].values()
                       for r in blk.get("methods", {})})
        raise KeyError(
            f"rows {missing} produced no cells — no dataset in the source has "
            f"those method names. Rows present in the results: {seen}. "
            "Fix `rows:` (keys are the eval config's methods[].name, NOT the "
            "readout kind) rather than shipping a table missing a rung."
        )
    print(f"\nwrote {n} results.json under {out_root}")
    print("regenerate the table:  python scripts/report_gen/paper_eval_unified_report.py")


if __name__ == "__main__":
    main()
