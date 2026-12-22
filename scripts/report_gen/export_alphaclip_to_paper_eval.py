"""Export the Alpha-CLIP region results into the paper_eval unified-table tree.

`scripts/report_gen/paper_eval_unified_report.py` builds its table by globbing
``<root>/<tag>/region_recognition/<ds>/<model>/results.json`` — never from a
hand-written table — so the way to get Alpha-CLIP into that report is to write
our numbers into that layout rather than editing the HTML (which is generated
and would be overwritten).

Alpha-CLIP's native conditioning (the region as a soft mask on the alpha
channel) is a READOUT the paper_eval grid does not otherwise have, and that
report models readouts as *column families* (``crop:<ds>``, ``imagenet_s:<var>``),
so this writes a parallel ``alpha_root`` tree consumed with the ``alpha:`` prefix.

    python scripts/report_gen/export_alphaclip_to_paper_eval.py

Only the ``alpha`` row is exported: ``clip_crop`` / ``clip_full_image`` duplicate
rows the paper_eval sweep already produced on the same checkpoint (see the
cross-check note in the report), and re-writing them would overwrite another
run's results.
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

#: our dataset name -> the paper_eval TAG directory (the report keys columns by
#: tag, and the two vocabularies differ: coco -> coco_instances, VG -> vg, and
#: SACo carries the annotator suffix).
#: (our dataset, region_source) -> (paper_eval tag, metric SOURCE prefix).
#:
#: A column is keyed by (dataset, REGION SOURCE), never by dataset alone: two
#: runs over the same images with different region sources are looking at
#: different regions, so they are different evals and must not share a column.
#: Where the source matches an existing paper_eval column we merge into it as a
#: new model row; where it does not, it gets its own column.
#: Unmapped combinations raise rather than guess — that is the whole point.
COLUMN = {
    ("coco", "gt"):                       ("coco_instances",     "mask"),
    ("saco_metaclip", "gt"):              ("saco_metaclip_a",    "mask"),
    ("saco_wiki_common", "gt"):           ("saco_wiki_common_a", "mask"),
    ("saco_crowded", "gt"):               ("saco_crowded_a",     "mask"),
    # The four remaining SACo-Gold domains, run separately. Our
    # dataset names are the config's short forms; the paper_eval tags carry the
    # full split name plus the annotator suffix (protocol A), so the two
    # vocabularies differ on `saco_fg_sports` -> `saco_fg_sports_equipment_a`.
    ("saco_attributes", "gt"):            ("saco_attributes_a",  "mask"),
    ("saco_fg_sports", "gt"):             ("saco_fg_sports_equipment_a", "mask"),
    ("saco_fg_food", "gt"):               ("saco_fg_food_a",     "mask"),
    ("saco_sa1b", "gt"):                  ("saco_sa1b_a",        "mask"),
    # ReImageNet ships BOXES; the paper_eval column conditions on the SAM3
    # box-prompted mask, so the tag carries the `_hard` subset name (the config
    # pins min_distinct_classes: 2, matching the detector precompute).
    ("reimagenet", "sam3_gtbox_mask"):    ("reimagenet_hard",    "sam3_gtbox_mask"),
    # no GT region exists on these — SAM3 is text-prompted with the GT label
    ("imagenet_a", "sam3_gtlabel_mask"):  ("imagenet_a",         "sam3_gtlabel_mask"),
    ("objectnet", "sam3_gtlabel_mask"):   ("objectnet",          "sam3_gtlabel_mask"),
    # VG ships no masks. SAM3 box-prompted masks == the existing `vg` column;
    # the raw GT box as a rectangle is a DIFFERENT region -> its own column.
    ("visual_genome", "sam3_gtbox_mask"): ("vg",                 "sam3_gtbox_mask"),
    # prefix "mask": the region IS delivered as an alpha map, just a rectangular
    # one, and the report only accepts its known source prefixes (_SOURCE_PREFIXES)
    # — anything else is silently dropped. The column label carries "(GT box)".
    ("visual_genome_box", "gt"):          ("vg_box",             "mask"),
    # the same box conditioning under its pre-split dataset name (runs made
    # before `visual_genome` was pinned to sam3_gtbox_mask)
    ("visual_genome", "gt"):              ("vg_box",             "mask"),
}

#: datasets we never export (sourced elsewhere in the report, or not a region eval)
SKIP = {"imagenet_s"}   # report.imagenet_s_json owns those columns

#: row -> {model dir, readout label, note}. The report strips the ``<source>/``
#: prefix off metric keys for the region grid (``strip_source=True``).
#:
#: Overridable from config (`rows:`), because this exporter's shape — read an
#: alphaclip_region.json, write the paper_eval region layout — is not specific to
#: Alpha-CLIP: any backbone evaluated through scripts/eval/alphaclip_region.py
#: produces the same file.
DEFAULT_ROWS: dict[str, dict[str, str]] = {
    "alpha": {
        "model": "base_AlphaCLIP-L-336",
        "readout": "alpha channel",
        "note": ("Alpha-CLIP's native readout: the GT region is supplied as a soft "
                 "mask on the model's alpha channel and the ViT is re-encoded per "
                 "region (NOT patch pooling)."),
    },
}


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="report_gen/export_alphaclip_to_paper_eval")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    # Read every source in order; the FIRST file providing a dataset wins.
    # `alphaclip_region.superseded.json` holds datasets measured under an earlier
    # ROW SET (before the redundant Alpha-CLIP `crop` row was dropped). The
    # `alpha` row is an independent forward pass — which other rows ran beside it
    # cannot change its numbers — so those results are still valid and are picked
    # up here rather than being re-measured for 70 GPU-minutes.
    rows_cfg = {str(k): dict(v) for k, v in (cfg.get("rows") or DEFAULT_ROWS).items()}
    written: dict[Path, str] = {}   # dest -> row, see the guard below
    sources = [Path(str(x)) for x in cfg.src_json]
    merged: dict = {"datasets": {}, "seed": 0}
    provenance: dict[str, str] = {}
    for src in sources:
        if not src.is_file():
            print(f"  (no {src.name})")
            continue
        payload_i = json.loads(src.read_text())
        merged["seed"] = payload_i.get("seed", 0)
        for ds, blk in payload_i["datasets"].items():
            if ds not in merged["datasets"]:
                merged["datasets"][ds] = blk
                provenance[ds] = src.name
    if not merged["datasets"]:
        raise FileNotFoundError(f"no Alpha-CLIP results found in {sources}")
    payload = merged
    out_root = Path(str(cfg.path.out)) / str(cfg.results_root)

    n = 0
    for ds, blk in payload["datasets"].items():
        if ds in SKIP:
            print(f"  skip {ds} (owned by another report source)")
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
        for row, spec in rows_cfg.items():
            model = str(spec["model"])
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
                metrics[f"{source}/n_top5_regions"] = float(m.get("n_top5_regions", m["n_regions"]))
            # The driver's own per-class means — carried through ONLY where a
            # per-class mean means anything, i.e. where every region was scored
            # against the same full vocabulary.
            #
            # The driver computes `region_top1_macro` unconditionally, including
            # on SACo-Gold and Visual Genome, where candidates are a per-IMAGE
            # phrase set (SACo: 5,531 distinct phrases but ~36 per region). There
            # a "class" is a phrase that may occur in one image against its own
            # distractors, so the mean over classes is not the closed-vocabulary
            # quantity the column header claims and is not comparable across
            # rows. conf/eval/recompute_macro.yaml makes the same call by listing
            # only closed-vocabulary tags; this is that judgement applied to the
            # export, derived from the data rather than from a second tag list
            # that could drift out of step with it.
            #
            # Without these the row's macro can only come from that offline
            # recomputation, which is keyed by (dataset, model) with no readout
            # and so reaches only a model's DEFAULT-readout row — leaving every
            # readout row of an alpha backbone blank. See the note on
            # `region_top1_macro` in paper_eval_unified_report._METRIC_ALIASES.
            n_distinct = blk.get("info", {}).get("n_distinct_candidates")
            closed_vocab = (
                n_distinct is not None and m.get("avg_candidates") is not None
                and abs(float(m["avg_candidates"]) - float(n_distinct)) < 1e-6
            )
            if closed_vocab:
                for macro in ("region_top1_macro", "region_top5_macro"):
                    if m.get(macro) is not None:
                        metrics[f"{source}/{macro}"] = m[macro]
            dest = out_root / tag / "region_recognition" / ds / model
            # One model DIRECTORY is one row: harvest_region reads the model name
            # off the dir and the readout out of the json, so two rows sharing a
            # model dir means the second silently overwrites the first — the
            # table then shows one readout's numbers under the other's label.
            if dest in written:
                raise SystemExit(
                    f"rows {written[dest]!r} and {row!r} both map to {dest} — one "
                    "would overwrite the other. Give them distinct `model` names "
                    "in `rows:` (and a MODEL_ALIASES entry to fold them back onto "
                    "one table row), or export only one of them."
                )
            written[dest] = row
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "results.json").write_text(json.dumps({
                "schema_version": 1,
                "task": "region_recognition",
                "dataset": tag,
                "model": model,
                "split": str(blk.get("region_source", "gt")),
                "n_images": int(blk["n_images"]),
                # 0 = full split. Our config runs every dataset at limit=-1, and
                # the report flags any non-zero limit as a subset column.
                "limit": 0,
                "seed": int(payload.get("seed", 0)),
                "score_space": "cosine",
                # The report treats readout as a ROW property (a description
                # column), not a separate dataset column — the eval is identical,
                # only the readout differs.
                "readout": str(spec["readout"]),
                "metrics": metrics,
                "note": (
                    f"[{row}] {spec['note']} Region source: "
                    f"{blk.get('region_source', 'gt')}."
                ),
            }, indent=2))
            n += 1
            print(f"  {tag:<22} {row:<6} <- {provenance[ds]}")
    print(f"\nwrote {n} results.json under {out_root}")
    print("regenerate the table:  python scripts/report_gen/paper_eval_unified_report.py")


if __name__ == "__main__":
    main()
