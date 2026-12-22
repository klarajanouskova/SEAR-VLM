"""Mask-native region recognition: Alpha-CLIP (alpha channel) vs CLIP-L (crop).

Alpha-CLIP takes the region through its alpha channel and re-encodes the ViT, a
contract the shared (patch-pooling) region_recognition task cannot express — so
this is its own entry point. It still reuses the repo's GT-instance loaders
(``load_benchmark_dataset``), per-image candidate vocabularies, region-source
resolution (precomputed SAM3 masks) and ``RegionRecognitionMeter``, so the
numbers line up with the region suite.

    python scripts/eval/alphaclip_region.py
    python scripts/eval/alphaclip_region.py 'datasets_filter=[saco_wiki_common]'

Config: ``conf/eval/alphaclip_region.yaml``. Writes a json (metrics + per-row
timing + region provenance) under the report dir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from util.path_config import setup


def _fmt_table(name: str, per_method: dict, info: dict) -> str:
    head = (
        f"\n== {name} ==  ({info['n_regions']} regions, "
        f"{info['n_distinct_candidates']} distinct candidates, "
        f"{info['localization_misses']} localization misses)\n"
        f"{'row':<17}{'top1':>8}{'top5':>8}{'cands':>8}{'reg/s':>9}{'ms/fwd':>9}{'wall_s':>9}\n"
    )
    rows = []
    for method, blk in per_method.items():
        m, t = blk["metrics"], blk["timing"]
        top5 = m.get("region_top5")
        rows.append(
            f"{method:<17}{m.get('region_top1', float('nan')):>8.4f}"
            f"{(f'{top5:.4f}' if top5 is not None else '-'):>8}"
            f"{m.get('avg_candidates', 0):>8.1f}"
            f"{t['regions_per_s']:>9.1f}{t['ms_per_forward_item']:>9.2f}{t['wall_s']:>9.1f}"
        )
    return head + "\n".join(rows)


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/alphaclip_region")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)

    import torch

    from datasets.transforms import build_eval_transform_for_vlm
    from evaluation.dense.alphaclip_region.runner import (
        _MI_KINDS, KeyBiasOptions, MaskInversionOptions, MethodSpec, RegionModel,
        run_alphaclip_region,
    )
    from evaluation.dense.region_embedders import KEY_BIAS_READOUT
    from evaluation.dense.samples import load_benchmark_dataset
    from models import load_model
    from models.finetune_adapter import build_finetune_adapter
    from util.cuda import cuda_usable
    from util.path_config import report_out_dir

    # A silent CPU fallback is a TRAP for this eval: MaskInversion runs ~50x
    # slower on CPU, so a multi-hour run quietly becomes a multi-DAY one with
    # nothing in the log saying why (observed 2026-07-20 — a co-tenant job on a
    # shared unified-memory GB10 made every CUDA allocation fail, and the run
    # degraded to CPU without a word). Fail loudly instead; set
    # `allow_cpu_fallback=true` to opt back in deliberately.
    want_cuda = str(cfg.models.device).startswith("cuda")
    use_gpu = want_cuda and cuda_usable()
    if want_cuda and not use_gpu and not bool(cfg.get("allow_cpu_fallback", False)):
        raise RuntimeError(
            f"models.device={cfg.models.device!r} but CUDA is not usable "
            "(cuda_usable() probe failed — the device may be busy, or another "
            "process is holding the unified-memory pool). Refusing to fall back "
            "to CPU silently: MaskInversion is ~50x slower there. Re-run when the "
            "GPU is free, pick another host, or pass allow_cpu_fallback=true."
        )
    device = torch.device(cfg.models.device if use_gpu else "cpu")
    autocast_dtype = (
        torch.bfloat16 if (str(cfg.mixed_precision) == "bf16" and use_gpu) else None
    )

    # Identifies THIS config's outputs (results json + prediction stores), so
    # two configs evaluating the same dataset never overwrite each other.
    run_tag = str(cfg.get("run_tag") or
                  Path(str(cfg.get("out_name", "alphaclip_region.json"))).stem)

    method_specs = [
        MethodSpec(name=str(m.name), kind=str(m.kind), model=str(m.model))
        for m in cfg.methods
    ]
    # MaskInversion hyperparameters, required only when a rung of the ladder is
    # requested (the runner fails fast rather than defaulting them silently).
    # `key_bias_pool` needs this block too — it reads the engine + geometry half
    # of it, so it sees the same pixels and matches the same masks as the
    # MaskInversion rows it is read against.
    mi_options = kb_options = None
    if any(s.kind in _MI_KINDS for s in method_specs):
        mi = cfg.get("mask_inversion")
        if mi is None:
            raise ValueError(
                "a MaskInversion-family row is configured but the "
                "`mask_inversion:` block is missing — see "
                "conf/eval/maskinversion_region.yaml."
            )
        mi_options = MaskInversionOptions(
            iterations=int(mi.iterations), lr=float(mi.lr), alpha=float(mi.alpha),
            layer_index=int(mi.layer_index), image_size=int(mi.image_size),
            robust_norm_quantile=(
                None if mi.get("robust_norm_quantile") is None
                else float(mi.robust_norm_quantile)
            ),
            mask_size=int(mi.mask_size), max_regions=int(mi.max_regions),
            fast_decomposition=bool(mi.get("fast_decomposition", False)),
            denoise_quantile=(
                None if mi.get("denoise_quantile") is None
                else float(mi.denoise_quantile)
            ),
        )
        out_mi = OmegaConf.to_container(mi, resolve=True)
    if any(s.kind == KEY_BIAS_READOUT for s in method_specs):
        kb = cfg.get("key_bias")
        if kb is None:
            raise ValueError(
                f"a {KEY_BIAS_READOUT!r} row is configured but the `key_bias:` "
                "block is missing — see conf/eval/maskinversion_region.yaml."
            )
        kb_options = KeyBiasOptions(
            iterations=int(kb.iterations), lr=float(kb.lr),
            bias_l2=float(kb.bias_l2),
        )
        out_kb = OmegaConf.to_container(kb, resolve=True)

    # The alpha map is built under SQUASH geometry, so a non-squash image
    # transform would silently de-align mask from pixels — fail fast instead.
    if str(cfg.resize_mode) != "squash" and any(s.kind == "alpha" for s in method_specs):
        raise ValueError(
            f"resize_mode={cfg.resize_mode!r} with an 'alpha' row: the alpha map is "
            "squashed to the square input, so a resize+center-crop image transform "
            "would misalign it. Use resize_mode=squash, or drop the alpha rows."
        )

    # Load only the backbones the requested rows actually reference.
    needed = {s.model for s in method_specs}
    models: dict[str, RegionModel] = {}
    for key, entry in cfg.models_eval.items():
        if str(key) not in needed:
            continue
        vlm = load_model(str(entry.backbone), cfg=cfg, device=str(device))
        adapter = build_finetune_adapter(vlm)
        adapter.eval()
        # Optional off-native resolution (position embeddings interpolated), so a
        # baseline row can be run at the same pixels MaskInversion sees instead of
        # only at the checkpoint's native size. Must be a multiple of patch_size.
        res = entry.get("input_resolution")
        if res is not None:
            adapter.set_input_resolution(int(res))
        # Build the transform from the ADAPTER's size, not the processor's: the
        # processor always reports the native size, so a `models_eval` override
        # would otherwise feed native-size pixels to an off-native tower.
        transform = build_eval_transform_for_vlm(
            vlm, image_size=int(adapter.image_size), resize_mode=str(cfg.resize_mode),
        )
        models[str(key)] = RegionModel(
            key=str(key), vlm=vlm, adapter=adapter,
            supports_alpha=bool(entry.alpha),
            transform=transform,
        )

    # An EMPTY filter is always a mistake (usually a shell/env substitution that
    # produced ""), and silently evaluating nothing looks just like success —
    # the same trap as the DATASETS= sentinel fix upstream. Fail loudly.
    wanted = cfg.datasets_filter
    if wanted is not None and len(wanted) == 0:
        raise ValueError(
            "datasets_filter is an empty list — that would evaluate NOTHING. "
            "Use datasets_filter=null to mean 'every dataset'."
        )
    wanted = None if wanted is None else {str(w) for w in wanted}
    data_root = Path(cfg.path.data)

    # Predicted region sources read the persistent detector store; built lazily
    # and shared across datasets (SAM3 weights load once, and only if needed).
    shared: dict = {"localizers": None, "cache": None}

    def region_opts_for(entry, vocab):
        rs = entry.get("region_source")
        if rs is None:
            return None
        from evaluation.dense.localizers import build_localizers
        from evaluation.dense.region_source import (
            PredictedRegionCache, RegionSourceOptions,
        )

        if shared["cache"] is None:
            store = None
            if bool(cfg.get("use_prediction_store", False)):
                from localization.detection_store import DetectionStore
                store = DetectionStore.open_populated(
                    Path(str(cfg.path.predictions)) / "localization", data_root,
                )
            shared["cache"] = PredictedRegionCache(store=store)
            if bool(cfg.get("load_localizers", False)):
                shared["localizers"] = build_localizers(cfg, device, needs=(True, False))
            else:
                # Store-only: the precompute covered these splits in full, and a
                # store lookup needs nothing from SAM3 but its model_id (it is
                # part of the record's validation dict). Skipping the load saves
                # the weights + GPU memory AND makes a store MISS fail loudly
                # instead of silently re-running SAM3 for hours.
                from evaluation.dense.localizers import Localizers
                loc = Localizers()
                loc.sam3_model_id = str(cfg.encoders.sam3.model_id)
                shared["localizers"] = loc
        return RegionSourceOptions(
            region_source=str(rs.region_source),
            match_iou=float(rs.match_iou),
            sam_mask_threshold=float(rs.sam_mask_threshold),
            sam_score_threshold=float(rs.sam_score_threshold),
            sam_chunk_size=int(rs.sam_chunk_size),
            localizers=shared["localizers"],
            predicted_cache=shared["cache"],
            global_vocab=list(vocab),
        )

    out: dict = {
        "schema_version": 2,
        "models": {k: str(v.backbone) for k, v in cfg.models_eval.items() if str(k) in needed},
        "rows": [{"name": s.name, "kind": s.kind, "model": s.model} for s in method_specs],
        "resize_mode": str(cfg.resize_mode),
        "prompt_template": str(cfg.prompt_template),
        "batch_size": int(cfg.batch_size),
        "seed": int(cfg.seed),
        "mixed_precision": str(cfg.mixed_precision),
        "datasets": {},
    }
    if mi_options is not None:
        # Publish the hyperparameters alongside the numbers — a MaskInversion
        # row is meaningless without iterations/lr/resolution.
        out["mask_inversion"] = out_mi
    if kb_options is not None:
        out["key_bias"] = out_kb

    for entry in cfg.datasets:
        name = str(entry.name)
        if wanted is not None and name not in wanted:
            continue
        bench = OmegaConf.to_container(entry.bench, resolve=True)
        # `limit_override` caps IMAGES uniformly across datasets — for smoke runs
        # and timing probes, without editing each entry's own `limit`.
        lim_override = cfg.get("limit_override")
        limit = int(entry.limit) if lim_override is None else int(lim_override)
        samples, vocab = load_benchmark_dataset(
            bench, data_root, limit=limit, seed=int(cfg.seed), load_masks=True,
        )
        results, info = run_alphaclip_region(
            models, samples, vocab,
            method_specs=method_specs,
            prompt_template=str(cfg.prompt_template),
            batch_size=int(cfg.batch_size),
            device=device,
            autocast_dtype=autocast_dtype,
            region_opts=region_opts_for(entry, vocab),
            mi_options=mi_options,
            kb_options=kb_options,
        )
        per_method = {
            m: {"metrics": r.metrics, "timing": r.timing} for m, r in results.items()
        }
        # Per-region prediction store (the repo's evaluation/predictions.py format),
        # one per row: top-k + per-image candidate set + admissible targets. Every
        # metric above is recomputable from these WITHOUT a GPU — see
        # scripts/eval/alphaclip_region_recompute.py.
        if bool(cfg.get("dump_predictions", True)):
            from evaluation.dense.alphaclip_region.runner import RECORD_TOPK
            from evaluation.predictions import (
                PredictionsMeta, PredictionsStore, model_fingerprint,
            )
            for row, res in results.items():
                if not res.records:
                    continue
                spec = next(s for s in method_specs if s.name == row)
                # Scope by RUN TAG: the stores used to be keyed by
                # <dataset>/<row> alone, so a second config touching the same
                # dataset (e.g. the B/16 run vs the L/14 sweep) silently
                # OVERWROTE the first one's records — PredictionsStore.write is
                # not atomic and nothing distinguished the two models.
                store = PredictionsStore(
                    report_out_dir(cfg, str(cfg.out_subdir))
                    / "predictions" / run_tag / name / row
                )
                store.write(res.records, PredictionsMeta(
                    kind=str(cfg.get("predictions_kind", "alphaclip_region")),
                    task="region_recognition",
                    dataset=name,
                    split=str(bench.get("split", "")),
                    model=model_fingerprint(
                        label=f"{spec.model}:{spec.kind}", kind="backbone",
                        backbone=str(cfg.models_eval[spec.model].backbone),
                        content_hash=False,
                    ),
                    topk=RECORD_TOPK,
                    n_candidates=0,        # per-image candidate sets
                    target_kind="multi",   # admissible column set per region
                    limit=limit,
                ))
        rs = entry.get("region_source")
        out["datasets"][name] = {
            "limit_images": limit,
            "n_images": len(samples),
            "vocab_size": len(vocab),
            "region_source": (str(rs.region_source) if rs is not None else "gt"),
            "gt_masks_available": any(
                i.mask is not None for s in samples[:50] for i in s.instances
            ),
            "info": info,
            "methods": per_method,
        }
        print(_fmt_table(name, per_method, info))

    out_dir = report_out_dir(cfg, str(cfg.out_subdir))
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / str(cfg.get("out_name", "alphaclip_region.json"))
    # MERGE rather than clobber: a `datasets_filter` run adds/refreshes only its
    # own datasets, so the file accumulates across incremental runs instead of
    # silently dropping everything the previous invocation measured.
    if dest.is_file():
        try:
            prev = json.loads(dest.read_text())
        except json.JSONDecodeError:
            prev = None
        if isinstance(prev, dict) and prev.get("rows") == out["rows"]:
            merged = dict(prev["datasets"])
            merged.update(out["datasets"])
            out["datasets"] = merged
        elif isinstance(prev, dict):
            # Different row set => the old numbers are not comparable; keep them
            # aside rather than mixing two protocols in one "datasets" block.
            dest.with_suffix(".superseded.json").write_text(json.dumps(prev, indent=2))
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}  (datasets: {', '.join(sorted(out['datasets']))})")


if __name__ == "__main__":
    main()
