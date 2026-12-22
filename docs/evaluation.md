# Evaluation

Appendix D, Table 17 of the paper records the data splits, input geometry, candidate sets, and metric definitions. Smaller checks should use a distinct output directory. Use `limit=0` for full runs with the task runner and `limit=-1` with the dense runner. Keep the 5,000-image cap for the LVIS subset.

## Entry points

| Paper evaluation | Entry point or Hydra config | Inputs and metric |
| --- | --- | --- |
| COCO, SACo-Gold, Visual Genome, ReImageNet-hard | `scripts/eval/run.py`, `eval/sear_region` | COCO val2017 GT masks, six held-out SACo-Gold annotator-a domains with up to 20 verified-absent negatives per image, frozen VG-5k shard, and ReImageNet hard validation subset. VG and ReImageNet-hard use SAM3 box-prompted masks. Score region top-1. |
| PhraseCut and RefCOCO, RefCOCO+, RefCOCOg | `scripts/eval/dense_bench.py`, `eval/aaai_refexp` | PhraseCut test and RefCOCO/RefCOCO+ referred-mask classification, UNC and UMD splits for REC. Use the paper's GT and MAttNet candidate settings. Report top-1 or Acc@0.5. Serves every checkpoint family, see [checkpoint families](#checkpoint-families). |
| FG-OVD | `eval/aaai_fg_ovd` | Eight caption tracks, each with a positive caption and distractors. Use the GT boxes or PACO masks in the paper. Report the eight-track mean top-1. |
| LVIS | `eval/aaai_lvis` | LVIS v1 val 5k subset, 1,203 classes. Report micro top-1 over GT masks for Table 2. Serves every checkpoint family, see [checkpoint families](#checkpoint-families). |
| COCO-Stuff-171 and COCO-Object-81 class-mask retrieval | `eval/aaai_ovseg` | COCO val2017, GT class union masks, micro top-1. |
| COCO-Stuff-171 and COCO-Object-81 segmentation | `scripts/eval/ovseg_joint.py`, `eval/ovseg_joint_aaai_s1_qwen_large_hn` | Class-agnostic SAM2.1 proposals over 5,000 COCO val2017 images. Run `scripts/eval/precompute_ovseg_sam.py` with the same `--config-name` first: it writes the proposal cache that the scorer requires. Proposals are classified and pasted back following the TextRegion protocol. Report the two mIoUs. `eval/ovseg_regions_bench`, run with `scripts/eval/dense_bench.py`, is a separate evaluation over TextRegion's benchmark suite and does not produce the reported numbers. |
| ImageNet-S919, ImageNet-A, ObjectNet | `eval/aaai_imagenet_s` and `eval/sear_region` | ImageNet-S foreground masks, SAM3 label-prompted masks for ImageNet-A and ObjectNet, top-1. |
| Timing | `scripts/eval/region_method_timing.py`, `scripts/eval/alphaclip_region.py` | Synthetic scaling and per-method benchmark timing. |
| WiSE-FT points | `scripts/eval/run.py` with `model.wise_ft.alpha=<alpha>`, or `scripts/eval/dense_bench.py` with `+encoders.finetuned.0.wise_ft.alpha=<alpha>` | Interpolates the pretrained and fine-tuned weights at load time. `alpha=1` is the checkpoint and `alpha=0` the pretrained backbone. Use a distinct label for each alpha. The sweep driver is not included. |

For full COCO timing, the baseline runner records wall time with `scripts/eval/alphaclip_region.py --config-name eval/maskinversion_region 'datasets_filter=[coco]'` for CLIP-L and `eval/maskinversion_region_s2l` for SigLIP2-L. The synthetic timing sweep varies the number of boxes and records synchronized time and peak CUDA memory.

## First run

Set up the [Python environment](../README.md#set-up-python). Put the COCO 2017 validation images under `<path.data>/COCO/val2017/` and `instances_val2017.json` under `<path.data>/COCO/annotations/`. The frozen SigLIP2 model weights are fetched on first use. [COCO downloads](https://cocodataset.org/#download)

Check Hydra composition and then run an eight-image evaluation on one GPU.

```bash
python scripts/eval/run.py --config-name eval/sear_region --cfg job

CUDA_VISIBLE_DEVICES=0 python scripts/eval/run.py --config-name eval/sear_region \
    models.device=cuda limit=8 token_batch_size=1 predictions.enabled=false \
    out_subdir=smoke/coco_instances
```

The runner prints the scores and saves `results.json` and the resolved `cfg.yaml` under `<path.out>/smoke/coco_instances/region_recognition/coco_instances/base_SigLIP2-L/limit8/`. For a CPU smoke run, use `models.device=cpu mixed_precision=no`. Use the full-split command below to produce inputs for the unified results table.

To evaluate your own SigLIP2 checkpoint, use the training recipe and the checkpoint folder containing `model.safetensors`. Adjust the path and label to match your run.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval/run.py --config-name eval/sear_region \
    model.kind=checkpoint model.recipe=aaai_s1_qwen_large_hn \
    model.ckpt_dir="$PWD/checkpoints/finetune/aaai/aaai_s1_qwen_large_hn_local/best" \
    model.label=aaai_s1_qwen_large_hn_local
```

To evaluate a released model, pass its release folder or Hub address as `ckpt_dir`. No other setting changes, and the results equal those of the full training checkpoint.

```bash
# region runner
python scripts/eval/run.py --config-name eval/sear_region \
    model.kind=checkpoint model.recipe=aaai_s1_qwen_large_hn \
    model.ckpt_dir=hf://Klarka/SEAR-SigLIP2 model.label=aaai_s1_qwen_large_hn

# dense runner
python scripts/eval/dense_bench.py --config-name eval/aaai_fg_ovd \
    eval/aaai_ckpt@aaai_ckpt=aaai_s1_qwen_large_hn models.device=cuda \
    encoders.finetuned.0.ckpt_dir=hf://Klarka/SEAR-SigLIP2
```

## Examples

```bash
python scripts/eval/dense_bench.py --config-name eval/aaai_fg_ovd \
    eval/aaai_ckpt@aaai_ckpt=aaai_s1_qwen_large_hn models.device=cuda \
    out_subdir=aaai_fg_ovd_sear_siglip2

python scripts/eval/run.py --config-name eval/sear_region \
    'datasets_filter=[coco_instances]' \
    model.kind=backbone model.backbone=siglip2_large_384 \
    model.label=base_SigLIP2-L out_subdir=paper_eval_region/coco_instances

python scripts/eval/precompute_ovseg_sam.py --config-name eval/ovseg_joint_aaai_s1_qwen_large_hn
python scripts/eval/ovseg_joint.py --config-name eval/ovseg_joint_aaai_s1_qwen_large_hn
```

For SACo-Gold, use `eval/sear_region` with `'datasets_filter=[saco_gold]'` once each for `datasets.saco_gold.split=wiki_common_a`, `sa1b_a`, `crowded_a`, `attributes_a`, `fg_food_a`, and `fg_sports_equipment_a`. Set `out_subdir=paper_eval_region/saco_<split>` for each one. The table computes the unweighted domain mean. The development domain is `metaclip_a`.

For the other region runs, set the dataset filter to `visual_genome`, `reimagenet`, `imagenet_a`, or `objectnet` and set `out_subdir=paper_eval_region/<tag>` using `vg`, `reimagenet_hard`, `imagenet_a`, or `objectnet`, respectively.

Use the checkpoint groups in [conf/eval/aaai_ckpt/](../conf/eval/aaai_ckpt/) to select the trained columns for the dense runner. Encoder sets and readout matrices that several benchmark configs share live in [conf/eval/_shared/](../conf/eval/_shared/) and are selected through each config's defaults list. The region runner takes `model.kind=checkpoint`, `model.recipe=aaai_s1_qwen_large_hn`, `model.ckpt_dir` pointing to the `best/` folder, and `model.label`.

### Checkpoint families

`eval/aaai_refexp` and `eval/aaai_lvis` also score the frozen-backbone baseline readouts `gap`, `crop`, `map_global`, and `value_pool` beside the conditioned `region_pool` readout. Not every backbone can serve all of them: `map_global` needs a SigLIP2-style attention pool head, and `gap` and `value_pool` need a per-patch projection into the text space. Which readouts a loaded column serves is checked from the built encoder before the first image is read. The top-level key `unsupported_readouts` decides what happens to a requested readout that none of the loaded columns can serve: `error` (the default in `eval/dense_bench`) refuses the run, and `skip` drops that readout for the run and logs one line naming it and what the columns lack. These two configs set `skip`, so the same config serves SigLIP2, CLIP, DINOv3.txt, and EVA02-CLIP checkpoint groups. A column that can serve none of the remaining readouts is still an error.

To run only some readouts, pass `readouts_filter=[<readout>, ...]`. LVIS always scores its built-in `region_pool` row, so an LVIS filter must name it. For example, a WiSE-FT sweep that needs only the conditioned readout, without the cost of the crop re-encode, runs:

```bash
python scripts/eval/dense_bench.py --config-name eval/aaai_lvis \
    eval/aaai_ckpt@aaai_ckpt=aaai_s1_qwen_clip_hn models.device=cuda \
    'readouts_filter=[region_pool]' out_subdir=aaai_lvis_s1_qwen_clip_hn
python scripts/eval/dense_bench.py --config-name eval/aaai_refexp \
    eval/aaai_ckpt@aaai_ckpt=aaai_s1_qwen_clip_hn models.device=cuda limit=-1 \
    'readouts_filter=[region_pool]' out_subdir=aaai_refexp_s1_qwen_clip_hn
```

### SAM3 and OWLv2 predictions

Visual Genome, ReImageNet-hard, ImageNet-A, and ObjectNet are scored on SAM3 masks. The configs default to reading them from a prediction store under `path.predictions` (`use_prediction_store=true`). The store is an optional cache and this release ships neither a store nor a script that fills one. Without a store, run the localizer during evaluation, which needs access to `facebook/sam3`:

- `scripts/eval/run.py` and `scripts/eval/dense_bench.py`: add `use_prediction_store=false`.
- `scripts/eval/alphaclip_region.py` (the baseline region grid): add `use_prediction_store=false load_localizers=true`.

Baseline configs cover frozen pooling, crop, MaskInversion, Alpha-CLIP and TextRegion. Use the `*_textregion` configs for the native tiling, filter and prompt ensemble, and the `*alphaclip_b16_native*` configs for the upstream 1.5× masked-crop comparison.

### Protocol constants

Protocol constants that several benchmark entries share sit once on a top-level `protocol` node, and the entries reference them by interpolation. This includes the LVIS prompt template, the FG-OVD tracks, negative minimum, and template, the SACo-Gold negative cap of the region grid, and the MaskInversion hyperparameters. Hydra replaces lists wholesale, so a command-line override of a list element does not reach the other entries, but an override of the `protocol` node does. For example, `protocol.mask_inversion.iterations=20` changes every MaskInversion entry of a config. The SigLIP2-L MaskInversion configs (`*_maskinv_s2l*`, `eval/maskinversion_region_s2l`) share the node in [conf/eval/_shared/maskinv_s2l_protocol.yaml](../conf/eval/_shared/maskinv_s2l_protocol.yaml).

MaskInversion's anchor weight `protocol.mask_inversion.alpha` (paper Section 4.2) defaults to 0. A run with another weight writes its outputs under names with the suffix `_a<alpha>`, and the unified report reads the anchor value back from these names. The four dense MaskInversion configs take the weight as an override and change nothing else:

```bash
python scripts/eval/dense_bench.py --config-name eval/lvis_maskinv \
    models.device=cuda limit=5000 protocol.mask_inversion.alpha=2.5      # -> lvis_maskinv_a2.5
python scripts/eval/dense_bench.py --config-name eval/fg_ovd_maskinv \
    models.device=cuda limit=-1 protocol.mask_inversion.alpha=2.5        # -> fg_ovd_maskinv_a2.5
python scripts/eval/dense_bench.py --config-name eval/ovseg_gt_maskinv \
    models.device=cuda limit=-1 protocol.mask_inversion.alpha=2.5        # -> ovseg_gt_maskinv_a2.5
python scripts/eval/dense_bench.py --config-name eval/refexp_maskinv \
    models.device=cuda limit=-1 protocol.mask_inversion.alpha=2.5 \
    '+benchmarks_filter=[refcoco]'                                        # -> refexp_maskinv_a2.5
```

The region-grid sweep runs only the MaskInversion row, because the crop and whole-image controls do not depend on the anchor. Use `eval/maskinversion_region_anchor` and `eval/maskinversion_region_anchor_gaps`, which require the weight on the command line and always add the suffix:

```bash
python scripts/eval/alphaclip_region.py --config-name eval/maskinversion_region_anchor \
    protocol.mask_inversion.alpha=2.5 'datasets_filter=[coco]'             # -> maskinversion_region_a2.5
python scripts/eval/alphaclip_region.py --config-name eval/maskinversion_region_anchor_gaps \
    protocol.mask_inversion.alpha=2.5 'datasets_filter=[reimagenet]'       # -> maskinversion_region_a2.5_gaps
python scripts/eval/merge_maskinversion_region.py --config-name eval/maskinversion_region_anchor \
    protocol.mask_inversion.alpha=2.5 out_name=maskinversion_a2.5_merged.json
```

The anchor rows of the results table use the weights 1, 2.5, 5 and 10.

## Data

See [dataset sources](datasets.md) for official download pages. Store datasets under `path.data` using the relative folders in [conf/eval/](../conf/eval/) and [conf/data/](../conf/data/). COCO needs images and instance annotations for the benchmark split, and Stuff-171 also needs the semantic label maps expected by [the segmentation loader](../evaluation/dense/ovseg/data.py). LVIS, referring expressions, and FG-OVD also need their original annotations, plus the MAttNet boxes and PACO masks for the corresponding variants. Visual Genome is read from two frozen shards, the 5,000-image test shard `vg_val/vg_val_VG_100K_5000.json` and the disjoint 500-image development shard `vg_val/vg_val_VG_100K_500.json` that [in-training validation](../conf/eval/dense_val/default.yaml) uses for checkpoint selection. The shards are not shipped. Build them once from the raw Visual Genome annotations with [scripts/preprocess/build_vg_val.py](../scripts/preprocess/build_vg_val.py); its docstring gives the two commands, with the seeds and the exclusion that reproduce the paper's shards. ReImageNet uses the 50k validation images in `imagenet_fullres/validation/` aligned to the reannotation files and the paper's 998-way vocabulary.

## Print results

The dense runner writes `metrics.json` under `path.report/<user>/`. The task runner writes `results.json` under `path.out`. Joint SAM2 segmentation writes `metrics.json` under `path.out/ovseg_joint/results/<run_name>/`.

```bash
python scripts/report_gen/paper_eval_unified_report.py --config-name report_gen/aaai_tables
```

The command prints one row per available measurement. Values include units and the number of scored regions or images when the source provides it. Rows marked `subset` come from capped evaluations. Redirect stdout to `results.tsv` to save the table. Use `report.results_root` and `report.bench_root` to point to runs in another location. Use `report.model_include=[]` to print all model labels, including custom labels for new runs.

The same command accepts `report.format=html` for an interactive comparison table. The other scripts in [scripts/report_gen/](../scripts/report_gen/) export Alpha-CLIP and MaskInversion results into the table layout or render a more detailed benchmark view. The main command can read ImageNet-S shards directly.

See [provenance](provenance.md) for the training runs behind the paper checkpoints and what this repository verifies. [Paper and citation](https://klarajanouskova.github.io/STRAP/#citation)
