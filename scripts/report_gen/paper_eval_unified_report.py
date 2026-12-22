"""Print saved benchmark results or generate the interactive comparison table.

Rows are models, columns are dataset x metric, plus description columns for the
backbone, what was trained, the trainable-parameter count and the training data.
The table is filterable, sortable and exportable in the browser — the HTML ships
the whole grid and the client picks the view, so a question like "rank the
SigLIP2 family on SACo crowded" needs no regeneration.

Five families are folded onto one model axis, because they are the same
checkpoints at the same WiSE-FT alphas measured different ways:

  1. region_recognition  — the MAP-head region-pooling sweep (the main grid)
  2. crop baseline       — ``readout=crop``: the same regions cut out of the
                           pixels and run through the ordinary global encode
  3. ImageNet-S919       — masked classification, one column per conditioning
  4. COCO retrieval      — the image-level control (does region training cost
                           global image-text alignment?)
  5. region benchmarks   — the refexp / LVIS / FG-OVD / ovseg dense_bench suite,
                           discovered by directory glob (harvest_region_bench);
                           paper readouts only, the full readout matrices stay
                           in the region_bench report

Metric names are canonicalised across families (``region_top1`` and
``top1_micro`` are both "top-1 micro"), so one metric toggle spans the whole
table instead of splitting per family.

**Every number is read from a per-run results file**, never from a hand-written
markdown table, so this report cannot drift from the runs. The one exception is
macro accuracy on the region grid, which the task runner does not store: it is
recomputed offline by ``scripts/eval/recompute_macro.py`` (which self-validates
by reproducing the stored micro exactly) and joined in here.

Training provenance is the one thing no results file records, so it lives in
``MODEL_META`` below, each field carrying the file it was read from. A model in
the results tree with no entry is a hard error under ``report.strict_meta`` — a
blank provenance column would quietly misreport what was trained.

Run (from project root):
    python scripts/report_gen/paper_eval_unified_report.py
    # -> <report root>/<user>/paper_eval_region/table.html
"""

from __future__ import annotations

import csv
import glob
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import TextIO

import hydra
from omegaconf import DictConfig, ListConfig

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.report_gen.fg_ovd_compat import normalize_fg_ovd_results  # noqa: E402
from util.html_kit import editable, esc  # noqa: E402
from util.path_config import (  # noqa: E402
    get_base_path, get_report_path, report_out_dir, setup, update_path_config,
)

logger = logging.getLogger(__name__)
_ASSETS = Path(__file__).resolve().parent / "assets"


# --------------------------------------------------------------------------- #
# Model provenance — the only data no results file records.
#
# `trained` / `trainable` / `total` / `data_source` / `data_n` describe the
# FINETUNE the WiSE-FT sweep interpolates towards; the alpha column carries how
# much of it each row actually applies. Base rows are untuned backbones, so
# their training columns describe the pretraining, not ours.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelMeta:
    label: str
    family: str
    backbone: str
    trained: str
    trainable: int | None = None
    total: int | None = None
    data_source: str = ""
    data_n: int | None = None
    note: str = ""
    is_base: bool = False
    base_key: str | None = None
    #: Non-empty = this checkpoint is NOT converged, and the string says how far it
    #: got ("stopped at ~34% (ep 2)"). Rows carrying it are labelled with a DAGGER
    #: and listed in a caveat box; both are generated from this one field, so the
    #: marker on a row and the explanation under the table can never disagree.
    #: A ~1/3-trained checkpoint next to converged ones is the easiest wrong
    #: comparison to make in this table, so it is a first-class field rather than
    #: a sentence buried in `note`.
    early_stop: str = ""


# Provenance chain for every row below: the eval's own `cfg.yaml` gives
# `model.recipe` + `model.ckpt_dir`; the recipe is a conf/finetune/*.yaml; that
# run's training log records the trainable/total parameter counts verbatim
# (`finetune.trainer._log_model_summary`). Totals come from the checkpoint
# `model.safetensors` header. NOTE: the `model.backbone` field in those eval
# cfg.yaml files is stale for several checkpoints — the recipe's
# `models.default_backbone` decides the backbone (evaluation/model_loading.py),
# so the values here follow the recipe, not that field.
_CC3M = "CC3M + qwen3.6-35b region annots"
_CC3M_N = 640_365   # "640365 annotations indexed", logged by every run

# AAAI checkpoint training data (both stores are frozen snapshots pinned by a sha256'd key index, so the counts
# are exact rather than approximate).
_AAAI_S1 = "DataComp re_caption_diverse ∪ CC3M longSV (grounded concepts)"
_AAAI_S1_N = 5_880_000       # 3.03M ∪ 2.85M
_AAAI_QWEN = "CC3M-qwen 1.00M ∪ DataComp-qwen 1.00M (qwen3.6-35b)"
_AAAI_QWEN_N = 2_000_000
# The TWO-STAGE arms train on the same qwen 2M as _AAAI_QWEN, but from a stage-1
# warm start rather than from the released backbone. `data_n` stays the stage-2
# count — that is what this run's optimiser saw — and the stage-1 leg is named
# here and in each row's note, so the column can never read as "trained on 2M
# from scratch" for an arm that was not.
_AAAI_S2 = f"stage-1 grounded concepts → {_AAAI_QWEN}"

MODEL_META: dict[str, ModelMeta] = {
    # ---- untuned backbones. Their "training" columns are the pretraining, which
    # is a model-card fact, not something this repo measures — hence no count.
    "base_SigLIP2-L": ModelMeta(
        "SigLIP2-L", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "— (frozen, as released)", total=881_854_466,
        data_source="WebLI (pretraining)", is_base=True,
        note="patch 16 @384 → 24×24 = 576 tokens"),
    "base_CLIP-L-336": ModelMeta(
        "CLIP-L/336", "CLIP-L/336", "openai/clip-vit-large-patch14-336",
        "— (frozen, as released)", total=427_944_193,
        data_source="WIT-400M (pretraining)", is_base=True,
        note="patch 14 @336 → 24×24 = 576 tokens"),
    # Released by the Alpha-CLIP authors (NOT trained here): OpenAI CLIP-L/14@336
    # plus a 4th alpha input channel (conv1_alpha, +200,704 params).
    "base_AlphaCLIP-L-336": ModelMeta(
        "Alpha-CLIP-L/336", "Alpha-CLIP-L/336",
        "SunzeY/AlphaCLIP · clip_l14_336_grit20m_fultune_4xe",
        "GRIT-20M full finetune (by the Alpha-CLIP authors)", total=428_144_897,
        data_source="GRIT-20M (RGBA region-text pairs)", is_base=True,
        note="CLIP-L/14@336 + alpha channel; the region is a soft mask, ViT re-encoded per region"),
    # ---------------------------------------------------------------- #
    # The B/16 @224 comparison (conf/eval/*alphaclip_b16*.yaml). A SEPARATE SCALE from
    # every row above: these rows are readable against each other and NOT
    # against the L/336 rows. They get their own family for exactly
    # that reason — a `b16` view cannot accidentally mix scales.
    # ---------------------------------------------------------------- #
    "base_AlphaCLIP-B-16": ModelMeta(
        "Alpha-CLIP-B/16", "B/16",
        "SunzeY/AlphaCLIP · clip_b16_grit20m_fultune_2xe",
        "GRIT-20M full finetune (by the Alpha-CLIP authors)", total=149_817_345,
        data_source="GRIT-20M (RGBA region-text pairs)", is_base=True,
        note="CLIP-B/16@224 + alpha channel (conv1_alpha, +196,608 params); the region "
             "is a soft mask, ViT re-encoded per region"),
    # The frozen baseline of SEAR-EVA-CLIP. Evaluated with backbone tag `eva02_clip_base_16_224` (no
    # recipe / no ckpt dir => released weights, frozen; checkpoint group
    # `base_eva02_b16`). `trainable`/`total`/`data_source` are left UNKNOWN rather
    # than guessed.
    "base_EVA02-B-16": ModelMeta(
        "EVA02-B/16", "B/16", "eva02_clip_base_16_224",
        "— (frozen, as released)", is_base=True,
        note="patch 16 @224 → 14×14 = 196 tokens; frozen [CLS] pooling over the region"),
    # The ordinary-CLIP control at the same scale.
    "base_CLIP-B-16": ModelMeta(
        "CLIP-B/16", "B/16", "openai/clip-vit-base-patch16",
        "— (frozen, as released)", total=149_620_737,
        data_source="WIT-400M (pretraining)", is_base=True,
        note="patch 16 @224 → 14×14 = 196 tokens"),
    "base_DINOv3txt-L": ModelMeta(
        "DINOv3.txt-L", "DINOv3.txt-L", "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "— (frozen, as released)", total=866_611_713,
        data_source="LVD-1689M (pretraining)", is_base=True,
        note="patch 16; evaluated @224 → 14×14 = 196 tokens — see the resolution caveat"),
    # The base-size reference for the two AAAI base-size runs below. NOT RUN YET:
    # this entry exists so those rows have a `base_key` to point at and so the
    # SigLIP2-B model view is a real family rather than a planned one. Until the
    # column is harvested every SigLIP2-B row's Δ-vs-base cell is blank, which is
    # the honest rendering — comparing them against the L base would be wrong.
    "base_SigLIP2-B": ModelMeta(
        "SigLIP2-B", "SigLIP2-B", "google/siglip2-base-patch16-384",
        "— (frozen, as released)", total=375_479_810,
        data_source="WebLI (pretraining)", is_base=True,
        note="patch 16 @384 → 24×24 = 576 tokens"),

    # ---- AAAI paper checkpoints (recipes
    # conf/finetune/aaai_*.yaml). Every row is the PLAIN load of the run's `best/`
    # — selected on val/dev/mean, the SACo-metaclip_a + VG-500 dev probe — with no
    # WiSE-FT axis, hence no alpha. Trainable counts were measured by rebuilding
    # each recipe's task and summing `requires_grad`; totals are the checkpoint
    # safetensors' own tensor count.
    #
    # STAGE-1 = grounded-concept pretrain on DataComp re_caption_diverse (3.03M)
    # ∪ CC3M longSV (2.85M). Three of these four stopped early (see `early_stop`).
    "aaai_s1_base": ModelMeta(
        "Concepts · B · MAP head", "SigLIP2-B", "google/siglip2-base-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=7_087_106, total=375_479_812, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_SigLIP2-B",
        early_stop="stopped at ~34% (ep 2) of the planned 8 epochs",
        note="conf/finetune/aaai_s1_base.yaml · bs 512 · STOPPED EARLY at ~34% (ep 2) · "
             "dev/mean 0.4302 · seeds the aaai_s2_base_* runs"),
    "aaai_s1_qwen_base_hn": ModelMeta(
        "Qwen only · B · MAP head · HN", "SigLIP2-B", "google/siglip2-base-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=7_087_106, total=375_479_812, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-B",
        note="conf/finetune/aaai_s1_qwen_base_hn.yaml · the SINGLE-STAGE control — the "
             "stage-2 recipe and data from a COLD start, i.e. 'did stage-1 buy "
             "anything?' · hard negatives ON (max 2/region, style-matched) · bs 512 · "
             "8 epochs, COMPLETED, best @ ep6 · dev/mean 0.4330"),
    "aaai_s1_large": ModelMeta(
        "Concepts · L · MAP head", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=12_595_202, total=881_854_468, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_SigLIP2-L",
        early_stop="stopped at ~45% (ep 3) of the planned 8 epochs",
        note="conf/finetune/aaai_s1_large.yaml · bs 512 · STOPPED at ~45% (ep 3) · "
             "dev/mean 0.4377"),
    "aaai_s1_large_loraall": ModelMeta(
        "Concepts · L · LoRA-all", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "LoRA r=16/α=32 on all 24 vision blocks + full MAP head",
        trainable=15_740_930, total=885_000_196, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_SigLIP2-L",
        note="conf/finetune/aaai_s1_large_loraall.yaml · bs 256, NOT 512 — LoRA must "
             "retain activations, so the in-batch SigLIP loss sees FEWER negatives per "
             "step than every other row here; not an at-matched-batch ablation · "
             "STOPPED at ~34% (ep 2) · dev/mean 0.4497",
        early_stop="stopped at ~34% (ep 2) of the planned 8 epochs"),

    # ---- AAAI converged runs: s2_* = 3 epochs of the qwen recipe warm-started
    # from stage-1; s1_qwen_*_hn = the same recipe cold-started for 8 epochs.
    "aaai_s2_base_hn": ModelMeta(
        "Concepts→qwen · B · MAP head · HN", "SigLIP2-B", "google/siglip2-base-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=7_087_106, total=375_479_812, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-B",
        note="conf/finetune/aaai_s2_base_hn.yaml · two-stage: warm-started from "
             "aaai_s1_base_best_first · hard negatives ON · bs 512 · 3 epochs, "
             "COMPLETED · dev/mean 0.4504 (vs 0.4330 for its cold-started twin "
             "aaai_s1_qwen_base_hn)"),
    "aaai_s2_large_hn": ModelMeta(
        "Concepts→qwen · L · MAP head · HN", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=12_595_202, total=881_854_468, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-L",
        note="conf/finetune/aaai_s2_large_hn.yaml · two-stage: warm-started from "
             "aaai_s1_large_best_first · hard negatives ON · bs 512 · 3 epochs, "
             "COMPLETED · dev/mean 0.4665, top SACo r@1 of the sweep"),
    "aaai_s2_large_loraall_hn": ModelMeta(
        "Concepts→qwen · L · LoRA-all · HN", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "LoRA r=16/α=32 on all 24 vision blocks + full MAP head",
        trainable=15_740_930, total=885_000_196, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-L",
        note="conf/finetune/aaai_s2_large_loraall_hn.yaml · BEST ON DEV of the whole "
             "sweep (dev/mean 0.4820) · two-stage: warm-started from "
             "aaai_s1_large_loraall_best_first · hard negatives ON · bs 256, NOT 512 "
             "(LoRA retains activations) so it sees fewer in-batch negatives per step "
             "than the pool_head rows — not an at-matched-batch ablation · 3 epochs, "
             "COMPLETED · adapting the tower costs generality: in1k zero-shot 0.393 "
             "vs 0.560 for the frozen-tower aaai_s2_large_hn"),
    "aaai_s1_qwen_large_hn": ModelMeta(
        "SEAR-SigLIP2 · Qwen only · L · MAP head · HN", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head only (towers frozen); adapter=pool_head",
        trainable=12_595_202, total=881_854_468, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-L",
        note="conf/finetune/aaai_s1_qwen_large_hn.yaml · the SINGLE-STAGE control for "
             "aaai_s2_large_hn: same data and recipe from a COLD start · hard negatives "
             "ON · bs 512 · 8 epochs, COMPLETED · dev/mean 0.4491"),
    "aaai_s1_qwen_large_loraall_hn": ModelMeta(
        "SEAR-SigLIP2-LoRA · Qwen only · L · LoRA-all · HN", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "LoRA r=16/α=32 on all 24 vision blocks + full MAP head",
        trainable=15_740_930, total=885_000_196, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_SigLIP2-L",
        note="conf/finetune/aaai_s1_qwen_large_loraall_hn.yaml · the SINGLE-STAGE control "
             "for aaai_s2_large_loraall_hn · hard negatives ON · bs 192 (LoRA + HN "
             "activation ceiling on an H200) — the lowest batch in the sweep, so the "
             "fewest in-batch negatives per step · 8 epochs, COMPLETED · dev/mean 0.4651"),

    # ---- AAAI CLIP-L/336 and DINOv3.txt-L backbone ablation: the SigLIP2 AAAI
    # data and curriculum with symmetric `in_batch_infonce` (no logit_bias head).
    # `total` is read from each best/model.safetensors header; `trainable` is unset.
    "aaai_s1_qwen_clip_hn": ModelMeta(
        "SEAR-CLIP · Qwen only · CLIP-L · pool head · HN", "CLIP-L/336",
        "openai/clip-vit-large-patch14-336",
        "CLIP pooling head (cloned last block + post-LN + visual projection); "
        "backbone + text tower frozen",
        trainable=None, total=427_944_194, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_CLIP-L-336",
        note="conf/finetune/aaai_s1_qwen_clip_hn.yaml · "
             "symmetric in_batch_infonce (no logit_bias) · the SINGLE-STAGE control — "
             "the stage-2 recipe + qwen 2M from a COLD start · hard negatives ON · "
             "8 epochs · the CLIP analogue of aaai_s1_qwen_large_hn and the "
             "cold-start twin of aaai_s2_clip_large_hn"),
    # LoRA-all arm of the CLIP single-stage control (conf/finetune/aaai_s1_qwen_clip_loraall_hn.yaml).
    "aaai_s1_qwen_clip_loraall_hn": ModelMeta(
        "SEAR-CLIP-LoRA · Qwen only · CLIP-L · LoRA-all · HN", "CLIP-L/336",
        "openai/clip-vit-large-patch14-336",
        "LoRA r=16/α=32 on vision blocks 0–22 + full CLIP pooling head",
        trainable=None, total=430_958_850, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_CLIP-L-336",
        note="conf/finetune/aaai_s1_qwen_clip_loraall_hn.yaml · symmetric "
             "in_batch_infonce (no logit_bias) · the "
             "SINGLE-STAGE control for aaai_s2_clip_large_loraall_hn — the qwen 2M "
             "recipe from a COLD start · hard negatives ON · 8 epochs · bs 192 "
             "(LoRA activation ceiling), the fewest in-batch negatives per step of "
             "the CLIP arms · the CLIP analogue of aaai_s1_qwen_large_loraall_hn "
             "and aaai_s1_qwen_dino_loraall_hn"),
    "aaai_s1_clip_large": ModelMeta(
        "Concepts · CLIP-L · pool head", "CLIP-L/336", "openai/clip-vit-large-patch14-336",
        "CLIP pooling head (cloned last block + post-LN + visual projection); "
        "backbone + text tower frozen",
        trainable=None, total=427_944_194, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_CLIP-L-336",
        note="run aaai_s1_clip (recipe not released) · "
             "symmetric in_batch_infonce (no logit_bias) · the stage-1 grounded-concept "
             "pretrain, cold-started from released CLIP-L/336 · seeds aaai_s2_clip_large_hn"),
    "aaai_s1_clip_large_loraall": ModelMeta(
        "Concepts · CLIP-L · LoRA-all", "CLIP-L/336", "openai/clip-vit-large-patch14-336",
        "LoRA r=16/α=32 on vision blocks 0–22 + full CLIP pooling head",
        trainable=None, total=430_958_850, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_CLIP-L-336",
        note="run aaai_s1_clip_loraall (recipe not released) · "
             "symmetric in_batch_infonce · bs 192 (LoRA activation ceiling) — fewer "
             "in-batch negatives per step than the pool_head arm · seeds "
             "aaai_s2_clip_large_loraall_hn"),
    "aaai_s2_clip_large_hn": ModelMeta(
        "Concepts→qwen · CLIP-L · pool head · HN", "CLIP-L/336",
        "openai/clip-vit-large-patch14-336",
        "CLIP pooling head (cloned last block + post-LN + visual projection); "
        "backbone + text tower frozen",
        trainable=None, total=427_944_194, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_CLIP-L-336",
        note="recipe conf/finetune/aaai_s2_clip_hn.yaml (run name "
             "aaai_s2_clip_large_hn) · symmetric in_batch_infonce · two-stage: "
             "warm-started from aaai_s1_clip/best (stage-1 recipe not released) · "
             "hard negatives ON · the CLIP analogue of aaai_s2_large_hn"),
    "aaai_s2_clip_large_loraall_hn": ModelMeta(
        "Concepts→qwen · CLIP-L · LoRA-all · HN", "CLIP-L/336",
        "openai/clip-vit-large-patch14-336",
        "LoRA r=16/α=32 on vision blocks 0–22 + full CLIP pooling head",
        trainable=None, total=430_958_850, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_CLIP-L-336",
        note="run aaai_s2_clip_loraall_hn (recipe not released) · "
             "symmetric in_batch_infonce · two-stage: warm-started from "
             "aaai_s1_clip_loraall/best · hard negatives ON · bs 192 · the CLIP "
             "analogue of aaai_s2_large_loraall_hn"),

    # DINOv3.txt-L — patch 16, evaluated @224 → 14×14 = 196 tokens (vs 576 for the
    # SigLIP2/CLIP columns): the SAME resolution caveat as the base_DINOv3txt-L
    # reference row, inherited by the finetunes through the recipe's processor.
    # Read these rows against base_DINOv3txt-L, not the 384/336 backbones.
    "aaai_s1_dino_large": ModelMeta(
        "Concepts · DINOv3.txt-L · pool head", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "DINOv3.txt pooling head (last block + ln_final + linear projection); "
        "backbone + text tower frozen",
        trainable=None, total=866_685_458, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_DINOv3txt-L",
        note="run aaai_s1_dino (recipe not released) · "
             "symmetric in_batch_infonce · stage-1 grounded-concept pretrain · "
             "evaluated @224 (196 tokens) — see the resolution caveat · "
             "seeds aaai_s2_dino_large_hn"),
    "aaai_s1_dino_large_loraall": ModelMeta(
        "Concepts · DINOv3.txt-L · LoRA-all", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "LoRA r=16/α=32 on the vision blocks + full DINOv3.txt pooling head",
        trainable=None, total=869_143_058, data_source=_AAAI_S1, data_n=_AAAI_S1_N,
        base_key="base_DINOv3txt-L",
        note="run aaai_s1_dino_loraall (recipe not released) · "
             "symmetric in_batch_infonce · evaluated @224 (196 tokens) — resolution "
             "caveat · seeds aaai_s2_dino_large_loraall_hn"),
    "aaai_s2_dino_large_hn": ModelMeta(
        "Concepts→qwen · DINOv3.txt-L · pool head · HN", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "DINOv3.txt pooling head (last block + ln_final + linear projection); "
        "backbone + text tower frozen",
        trainable=None, total=866_685_458, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_DINOv3txt-L",
        note="recipe conf/finetune/aaai_s2_dino_hn.yaml (run name "
             "aaai_s2_dino_large_hn) · symmetric in_batch_infonce · two-stage: "
             "warm-started from aaai_s1_dino/best (stage-1 recipe not released) · "
             "hard negatives ON · evaluated @224 (196 tokens) — resolution caveat · "
             "the DINO analogue of aaai_s2_large_hn"),
    "aaai_s2_dino_large_loraall_hn": ModelMeta(
        "Concepts→qwen · DINOv3.txt-L · LoRA-all · HN", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "LoRA r=16/α=32 on the vision blocks + full DINOv3.txt pooling head",
        trainable=None, total=869_143_058, data_source=_AAAI_S2, data_n=_AAAI_QWEN_N,
        base_key="base_DINOv3txt-L",
        note="run aaai_s2_dino_loraall_hn (recipe not released) · "
             "symmetric in_batch_infonce · two-stage: warm-started from "
             "aaai_s1_dino_loraall/best · hard negatives ON · evaluated @224 (196 "
             "tokens) — resolution caveat · the DINO analogue of aaai_s2_large_loraall_hn"),
    # Single-stage qwen-only DINO controls (conf/finetune/aaai_s1_qwen_dino*_hn.yaml).
    "aaai_s1_qwen_dino_hn": ModelMeta(
        "SEAR-DINOv3 · Qwen only · DINOv3.txt-L · pool head · HN", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "DINOv3.txt pooling head (last block + ln_final + linear projection); "
        "backbone + text tower frozen",
        trainable=None, total=866_685_458, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_DINOv3txt-L",
        note="conf/finetune/aaai_s1_qwen_dino_hn.yaml · symmetric "
             "in_batch_infonce · the SINGLE-STAGE control — qwen 2M from a COLD "
             "start · hard negatives ON · 8 epochs · evaluated @224 (196 tokens) — "
             "resolution caveat · the DINO analogue of aaai_s1_qwen_clip_hn"),
    "aaai_s1_qwen_dino_loraall_hn": ModelMeta(
        "SEAR-DINOv3-LoRA · Qwen only · DINOv3.txt-L · LoRA-all · HN", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "LoRA r=16/α=32 on the vision blocks + full DINOv3.txt pooling head",
        trainable=None, total=869_143_058, data_source=_AAAI_QWEN, data_n=_AAAI_QWEN_N,
        base_key="base_DINOv3txt-L",
        note="conf/finetune/aaai_s1_qwen_dino_loraall_hn.yaml · symmetric "
             "in_batch_infonce · single-stage qwen-only control, cold start · hard "
             "negatives ON · 8 epochs · evaluated @224 (196 tokens) — resolution "
             "caveat · the DINO analogue of aaai_s1_qwen_clip_loraall_hn"),

    # ---- SigLIP2-L finetunes
    "rbb_s2_maphead": ModelMeta(
        "SigLIP2-L · MAP head", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head in place (probe + MHA + LN + MLP) + logit scale/bias; tower frozen",
        trainable=12_595_202, total=881_854_468, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_SigLIP2-L",
        note="run region_bb_maphead (recipe not released) · bs 768 × 4,968 steps "
             "(6 ep) · head_lr 5e-4 · best @ epoch 4"),
    "rbb_s2_headlora": ModelMeta(
        "SigLIP2-L · head-LoRA", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head probe/MHA/LN + LoRA r=16 on the head MLP only; tower frozen "
        "(num_last_layers=0)",
        trainable=4_365_314, total=882_018_308, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_SigLIP2-L",
        note="run region_bb_headlora (recipe not released) · bs 768 × 4,968 steps "
             "(6 ep) · best @ epoch 4"),
    "rbb_s2_loraall": ModelMeta(
        "SigLIP2-L · LoRA all 24", "SigLIP2-L", "google/siglip2-large-patch16-384",
        "MAP head + LoRA r=16/α=32 on all 24 vision blocks (q,k,v,o)",
        trainable=15_740_930, total=885_000_196, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_SigLIP2-L",
        note="run region_bb_loraall (recipe not released) · bs 256 × 14,904 steps "
             "(6 ep) · head_lr 5e-4 / lora_lr 1e-4 · best @ epoch 4"),

    # ---- CLIP-L/336 finetunes
    "rbb_clip_head": ModelMeta(
        "CLIP-L/336 · cloned head", "CLIP-L/336", "openai/clip-vit-large-patch14-336",
        "cloned final vision block + post-LN + visual projection; original head, "
        "backbone and text tower frozen",
        trainable=13_384_705, total=441_328_898, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_CLIP-L-336",
        note="run region_bb_head_clip (recipe not released) · bs 768 × 3,168 steps "
             "(4 ep) · lr 3.7e-4 · in-batch InfoNCE · best @ epoch 1"),
    "rbb_clip_fullimg_ft": ModelMeta(
        "CLIP-L/336 · full image FT", "CLIP-L/336", "openai/clip-vit-large-patch14-336",
        "entire image tower in place + visual projection; text tower and "
        "text_projection frozen (no clone)",
        trainable=304_293_890, total=427_944_194, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_CLIP-L-336",
        note="run region_bb_clip_fullimg_ft (recipe not released) · bs 128 × 19,008 steps (4 ep) · lr 1e-5 · best @ epoch 2 · "
             "re-aims the pooler in place, so the global embedding is destroyed "
             "(in1k 0.735 → 0.322)"),

    # ---- DINOv3.txt-L finetune
    "rbb_dino_head": ModelMeta(
        "DINOv3.txt-L · cloned head", "DINOv3.txt-L",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        "cloned last dinotxt head block + ln_final + proj; trunk, head block[0] "
        "and text tower frozen",
        trainable=12_664_193, total=879_275_906, data_source=_CC3M, data_n=_CC3M_N,
        base_key="base_DINOv3txt-L",
        note="run region_bb_head_dino (recipe not released) · bs 768 × 3,168 steps "
             "(4 ep) · lr 3.7e-4 · best @ epoch 2 · trained @384 but evaluated @224"),
}

# Result files label the same checkpoint differently per family; fold them onto
# one row rather than showing a model twice under two spellings.
MODEL_ALIASES: dict[str, str] = {
    "base SigLIP2-large @384": "base_SigLIP2-L",
    "siglip2_base": "base_SigLIP2-L",
    "base SigLIP2-L @384": "base_SigLIP2-L",
    "maphead": "rbb_s2_maphead",
    # The bench runners tag Alpha-CLIP without the base_ prefix.
    "AlphaCLIP-L-336": "base_AlphaCLIP-L-336",
    # Same for the B/16 shards (conf/eval/*alphaclip_b16*.yaml).
    "AlphaCLIP-B-16": "base_AlphaCLIP-B-16",
    # The lvis_dinotxt shard spells its column with the DISPLAY label.
    "DINOv3.txt-L": "base_DINOv3txt-L",
    # WiSE-FT alpha=1.0 is the plain finetune, so fold those CLIP-L shards onto
    # the unsuffixed row; other alphas stay separate (alpha=0 is base_CLIP-L-336).
    "aaai_s1_qwen_clip_hn_a1.0": "aaai_s1_qwen_clip_hn",
    "aaai_s2_clip_large_hn_a1.0": "aaai_s2_clip_large_hn",
    "aaai_s2_clip_large_loraall_hn_a1.0": "aaai_s2_clip_large_loraall_hn",
}


# --------------------------------------------------------------------------- #
# Datasets. `headline` marks the sets the paper leads with, so the default view
# is the report's own headline grid rather than all 40-odd columns at once.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetMeta:
    label: str
    group: str
    note: str = ""
    headline: bool = False
    default_on: bool = False


G_CORE = "Region pooling · core"
G_INS = "ImageNet-S919 · masked classification"
G_RETR = "Image-level control"

# SACo domains reserved for validation — checkpoint selection is done on them,
# so their numbers are not held-out evidence and they are dropped from the table
# entirely (not merely excluded from the mean) rather than printed next to
# held-out columns where a reader would compare them cell-for-cell. The results
# stay on disk under report.results_root; only the report filters them.
_VALIDATION_DOMAINS = {"metaclip"}
_SACO_DOMAINS = [
    ("sa1b", "sa1b"), ("crowded", "crowded"),
    ("attributes", "attributes"), ("wiki_common", "wiki_common"),
    ("fg_food", "fg_food"), ("fg_sports_equipment", "fg_sports"),
]
_ANNOTATORS = {
    "a": ("SACo-Gold · annotator a (protocol A)", True),
    "b": ("SACo-Gold · annotator b", False),
    "c": ("SACo-Gold · annotator c", False),
    "union": ("SACo-Gold · all-annotator union (protocol B)", False),
}
_SACO_NOTE = "native GT masks; per-image phrase candidates + consensus hard negatives"

DATASET_META: dict[str, DatasetMeta] = {
    "coco_instances": DatasetMeta(
        "COCO val2017", G_CORE, "native GT masks; 80-class closed vocabulary",
        headline=True, default_on=True),
    "reimagenet_hard": DatasetMeta(
        "ReImageNet-hard", G_CORE, "SAM3 box-prompted with the GT box; 948 classes",
        headline=True, default_on=True),
    "vg": DatasetMeta(
        "Visual Genome 5k", G_CORE,
        "SAM3 box-prompted with the GT box; per-image phrase candidates; "
        "test shard built disjoint from the dev shard",
        headline=True, default_on=True),
    "imagenet_a": DatasetMeta(
        "ImageNet-A", G_CORE,
        "no GT box exists, so SAM3 is text-prompted with the GT label (match_iou=0); "
        "misses fall back to the whole image",
        headline=True, default_on=True),
    "objectnet": DatasetMeta(
        "ObjectNet", G_CORE, "SAM3 text-prompted with the GT label", headline=True),
}
for _dom, _short in _SACO_DOMAINS:
    for _ann, (_grp, _on) in _ANNOTATORS.items():
        DATASET_META[f"saco_{_dom}_{_ann}"] = DatasetMeta(
            f"SACo {_short}" + ("" if _ann == "a" else f" ({_ann})"),
            _grp, _SACO_NOTE,
            headline=(_ann == "a" and _dom in {"crowded", "sa1b", "wiki_common"}),
            default_on=(_ann == "a"),
        )
# Aggregate over the six held-out domains. Added after the per-domain loop so it sorts
# last within each annotator's group.
SACO_MEAN_PREFIX = "saco_mean_"
_SACO_MEAN_NOTE = (
    "unweighted mean over the six held-out SACo domains (each domain counts once, "
    "regardless of size); blank unless every domain has that metric for that row"
)
for _ann, (_grp, _on) in _ANNOTATORS.items():
    DATASET_META[f"{SACO_MEAN_PREFIX}{_ann}"] = DatasetMeta(
        "SACo mean" + ("" if _ann == "a" else f" ({_ann})"),
        _grp, _SACO_MEAN_NOTE, headline=(_ann == "a"), default_on=_on)

# VG ships no masks, so its region has to be manufactured — and the two ways of
# doing that are DIFFERENT REGIONS, hence two columns rather than one:
#   vg      SAM3 box-prompted into a mask from each GT box (sam3_gtbox_mask)
#   vg_box  the raw GT box used directly as a rectangle
DATASET_META["vg_box"] = DatasetMeta(
    "Visual Genome 5k (GT box)", G_CORE,
    "same 5k test shard as `vg`, but the region is the RAW GT BOX rather than a "
    "SAM3 box-prompted mask — a coarser region, so not comparable to the vg column",
    default_on=False)

_INS_VARIANTS = {
    "mask_map": ("mask → MAP head", "the same map-head mask pooling as the region grid", True),
    "box_map": ("box → MAP head", "MAP head over the box's patch bag", False),
    "full_image": ("full image", "no region prior — the reference row", False),
    "box_crop": ("box crop", "cut the box out of the pixels, ordinary global encode", False),
    "mask_crop": ("mask crop", "background blacked out, then global encode", False),
    "mask_gap": ("mask GAP", "plain average of the masked patch tokens", False),
    "mask_value_pool": ("mask value-pool", "value-projection pooling over the mask", False),
    # The mask-adapter column. Every variant above conditions through a PATCH
    # BAG, and Alpha-CLIP implements no patch-bag path at all — the
    # region enters through the alpha / mask channel and the ViT re-runs. So
    # that model serves this row and none of the others, and conversely no
    # ordinary CLIP / SigLIP2 column can serve this one; the blanks either way
    # are structural, not missing runs. Produced by the Alpha-CLIP ImageNet-S configs.
    "alpha": ("alpha channel", "the region as an alpha / mask input channel, ViT re-encoded",
              False),
}
for _v, (_lab, _note, _hl) in _INS_VARIANTS.items():
    DATASET_META[f"imagenet_s:{_v}"] = DatasetMeta(
        f"IN-S919 {_lab}", G_INS,
        f"12,419 images, 919 classes, single prompt 'a photo of a {{}}.'; {_note}",
        headline=_hl, default_on=_hl)

DATASET_META["coco_retrieval"] = DatasetMeta(
    "COCO retrieval", G_RETR,
    "val2017, 5,000 images x ~5 captions — NOT the Karpathy 5k test split published "
    "numbers use; internally comparable only",
    headline=True, default_on=True)

# --------------------------------------------------------------------------- #
# Region-benchmark suite (refexp / LVIS / FG-OVD / ovseg), harvested from the
# dense_bench metrics.json trees by harvest_region_bench. Keys mirror what that
# harvest synthesises — a benchmark instance discovered later (a new split, a
# new track) still renders, only unlabelled, and build_payload's warning names
# the key to add here. Notes are condensed from each runner's own note field.
# --------------------------------------------------------------------------- #
G_REFEXP = "Referring expressions"
G_LVIS = "LVIS region recognition"
G_FGOVD = "FG-OVD fine-grained ranking"
G_OVSEG = "OV segmentation · GT-mask retrieval"

_REFEXP_REC_NOTE = (
    "zero-shot REC: candidate boxes embedded per readout, ranked against the raw "
    "expression; top-1 = selected box IoU ≥ 0.5 vs gold (ReCLIP-lineage criterion); "
    "no spatial-relation heuristics; n counts expressions, not regions"
)
_REFEXP_SETS = [
    ("refcoco_val", "RefCOCO val", True),
    ("refcoco_testa", "RefCOCO testA", False),
    ("refcoco_testb", "RefCOCO testB", False),
    ("refcocop_val", "RefCOCO+ val", True),
    ("refcocop_testa", "RefCOCO+ testA", False),
    ("refcocop_testb", "RefCOCO+ testB", False),
    ("refcocog_umd_val", "RefCOCOg val", True),
    ("refcocog_umd_test", "RefCOCOg test", False),
]
_REFEXP_VARIANTS = {
    "gt": ("", "GT candidate boxes (pure semantic retrieval)", True),
    "mattnet": (" (MAttNet)", "MAttNet detector proposals; images without proposals "
                "fall back to one full-image box (ReCLIP parity)", False),
}
for _slug, _lab, _set_on in _REFEXP_SETS:
    for _v, (_sfx, _cand, _v_on) in _REFEXP_VARIANTS.items():
        DATASET_META[f"refexp:{_slug}:{_v}"] = DatasetMeta(
            _lab + _sfx, G_REFEXP, f"{_REFEXP_REC_NOTE}; candidates: {_cand}",
            headline=_set_on and _v_on, default_on=_set_on and _v_on)

_REFEXP_SEG_NOTE = (
    "referring-expression classification over candidate masks (MaskInversion "
    "protocol): mask → patch bag at coverage 0.25, ranked against the raw "
    "expression; top-k counted over ALL expressions regardless of candidate-set "
    "size; mIoU/oIoU score the selected mask against the GT mask"
)
for _slug, _lab, _on in [
    ("refcoco_val", "RefCOCO val · masks", False),
    ("refcocop_val", "RefCOCO+ val · masks", False),
    ("phrasecut_val", "PhraseCut val", False),
    ("phrasecut_test", "PhraseCut test", True),
]:
    DATASET_META[f"refexp_seg:{_slug}"] = DatasetMeta(
        _lab, G_REFEXP, _REFEXP_SEG_NOTE, headline=_on, default_on=_on)

_LVIS_NOTE = (
    "GT LVIS regions vs the fixed 1,203-class vocabulary (CLOC Table-2 protocol). "
    "SUBSET: a 5,000-image class-stratified slice of v1 val holding 100% of the "
    "rare instances and every val category, so the macro bands are over the full "
    "split's class set — but top-1 micro is instance-mix-biased here and must "
    "not be quoted as a full-split number"
)
for _v, _geom in (("box", "GT box → patch bag"), ("mask", "GT mask → patch bag")):
    DATASET_META[f"lvis:{_v}"] = DatasetMeta(
        f"LVIS v1 val ({_v})", G_LVIS, f"{_LVIS_NOTE}; region: {_geom}",
        headline=True, default_on=True)

_FGOVD_NOTE = (
    "GT-region caption ranking: the region embedding ranks the positive caption "
    "against attribute-substituted hard negatives; MRR = mean over objects of "
    "1/rank of the positive caption (formerly labelled AP); median/mean rank are "
    "lower-is-better (1 = perfect); not comparable to FG-OVD's published "
    "detection mAP"
)
_FGOVD_TRACKS = [
    ("macro", "macro over 8 tracks", True),
    ("hard", "Hard", False), ("medium", "Medium", False), ("easy", "Easy", False),
    ("trivial", "Trivial", False), ("color", "Color", False),
    ("material", "Material", False), ("pattern", "Pattern", False),
    ("transparency", "Transparency", False),
]
for _t, _tlab, _t_on in _FGOVD_TRACKS:
    for _v in ("box", "mask"):
        DATASET_META[f"fg_ovd:{_t}:{_v}"] = DatasetMeta(
            f"FG-OVD {_tlab} ({_v})", G_FGOVD, _FGOVD_NOTE,
            headline=_t_on and _v == "box", default_on=_t_on and _v == "box")

_OVSEG_NOTE = (
    "MaskInversion-style GT-mask class retrieval: per-class union masks pooled "
    "through the attention head (coverage > 0.25), template 'This is a photo of "
    "{}.'; no proposals, no pasting — an embedding-quality probe, not full ovseg"
)
for _slug, _lab in (("coco_stuff_171_val", "COCO-Stuff-171"),
                    ("coco_object_81_val", "COCO-Object-81")):
    DATASET_META[f"ovseg:{_slug}"] = DatasetMeta(
        _lab, G_OVSEG, _OVSEG_NOTE, headline=True, default_on=True)


_JOINT_SEGMENTATION_DATASETS = {
    "cocostuff": "ovseg_sam2:coco_stuff_171_val",
    "coco_object": "ovseg_sam2:coco_object_81_val",
}
for _benchmark, _label in (("cocostuff", "COCO-Stuff-171"), ("coco_object", "COCO-Object-81")):
    DATASET_META[_JOINT_SEGMENTATION_DATASETS[_benchmark]] = DatasetMeta(
        f"{_label} (SAM2 proposals)", G_OVSEG,
        "Class-agnostic SAM2 proposals scored against the pixel-level ground truth.",
        headline=True, default_on=True,
    )


# --------------------------------------------------------------------------- #
# Metrics. Canonical keys, shared across families: the raw names differ per
# runner (`region_top1` vs `top1_micro`) but the quantity is the same, and one
# metric toggle should span the whole table.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MetricMeta:
    label: str
    short: str
    higher_better: bool = True
    fmt: str = "pct"
    default_on: bool = False
    group: str = "Accuracy"
    #: Signed diagnostic with no better direction (the micro−macro gap: a model
    #: can be head-biased or tail-biased, and neither is "winning"). The browser
    #: leaves these columns unpainted and ranks them by |value| — treating them
    #: as higher- or lower-is-better would invent a preference the metric has not
    #: got, and the heat map is the most persuasive place to invent one.
    neutral: bool = False
    #: Why this metric only exists on some columns. Shown in the picker so the
    #: reader never has to remember the dataset x metric availability matrix.
    scope: str = ""


_M_ACC, _M_DIAG, _M_RETR, _M_EXT = (
    "Accuracy", "Region-source diagnostics", "Retrieval", "Extent")

METRIC_META: dict[str, MetricMeta] = {
    "top1": MetricMeta("top-1 accuracy, micro (per region / per image)", "top1",
                       default_on=True, group=_M_ACC, scope="every column"),
    "top1_macro": MetricMeta(
        "top-1 accuracy, macro — unweighted mean over classes", "top1 macro", group=_M_ACC,
        scope="closed-vocabulary sets only (COCO, ReImageNet, ImageNet-A, ImageNet-S, "
              "LVIS, ovseg) — SACo, VG and refexp score against per-image candidate "
              "sets, where a per-class mean is not a meaningful quantity"),
    # Derived here (add_micro_macro_gap), not by any runner.
    "top1_micro_macro_gap": MetricMeta(
        "top-1 micro minus macro — negative means the model is better on rare "
        "classes than on frequent ones, positive means the reverse; |gap| is how "
        "unevenly accuracy is spread over classes",
        "top1 − macro", group=_M_ACC, neutral=True,
        scope="wherever both micro and macro top-1 exist, i.e. the closed-vocabulary "
              "sets (COCO, ReImageNet, ImageNet-A, ImageNet-S) — computed in the "
              "report by subtraction, never read from a results file"),
    "top5": MetricMeta("top-5 accuracy, micro", "top5", group=_M_ACC,
                       scope="region + crop columns, refexp masks, ovseg"),
    "top5_macro": MetricMeta("top-5 accuracy, macro over classes", "top5 macro", group=_M_ACC,
                             scope="the three closed-vocabulary region sets + LVIS"),
    "top1_loc": MetricMeta(
        "top-1 over regions SAM3 actually localized (drops whole-image fallbacks)",
        "top1 loc", group=_M_DIAG,
        scope="SAM3-localized sets only (ReImageNet, VG, ImageNet-A, ObjectNet) — "
              "meaningless where the mask is native GT"),
    "top1_strict": MetricMeta("top-1 counting a localization miss as wrong", "top1 strict",
                              group=_M_DIAG, scope="SAM3-localized sets only"),
    "neg": MetricMeta(
        "hard-negative outrank rate: fraction of regions where a distractor phrase "
        "outscored the true label", "neg", higher_better=False, group=_M_DIAG,
        scope="sets that ship hard negatives (SACo-Gold, VG)"),
    "miss": MetricMeta(
        "localization miss rate: fraction of regions SAM3 failed to localize",
        "miss", higher_better=False, group=_M_DIAG, scope="SAM3-localized sets only"),
    "i2t_r1": MetricMeta("image→text recall@1", "i2t@1", group=_M_RETR,
                         scope="COCO retrieval only"),
    "i2t_r5": MetricMeta("image→text recall@5", "i2t@5", group=_M_RETR,
                         scope="COCO retrieval only"),
    "i2t_r10": MetricMeta("image→text recall@10", "i2t@10", group=_M_RETR,
                          scope="COCO retrieval only"),
    "t2i_r1": MetricMeta("text→image recall@1", "t2i@1", group=_M_RETR,
                         scope="COCO retrieval only"),
    "t2i_r5": MetricMeta("text→image recall@5", "t2i@5", group=_M_RETR,
                         scope="COCO retrieval only"),
    "t2i_r10": MetricMeta("text→image recall@10", "t2i@10", group=_M_RETR,
                          scope="COCO retrieval only"),
    # ---- region-benchmark suite (harvest_region_bench)
    "acc_ann": MetricMeta(
        "strict REC accuracy — the selected candidate IS the gold annotation "
        "(identity, stricter than the IoU ≥ 0.5 criterion top-1 uses)",
        "acc ann", group=_M_DIAG, scope="referring-expression REC with GT candidates"),
    "top10": MetricMeta("top-10 accuracy, micro", "top10", group=_M_ACC,
                        scope="mask-classification columns (refexp masks, ovseg)"),
    "miou": MetricMeta("mean IoU of the selected mask vs the GT mask", "mIoU",
                       group=_M_ACC, scope="refexp mask classification only"),
    "seg_miou": MetricMeta(
        "mean class IoU on SAM2-proposal segmentation", "mIoU", default_on=True,
        group=_M_ACC, scope="joint COCO open-vocabulary segmentation only",
    ),
    "oiou": MetricMeta("overall IoU — Σ intersections / Σ unions over all expressions",
                       "oIoU", group=_M_ACC, scope="refexp mask classification only"),
    "top1_macro_rare": MetricMeta(
        "top-1 macro over RARE classes (LVIS frequency band — the headline band)",
        "top1 rare", group=_M_ACC, scope="LVIS only"),
    "top1_macro_common": MetricMeta(
        "top-1 macro over COMMON classes (LVIS frequency band)",
        "top1 common", group=_M_ACC, scope="LVIS only"),
    "top1_macro_frequent": MetricMeta(
        "top-1 macro over FREQUENT classes (LVIS frequency band)",
        "top1 freq", group=_M_ACC, scope="LVIS only"),
    # Was "ap"/"AP" until the metric rename: the value is the mean reciprocal rank, and in
    # the FG-OVD literature "mAP" means detection mAP — a different quantity —
    # so the old label invited a wrong comparison with published numbers.
    "mrr": MetricMeta(
        "mean reciprocal rank — 1/rank of the positive caption among its hard "
        "negatives, averaged over objects (NOT FG-OVD's detection mAP)", "MRR",
        group=_M_ACC, scope="FG-OVD only"),
    "median_rank": MetricMeta(
        "median rank of the positive caption (1 = beats every hard negative)",
        "med rank", higher_better=False, fmt="count", group=_M_DIAG,
        scope="FG-OVD only"),
    "mean_rank": MetricMeta(
        "mean rank of the positive caption (1 = beats every hard negative)",
        "mean rank", higher_better=False, fmt="count", group=_M_DIAG,
        scope="FG-OVD only"),
    "n": MetricMeta("regions / images scored", "n", fmt="count", group=_M_EXT,
                    scope="every column"),
    "cands": MetricMeta("mean candidate-set size", "cands", fmt="count", group=_M_EXT,
                        scope="region + crop columns"),
}

# raw metric name (after stripping any region-source prefix) -> canonical key
_METRIC_ALIASES = {
    "region_top1": "top1", "top1_micro": "top1",
    "region_top5": "top5", "top5_micro": "top5",
    "top1_macro": "top1_macro", "top5_macro": "top5_macro",
    # The region_recognition runner's OWN macro, written into results.json next
    # to `region_top1`. Previously unmapped, so it landed in `skipped_metrics`
    # and every region-grid macro had to come from the offline recomputation
    # (`join_macro`) instead. That file is keyed by (dataset, model) with no
    # readout, so it can only ever reach a model's DEFAULT-readout row — which is
    # why the whole B/16 family (Alpha-CLIP-B-16 / EVA02, none of which
    # has a default-readout row) showed a blank macro on coco_instances while
    # carrying the number in its own results file. Mapping it here fills those
    # cells from the per-row file, which is readout-correct by construction.
    # join_macro still runs afterwards and wins where it has a record; the two
    # agree by construction (it self-validates its micro against this same file).
    "region_top1_macro": "top1_macro", "region_top5_macro": "top5_macro",
    "region_top1_among_localized": "top1_loc",
    "region_top1_strict": "top1_strict",
    "neg_outrank_rate": "neg",
    "region_localization_miss_rate": "miss",
    "n_regions": "n", "n_images": "n",
    "avg_candidates": "cands",
    "i2t/r@1": "i2t_r1", "i2t/r@5": "i2t_r5", "i2t/r@10": "i2t_r10",
    "t2i/r@1": "t2i_r1", "t2i/r@5": "t2i_r5", "t2i/r@10": "t2i_r10",
}
# Metrics the retrieval runner reports already in percent; everything else is a
# fraction. Normalising here keeps a single formatter in the browser.
_PERCENT_METRICS = {"i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10"}

# Region-source prefixes the region_recognition runner writes its metrics under.
# The runner names the variant `source if region_source == "gt" else region_source`
# (evaluation/dense/region_recognition/runner.py:432), so a GT-geometry run on a
# box-only dataset (VG) emits `box/...` — anything not listed here is DROPPED
# silently into Grid.skipped_metrics, so a new region source must be added here
# or its whole column reads as "never ran".
_SOURCE_PREFIXES = (
    "mask", "box", "sam3_gtbox_mask", "sam3_gtlabel_mask",   # pooled readout
    "mask_crop", "box_crop", "sam3_gtbox_mask_crop", "sam3_gtlabel_mask_crop",  # crop readout
    # value-pool readout (MaskCLIP / CLIPSelf). Same four geometries with the
    # runner's `_{readout}` suffix — without them every cell of the value-pool
    # tree lands in Grid.skipped_metrics and the whole row reads as "never ran".
    "mask_value_pool", "box_value_pool",
    "sam3_gtbox_mask_value_pool", "sam3_gtlabel_mask_value_pool",
)


# --------------------------------------------------------------------------- #
# Saved views — named column sets and named row sets, on TWO INDEPENDENT axes.
#
# The `data-preset` buttons above the table set every axis at once, which makes
# "the fine-grained columns for just the CLIP family" unreachable without hand-
# ticking two pickers. A view touches ONE axis: pick a dataset view and a model
# view and the table is their product. Views are resolved here, against the
# harvested payload, so a button can never claim a column that did not run —
# an unmatched key is dropped and counted, and a view that resolves to nothing
# renders disabled rather than as an empty table the reader has to diagnose.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class View:
    id: str
    label: str
    note: str
    #: Dataset views: fnmatch globs over DATASET_META keys.
    #: Model views: exact `ModelMeta.family` names.
    patterns: tuple[str, ...]


DATASET_VIEWS: tuple[View, ...] = (
    View("basic", "Basic reasoning",
         "Coarse-vocabulary region recognition: one column per benchmark, plus the "
         "SACo mean over the six held-out domains. The question is whether the "
         "region embedding names the right common object at all.",
         ("coco_instances", "ovseg:coco_stuff_171_val", "ovseg:coco_object_81_val",
          "lvis:box", "lvis:mask", "reimagenet_hard", "vg", "imagenet_a",
          "objectnet", "saco_mean_a", "imagenet_s:mask_map")),
    View("finegrained", "Fine-grained reasoning",
         "Language-conditioned discrimination: referring expressions (which of "
         "these regions), PhraseCut mask retrieval, and FG-OVD attribute ranking "
         "(which caption for this region, against attribute-substituted hard "
         "negatives).",
         ("refexp:refcoco_val:gt", "refexp:refcocop_val:gt",
          "refexp:refcocog_umd_val:gt", "refexp_seg:phrasecut_*",
          "fg_ovd:macro:box")),
    # ---- per-domain breakouts of every column family that aggregates. Each is
    # "all the domains + the aggregate", so the mean's spread is visible next to
    # it rather than hidden behind one number.
    View("saco", "SACo domains",
         "All six held-out SACo-Gold domains under protocol A (one annotator per "
         "split) plus their unweighted mean. metaclip is the checkpoint-selection "
         "domain and has no column; annotators b / c / union are in the picker.",
         ("saco_*_a",)),
    View("refexp", "RefExp splits",
         "Every RefCOCO / RefCOCO+ / RefCOCOg split with GT candidate boxes. There "
         "is deliberately no mean column: these are splits of one benchmark with "
         "different candidate-set sizes, so averaging them is not a defined "
         "quantity. MAttNet-proposal variants are in the picker.",
         ("refexp:*:gt",)),
    View("refexp_seg", "RefExp masks",
         "The mask-classification side of the same expressions (MaskInversion "
         "protocol): RefCOCO / RefCOCO+ val and PhraseCut. Scored over candidate "
         "MASKS, so not comparable cell-for-cell with the REC columns above.",
         ("refexp_seg:*",)),
    View("fg_ovd", "FG-OVD tracks",
         "All eight FG-OVD attribute tracks plus the macro over them, at the paper "
         "readout's GT-box geometry; the mask geometry is in the picker.",
         ("fg_ovd:*:box",)),
    View("lvis", "LVIS geometry",
         "LVIS v1 val under both region geometries (GT box vs GT mask). The rare / "
         "common / frequent bands are METRICS, not columns — tick them in the "
         "metric picker to break the column down by frequency.",
         ("lvis:*",)),
    View("imagenet_s", "IN-S919 readouts",
         "Every conditioning variant of the ImageNet-S919 masked-classification "
         "run, including the full-image reference row — the readout ablation, one "
         "column each.",
         ("imagenet_s:*",)),
)

#: Families a model view is allowed to name. Every family MODEL_META spells,
#: plus families whose runs are not in yet: such a view resolves to zero rows and
#: renders as a disabled button that lights up by itself once those rows land,
#: while a TYPO still fails the build instead of quietly disabling a view.
#: EMPTY as of the AAAI checkpoints: SigLIP2-B lived here while it was requested
#: but unrun, and graduated the moment it got MODEL_META entries — which is the
#: whole lifecycle this constant exists to support. Add a family here to declare
#: a view before its runs land.
PLANNED_FAMILIES: frozenset[str] = frozenset()

MODEL_VIEWS: tuple[View, ...] = (
    View("clip_l", "CLIP-L/336",
         "Everything built on OpenAI CLIP-L/14@336: the frozen base under each "
         "readout (pooling, crop, full image, MaskInversion and its ladder), the "
         "author-released Alpha-CLIP checkpoint, and our CLIP finetunes.",
         ("CLIP-L/336", "Alpha-CLIP-L/336")),
    View("siglip2_l", "SigLIP2-L",
         "Every SigLIP2-L row: the frozen base under each readout and the three "
         "region finetunes (MAP head, head-LoRA, LoRA-all-24).",
         ("SigLIP2-L",)),
    View("siglip2_b", "SigLIP2-B",
         "The SigLIP2 base-size comparison. No such rows exist in the results tree "
         "yet — this button turns on by itself once a SigLIP2-B run is harvested.",
         ("SigLIP2-B",)),
    View("b16", "B/16",
         "The B/16 @224 comparison, kept apart from every L/336 view on purpose: "
         "author-released Alpha-CLIP-B/16, frozen EVA02-CLIP-B/16 and frozen "
         "CLIP-B/16. "
         "Reading these rows against the L/336 ones would compare ~4× the visual "
         "compute, not two region readouts.",
         ("B/16",)),
    View("cross_l", "SigLIP2 × CLIP × DINOv3",
         "The cross-backbone comparison at L scale: SigLIP2-L, CLIP-L/336, "
         "Alpha-CLIP-L/336 and DINOv3.txt-L. Mind the DINOv3 resolution caveat "
         "below — those rows were evaluated at 224 px but trained at 384.",
         ("SigLIP2-L", "CLIP-L/336", "Alpha-CLIP-L/336", "DINOv3.txt-L")),
)


def resolve_dataset_view(view: View, present: set[str]) -> tuple[list[str], list[str]]:
    """``(columns that ran, columns declared but absent)`` for one dataset view.

    A pattern matching no DATASET_META key at all is a CODE bug (a renamed
    column, a typo) and raises; a pattern whose columns simply have not been run
    yet is a data gap and is reported, so the button still works for the rest.
    """
    for p in view.patterns:
        if not any(fnmatch(k, p) for k in DATASET_META):
            raise SystemExit(
                f"dataset view {view.id!r}: pattern {p!r} matches no DATASET_META key — "
                "a column was renamed or the pattern is a typo.")
    matched = [k for k in DATASET_META if any(fnmatch(k, p) for p in view.patterns)]
    return ([k for k in matched if k in present],
            [k for k in matched if k not in present])


def resolve_model_view(view: View, models: list[dict]) -> list[str]:
    """Row keys of one model view, in the payload's own row order."""
    known = {m.family for m in MODEL_META.values()} | PLANNED_FAMILIES
    unknown = sorted(set(view.patterns) - known)
    if unknown:
        raise SystemExit(
            f"model view {view.id!r} names unknown families {unknown} — spell them "
            "exactly as ModelMeta.family, or add them to PLANNED_FAMILIES if the "
            "runs are still to come.")
    families = set(view.patterns)
    return [m["key"] for m in models if m["family"] in families]


# --------------------------------------------------------------------------- #
# Model-key canonicalisation
# --------------------------------------------------------------------------- #
_ALPHA_RE = re.compile(r"^(?P<stem>.+?)[ _]a(?P<alpha>\d+(?:\.\d+)?)$")


def split_alpha(model_key: str) -> tuple[str, float | None]:
    """Split ``rbb_s2_maphead_a0.25`` / ``maphead a1.00`` into (stem, alpha)."""
    m = _ALPHA_RE.match(model_key)
    if not m:
        return model_key, None
    return m.group("stem"), float(m.group("alpha"))


def canonical_model(model_key: str) -> str:
    """One key per checkpoint, whatever the family called it.

    Families disagree on both the stem (``siglip2_base`` vs ``base_SigLIP2-L``)
    and the alpha spelling (``_a1`` vs ``_a1.0`` vs `` a1.00``); without this the
    same checkpoint would occupy several rows.
    """
    if model_key in MODEL_ALIASES:
        return MODEL_ALIASES[model_key]
    stem, alpha = split_alpha(model_key)
    stem = MODEL_ALIASES.get(stem, stem)
    return stem if alpha is None else f"{stem}_a{alpha:g}"


# --------------------------------------------------------------------------- #
# Harvest
# --------------------------------------------------------------------------- #
#: How a row read the region out. It is a property of the ROW, not of the
#: dataset: the crop baseline and the pooled readout score the SAME eval, so
#: they must share the dataset columns and differ by row instead.
DEFAULT_READOUT = "MAP-head pooling"
_READOUT_SEP = "::"


def split_readout(model_key: str) -> tuple[str, str]:
    """``"base_CLIP-L-336::crop" -> ("base_CLIP-L-336", "crop")``."""
    stem, sep, ro = model_key.partition(_READOUT_SEP)
    return (stem, ro) if sep else (model_key, DEFAULT_READOUT)


def row_key(model: str, readout: str) -> str:
    return model if readout == DEFAULT_READOUT else f"{model}{_READOUT_SEP}{readout}"


@dataclass
class Grid:
    cells: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)   # dataset -> region source
    n_classes: dict[str, int] = field(default_factory=dict)
    n_images: dict[str, int] = field(default_factory=dict)
    limited: set[str] = field(default_factory=set)          # datasets with at least one subset
    subset_rows: set[tuple[str, str]] = field(default_factory=set)  # (model, dataset)
    models: set[str] = field(default_factory=set)
    readouts: dict[str, str] = field(default_factory=dict)  # row key -> readout label
    datasets: set[str] = field(default_factory=set)
    n_files: int = 0
    skipped_metrics: set[str] = field(default_factory=set)

    def put(self, model: str, ds: str, metric: str, value: float) -> None:
        self.cells.setdefault(model, {}).setdefault(ds, {})[metric] = value
        self.models.add(model)
        self.datasets.add(ds)

    def mark_subset(self, model: str, ds: str) -> None:
        self.limited.add(ds)
        self.subset_rows.add((model, ds))

    def absorb(self, model: str, ds: str, metrics: dict, *, strip_source: bool) -> None:
        for raw, value in metrics.items():
            name = raw
            if strip_source:
                source, sep, rest = raw.partition("/")
                if sep and source in _SOURCE_PREFIXES:
                    self.sources.setdefault(ds, source)
                    name = rest
                elif sep:
                    self.skipped_metrics.add(raw)
                    continue
            key = _METRIC_ALIASES.get(name)
            if key is None:
                self.skipped_metrics.add(raw)
                continue
            v = float(value)
            self.put(model, ds, key, v / 100.0 if key in _PERCENT_METRICS else v)


def is_validation_dataset(ds: str) -> bool:
    """True for the SACo domains reserved for checkpoint selection (see
    ``_VALIDATION_DOMAINS``). Matches every annotator protocol of that domain."""
    return any(ds == f"saco_{dom}_{ann}"
               for dom in _VALIDATION_DOMAINS for ann in _ANNOTATORS)


#: Region-grid tags whose candidates are a per-IMAGE phrase set, not a fixed
#: vocabulary: SACo-Gold scores each region against its own ~20-40 verified
#: negatives (5,531 distinct phrases across the split) and Visual Genome likewise.
#: A "class" there is a phrase seen in one image against its own distractors, so
#: the mean over classes is not the closed-vocabulary quantity the macro column
#: means and is not comparable across rows. conf/eval/recompute_macro.yaml makes
#: the same call by listing only closed-vocabulary tags; this applies it to the
#: macro the region driver writes into its OWN results.json, which it computes
#: unconditionally. Without this the two paths disagree: the offline
#: recomputation refuses these cells while the results file fills them.
_PER_IMAGE_CANDIDATE_TAGS = ("saco", "vg")

#: The results-file macro keys gated by :data:`_PER_IMAGE_CANDIDATE_TAGS`.
_REGION_MACRO_KEYS = ("region_top1_macro", "region_top5_macro")


def _macro_is_meaningful(ds: str) -> bool:
    """Is a per-class mean a comparable quantity on this region-grid column?"""
    return not (ds.startswith(_PER_IMAGE_CANDIDATE_TAGS[0]) or ds in {"vg", "vg_box"})


def harvest_region(root: Path, grid: Grid, *, readout: str = DEFAULT_READOUT) -> int:
    """Read ``<tag>/region_recognition/<ds>/<model>/results.json`` under root.

    Keyed by the **tag** directory, not the dataset name inside the json: the two
    differ (tag ``reimagenet_hard`` lives in dir ``reimagenet``) and the tag is
    what the eval driver and the paper tables both use.
    """
    n = 0
    held_back = 0
    for f in sorted(root.glob("*/region_recognition/*/*/results.json")):
        tag, model = f.parents[3].name, f.parent.name
        payload = json.loads(f.read_text())
        metrics = payload.get("metrics", {})
        if not metrics:                       # failure residue, not a result
            logger.warning("empty metrics in %s — skipped", f)
            continue
        ds = tag
        if is_validation_dataset(ds):
            held_back += 1
            continue
        # A results.json may name its own readout (our Alpha-CLIP export does);
        # otherwise the whole tree shares the harvest's.
        ro = str(payload.get("readout", readout))
        key = row_key(canonical_model(model), ro)
        grid.readouts[key] = ro
        if not _macro_is_meaningful(ds):
            metrics = {k: v for k, v in metrics.items()
                       if k.rpartition("/")[2] not in _REGION_MACRO_KEYS}
        grid.absorb(key, ds, metrics, strip_source=True)
        if payload.get("n_images"):
            grid.n_images[ds] = int(payload["n_images"])
        # `limit` caps how many images the runner scored. Non-zero means the
        # column is a subset, which changes what every number in it means, so it
        # is tracked rather than assumed away.
        if payload.get("limit"):
            grid.mark_subset(key, ds)
        else:
            grid.subset_rows.discard((key, ds))
        grid.n_files += 1
        n += 1
    if held_back:
        logger.info("held back %d validation results (%s) from %s — reserved for "
                    "checkpoint selection", held_back,
                    ", ".join(sorted(_VALIDATION_DOMAINS)), root)
    return n


#: ImageNet-S conditioning variants that are ALSO a row readout elsewhere in the
#: table, and the readout they correspond to. This grid is the one family that
#: puts the conditioning on the COLUMN axis (`imagenet_s:mask_crop` next to
#: `imagenet_s:mask_map`), so by default every variant lands on the model's bare
#: row. That is right for the patch-bag variants — the bare row IS the pooling
#: row — but wrong for `alpha`: Alpha-CLIP has no pooling row at
#: all, only `::alpha channel` / `::crop` / `::full image`, so the bare row would
#: be a phantom created solely to hold this one cell, labelled "MAP-head pooling"
#: for a model that cannot pool. The cell should land on that model's existing
#: row rather than open a new one; this is what makes that true.
_INS_VARIANT_READOUT = {"alpha": "alpha channel"}


def harvest_imagenet_s(path: Path, grid: Grid) -> int:
    """One dataset column per conditioning variant of the masked-classification run."""
    n = 0
    for entry in json.loads(path.read_text()).get("results", []):
        variant = entry["variant"]
        ds = f"imagenet_s:{variant}"
        readout = _INS_VARIANT_READOUT.get(variant)
        for model, metrics in entry.get("metrics", {}).items():
            key = canonical_model(model)
            if readout is not None:
                key = row_key(key, readout)
                grid.readouts[key] = readout
            grid.absorb(key, ds, metrics, strip_source=False)
            if metrics.get("n_classes_seen"):
                grid.n_classes[ds] = int(metrics["n_classes_seen"])
            if metrics.get("n_images"):
                grid.n_images[ds] = int(metrics["n_images"])
            n += 1
    grid.n_files += 1
    return n


def harvest_joint_segmentation(path: Path, grid: Grid) -> int:
    result = json.loads(path.read_text(encoding="utf-8"))
    n_images = int(result["images"])
    n_cells = 0
    for model, benchmarks in result["metrics"].items():
        row = canonical_model(model)
        for benchmark, metrics in benchmarks.items():
            dataset = _JOINT_SEGMENTATION_DATASETS[benchmark]
            score = float(metrics["mIoU"])
            existing = grid.cells.get(row, {}).get(dataset, {})
            if "seg_miou" in existing:
                if existing["seg_miou"] != score or existing["n"] != n_images:
                    logger.warning("conflicting segmentation result for %s / %s in %s",
                                   row, dataset, path)
                continue
            grid.put(row, dataset, "seg_miou", score)
            grid.put(row, dataset, "n", n_images)
            if n_images < int(result["dataset_size"]):
                grid.mark_subset(row, dataset)
            n_cells += 1
    grid.n_files += bool(n_cells)
    return n_cells


def harvest_retrieval(root: Path, grid: Grid) -> int:
    """Flat ``<dataset>/<model>/results.json`` tree written by ``task=retrieval``."""
    n = 0
    for f in sorted(root.glob("*/*/results.json")):
        payload = json.loads(f.read_text())
        if payload.get("limit"):              # smoke runs share the tree
            logger.info("skipping limited run %s (limit=%s)", f, payload["limit"])
            continue
        grid.absorb(canonical_model(payload["model"]), payload["dataset"],
                    payload.get("metrics", {}), strip_source=False)
        if payload.get("n_images"):
            grid.n_images[payload["dataset"]] = int(payload["n_images"])
        grid.n_files += 1
        n += 1
    return n


# --------------------------------------------------------------------------- #
# Region-benchmark suite: refexp / LVIS / FG-OVD / ovseg dense_bench trees,
# discovered by directory glob under the per-user report dir (the same discovery
# contract as scripts/report_gen/region_bench_report.py, which renders the full
# model × readout matrices; this table carries only the paper readouts).
# --------------------------------------------------------------------------- #
_BENCH_SEP = " · "

#: MaskInversion's row readout. Spelled EXACTLY as the region-grid export
#: (export_maskinversion_to_paper_eval) spells it, so bench cells land on the
#: same row as that protocol's region-grid columns. The bench configs
#: (conf/eval/{refexp,lvis,fg_ovd}_maskinv.yaml) pin the same protocol the label
#: states — 10 iterations / lr 0.1 / 448 px — change the label here if a bench
#: run ever diverges from it, never let two protocols share the row.
MASKINV_READOUT = "MaskInversion (10 it · lr 0.1 · 448px)"

#: The value-pathway row: MaskCLIP-zhou / CLIPSelf's `forward_without_attn` —
#: the last block with self-attention mixing DISCARDED, per-token value+output
#: projection, L2-normalised, plain-mean over the region's bag. Named for
#: MaskCLIP because that is the method the readout is, and to keep it distinct
#: from the two TextRegion rungs, which build ON this pathway but add
#: multi-resolution and global-patch filtering on top. Same string for the
#: region-grid tree (report.value_pool_root) and the bench shards, so one model's
#: cells never split across two rows.
VALUE_POOL_READOUT = "MaskCLIP value pooling"

#: The published Alpha-CLIP region readout (evaluation/dense/
#: region_embedders.py::MASKED_CROP_ALPHA). One string for the region-grid export
#: and the bench shards, like VALUE_POOL_READOUT above, so one model's cells
#: never split across two rows.
MASKED_CROP_ALPHA_READOUT = "1.5x crop + alpha"

#: readout spelling in the bench metrics -> this table's row readout. Each
#: runner spells the same readout its own way (refexp: `alpha`; LVIS:
#: `Alpha-CLIP alpha channel`); the row labels here are the region-grid
#: exports' spellings, so every family of one model x readout shares one row.
#: Readouts not listed are hub-only detail (the unconditioned-MAP duplicate,
#: the invalid LVIS patch-GAP, refexp's projected-patch gap) and are skipped
#: here — see the region_bench report for those.
_BENCH_READOUTS = {
    "region_pool": DEFAULT_READOUT,
    "region MAP (conditioned)": DEFAULT_READOUT,
    "crop": "crop",
    "crop+resize (global encode)": "crop",
    "alpha": "alpha channel",
    "Alpha-CLIP alpha channel": "alpha channel",
    # The readout Alpha-CLIP actually PUBLISHES region recognition
    # with: a square 1.5x box crop whose alpha channel carries the mask
    # restricted to that crop. A DIFFERENT row from "alpha channel", not a
    # variant of it — on a 224px/patch-16 grid it is worth +22 macro points on
    # Instance-COCO and +21 on LVIS over the full-frame conditioning, so folding the two together
    # would average two different protocols into one cell. Raw name (region grid
    # / refexp / FG-OVD) and LVIS/ovseg display label, both onto the one row.
    MASKED_CROP_ALPHA_READOUT: MASKED_CROP_ALPHA_READOUT,
    "masked_crop_alpha": MASKED_CROP_ALPHA_READOUT,
    "1.5x crop + alpha channel": MASKED_CROP_ALPHA_READOUT,
    "mask_inversion": MASKINV_READOUT,
    "MaskInversion (test-time)": MASKINV_READOUT,
    # TextRegion (Xiao et al., TMLR 2025) — training-free region tokens from the
    # value pathway. Two rungs, spelled by raw name (refexp) and display label
    # (LVIS / ovseg) — mapping pinned by evaluation/dense/lvis/runner.py on the
    # textregion branch: `textregion` = the faithful recipe (multi-resolution +
    # global-patch filter ON), `textregion_plain` = both tricks stripped.
    "textregion": "TextRegion (multi-res + filter)",
    "TextRegion (multi-res + filter)": "TextRegion (multi-res + filter)",
    "textregion_plain": "TextRegion (native res, no tricks)",
    "TextRegion (native res, no tricks)": "TextRegion (native res, no tricks)",
    # MaskCLIP value pooling — raw name (region grid / FG-OVD) and the LVIS/ovseg
    # display label, both onto the one row. The LVIS spelling says
    # "TextRegion-style" because TextRegion is what put the pathway back in the
    # literature, but the readout it runs is the plain MaskCLIP one, with neither
    # of TextRegion's two additions — so it belongs here, NOT on either
    # TextRegion row above.
    "value_pool": VALUE_POOL_READOUT,
    "value pooling (TextRegion-style)": VALUE_POOL_READOUT,
}

#: The MaskInversion LADDER: every rung's readout spelling (the raw name the
#: refexp/FG-OVD runners emit AND the LVIS display label — both reach here) ->
#: the protocol-free base of its row label. The resolution is appended by
#: :func:`_maskinv_readout`, because it differs per backbone and IS part of the
#: protocol. Plain ``mask_inversion`` is in here too so all five rungs get their
#: resolution the same way; :data:`_BENCH_READOUTS` still maps it for the CLIP
#: shards, and the two agree by construction (see the assert below).
_MASKINV_LADDER = {
    "mask_inversion": "MaskInversion",
    "MaskInversion (test-time)": "MaskInversion",
    "mask_inversion_cropinit": "MaskInversion + crop init",
    "MaskInversion + crop init": "MaskInversion + crop init",
    "mask_inversion_denoised": "MaskInversion + sink denoising",
    "MaskInversion + sink denoising": "MaskInversion + sink denoising",
    "mask_inversion_adapted": "MaskInversion + crop init + denoising",
    "MaskInversion + crop init + denoising": "MaskInversion + crop init + denoising",
}

#: The SigLIP2-L shards run the ladder at 384 px — the backbone's NATIVE
#: resolution — where the CLIP-L shards run at 448 (see
#: conf/eval/maskinversion_region_s2l.yaml for the argument). The protocol is
#: part of the row label and two protocols must never share a row, so the
#: resolution has to be recoverable at harvest time. A bench `metrics.json`
#: records only `results` — no config block — so the DIRECTORY NAME is the only
#: signal available, exactly as for the anchor-alpha sweep above.
_MASKINV_S2L_RE = re.compile(r"_s2l(?:_|$)")

#: ``key_bias_pool`` is NOT a MaskInversion variant — it optimises a per-key bias
#: in the MAP attention rather than the query-side embedding, and its iteration
#: count is its own (the step is far cheaper). Its own label, therefore, and
#: SigLIP2-only: CLIP pools through a CLS token and cannot serve the row.
_KEY_BIAS_READOUTS = {
    "key_bias_pool": "MAP key-bias pooling (100 it · lr 0.1 · 384px)",
    "MAP key-bias pooling (test-time)": "MAP key-bias pooling (100 it · lr 0.1 · 384px)",
}


def _maskinv_readout(base: str, dir_name: str) -> str:
    """Row label for a MaskInversion rung, with the shard's resolution in it."""
    px = 384 if _MASKINV_S2L_RE.search(dir_name) else 448
    return f"{base} (10 it \u00b7 lr 0.1 \u00b7 {px}px)"


# The ladder's plain rung must reproduce the existing CLIP label EXACTLY, or the
# SigLIP2 work would silently move every already-published MaskInversion cell to
# a new row.
assert _maskinv_readout(_MASKINV_LADDER["mask_inversion"], "fg_ovd_maskinv") == \
    MASKINV_READOUT, "MaskInversion row label drift"

#: FG-OVD pushes non-default readouts into the VARIANT (`box_alpha`,
#: `mask_mask_inversion` — evaluation/dense/fg_ovd/runner.py `_variant`); these
#: suffixes map back to (bare geometry, row readout). An unknown suffixed
#: variant becomes its own unlabelled column — visible, never silently merged.
#: Maps to the readout NAME, not to a row label: the label is then resolved by
#: :func:`_resolve_bench_readout` exactly as for the other tasks, so FG-OVD
#: cannot drift into its own spelling of a shared row. Most-specific suffix
#: FIRST — and that is now load-bearing, not defensive: `_masked_crop_alpha` ends
#: with `_alpha`, so an `_alpha`-first scan would file the published crop+alpha
#: protocol under the full-frame alpha row (and invent a `box_masked_crop`
#: column for it). The assert below pins the ordering for every future rung.
_FGOVD_VARIANT_READOUTS = {
    "_mask_inversion_cropinit": "mask_inversion_cropinit",
    "_mask_inversion_denoised": "mask_inversion_denoised",
    "_mask_inversion_adapted": "mask_inversion_adapted",
    "_mask_inversion": "mask_inversion",
    "_key_bias_pool": "key_bias_pool",
    "_textregion_plain": "textregion_plain",
    "_textregion": "textregion",
    # BEFORE `_alpha`, which it ends with — see the ordering note above.
    "_masked_crop_alpha": "masked_crop_alpha",
    "_alpha": "alpha",
    # `crop` is box-defined, so the fg_ovd runner scores it once and the only
    # variant it ever emits is `box_crop` — it still needs a mapping here or the
    # crop row lands in an unlabelled `fg_ovd:macro:box_crop` column of its own
    # instead of merging into the `box` column as a second readout row.
    "_crop": "crop",
    # Value pooling joined this task's readout axis on 2026-07-31 (see
    # evaluation/dense/config.py::READOUT_AXIS). Without an entry here its
    # `box_value_pool` / `mask_value_pool` variants each open an unlabelled
    # `fg_ovd:<track>:<variant>` column — 18 of them, one per (track, source) —
    # rather than becoming the value-pool ROW of the ordinary box/mask columns.
    # That is the documented fallback working as intended, not a silent merge,
    # which is exactly how the gap was caught.
    "_value_pool": "value_pool",
}

# The scan takes the FIRST matching suffix, so a key that ENDS WITH another key
# must be listed BEFORE it — otherwise every variant of the longer readout also
# matches the shorter one and is silently filed under its row. `_masked_crop_alpha`
# / `_alpha` is exactly that pair: without the ordering, the published crop+alpha
# protocol lands in the full-frame alpha row.
for _i, _sfx in enumerate(_FGOVD_VARIANT_READOUTS):
    _earlier = list(_FGOVD_VARIANT_READOUTS)[:_i]
    _shadowing = [_o for _o in _earlier if _sfx.endswith(_o)]
    assert not _shadowing, (
        f"_FGOVD_VARIANT_READOUTS: {_sfx!r} ends with {_shadowing!r}, which the "
        f"suffix scan reaches first — move {_sfx!r} above them."
    )


def _resolve_bench_readout(name: str, dir_name: str) -> str | None:
    """Row label for one bench readout spelling, or ``None`` for a hub-only row.

    One resolver for all four readout-axis tasks: they spell the same readout
    differently (`mask_inversion` / `MaskInversion (test-time)`), and every
    spelling has to reach the SAME row or a model's ladder splits across rows.
    """
    if name in _KEY_BIAS_READOUTS:
        return _KEY_BIAS_READOUTS[name]
    if name in _MASKINV_LADDER:
        return _maskinv_readout(_MASKINV_LADDER[name], dir_name)
    return _BENCH_READOUTS.get(name)

#: The anchor-alpha sweep (paper 4.2's anchor regulariser, swept {1, 2.5, 5, 10}
#: on RefCOCO/RefCOCO+/FG-OVD) re-runs the SAME pinned protocol with only that
#: knob varied — and spells its metrics columns identically, so the value lives
#: ONLY in the directory name (`refexp_maskinv_a2.5_refcoco`). Each sweep value
#: becomes its own row, WiSE-FT-alpha-style, by suffixing the readout label; the
#: unsuffixed MASKINV_READOUT row is anchor α=0 (the main shards).
_MASKINV_ANCHOR_RE = re.compile(r"maskinv_a(\d+(?:\.\d+)?)")

_REFEXP_VARIANT_SLUGS = {"gt_candidates": "gt", "mattnet_candidates": "mattnet"}

#: raw bench metric -> canonical table metric, per task. Raw names not listed
#: land in Grid.skipped_metrics (logged), same as the region grid's policy.
_BENCH_METRIC_ALIASES: dict[str, dict[str, str]] = {
    "refexp_rec": {"acc": "top1", "acc_ann": "acc_ann",
                   "avg_candidates": "cands", "n_expressions": "n"},
    "refexp_mask_cls": {"top1": "top1", "top5": "top5", "top10": "top10",
                        "mIoU": "miou", "oIoU": "oiou",
                        "avg_candidates": "cands", "n_expressions": "n"},
    "lvis_region_recognition": {
        "macc_top1": "top1_macro", "macc_top5": "top5_macro",
        "macc_top1_rare": "top1_macro_rare",
        "macc_top1_common": "top1_macro_common",
        "macc_top1_frequent": "top1_macro_frequent",
        "micro_top1": "top1", "n_regions": "n"},
    # Producer key is `mrr` (legacy `map` is renamed by fg_ovd_compat on read).
    "fg_ovd_ranking": {"mrr": "mrr", "rank@1": "top1",
                       "median_rank": "median_rank", "mean_rank": "mean_rank",
                       "n_objects": "n"},
    "seg_gtmask_retrieval": {"top1": "top1", "top5": "top5", "top10": "top10",
                             "macro_top1": "top1_macro", "n_regions": "n"},
}


def _bench_slug(text: str) -> str:
    """``"RefCOCO+ (val)" -> "refcocop_val"`` — '+' must survive as a letter or
    RefCOCO and RefCOCO+ would collide on one key."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower().replace("+", "p")).strip("_")


def _bench_dataset_key(task: str, variant: str, dataset: str, sub: str) -> str | None:
    """The table column for one bench result cell; None = not tabled here."""
    if task == "refexp_rec":
        v = _REFEXP_VARIANT_SLUGS.get(variant, _bench_slug(variant))
        return f"refexp:{_bench_slug(dataset)}:{v}"
    if task == "refexp_mask_cls":
        return f"refexp_seg:{_bench_slug(dataset)}"
    if task == "lvis_region_recognition":
        return f"lvis:{variant}"
    if task == "fg_ovd_ranking":
        track = "macro" if sub.startswith("macro") else _bench_slug(sub)
        return f"fg_ovd:{track}:{variant}"
    if task == "seg_gtmask_retrieval":
        return f"ovseg:{_bench_slug(dataset)}"
    return None


def harvest_region_bench(root: Path, grid: Grid, *, include: list[str],
                         exclude: list[str], secondary: list[str]) -> tuple[int, int]:
    """Fold every discovered bench run under ``root`` into the grid.

    Two runs may legitimately cover the same column with different models (the
    SigLIP2 and CLIP-L shards of one benchmark). The same (row, column, metric)
    arriving twice keeps the FIRST value, and dirs matching ``secondary`` are
    processed last: the Alpha-CLIP/MaskInversion shards re-run base_CLIP-L-336
    reference columns for shard-internal comparability, and those must defer to
    the dedicated CLIP-L shard rather than win by directory sort order (their
    deltas are run-to-run noise, logged at INFO). A conflict between two
    PRIMARY dirs means two incompatible evals share the tree (e.g. the LVIS 5k
    subset next to a full-split rerun) — that warns, and the fix is an explicit
    ``bench_exclude`` entry, never a silent mix of protocols in one column.
    """
    claimed: dict[tuple[str, str, str], tuple[str, float]] = {}
    conflicts: dict[tuple[str, str], bool] = {}     # (ds, pair) -> loser is secondary
    n_runs = n_cells = 0
    discovered = sorted(
        (p for p in root.iterdir() if p.is_dir()
         and any(fnmatch(p.name, g) for g in include)
         and not any(fnmatch(p.name, g) for g in exclude)),
        key=lambda p: (any(fnmatch(p.name, g) for g in secondary), p.name))
    for d in discovered:
        is_secondary = any(fnmatch(d.name, g) for g in secondary)
        f = d / "metrics.json"
        if not f.is_file():
            logger.info("bench dir %s has no metrics.json yet — skipped (run in flight?)",
                        d.name)
            continue
        used = False
        # FG-OVD rows come in two layouts (before and after the metric rename) and with the metric
        # named `map` or `mrr`; normalize both onto one shape before reading —
        # see scripts/report_gen/fg_ovd_compat.py.
        results = normalize_fg_ovd_results(json.loads(f.read_text()).get("results", []))
        for entry in results:
            task, variant = str(entry.get("task", "")), str(entry.get("variant", ""))
            aliases = _BENCH_METRIC_ALIASES.get(task)
            if aliases is None or variant.endswith("-patchhist"):
                continue
            for col, metrics in entry.get("metrics", {}).items():
                model, _, sub = col.partition(_BENCH_SEP)
                ds_variant = variant
                if task == "fg_ovd_ranking":     # sub is a data track, not a readout
                    readout = DEFAULT_READOUT
                    for sfx, name in _FGOVD_VARIANT_READOUTS.items():
                        if variant.endswith(sfx):
                            readout = _resolve_bench_readout(name, d.name)
                            ds_variant = variant[: -len(sfx)]
                            break
                else:
                    readout = (_resolve_bench_readout(sub, d.name) if sub
                               else DEFAULT_READOUT)
                if readout is None:
                    continue                     # hub-only readout
                if readout == MASKINV_READOUT:
                    anchor = _MASKINV_ANCHOR_RE.search(d.name)
                    if anchor:
                        readout = f"{readout[:-1]} · anchor α={anchor.group(1)})"
                ds = _bench_dataset_key(task, ds_variant, str(entry.get("dataset", "")), sub)
                row = row_key(canonical_model(model), readout)
                for raw, value in metrics.items():
                    key = aliases.get(raw)
                    if key is None:
                        grid.skipped_metrics.add(f"{task}:{raw}")
                        continue
                    v = float(value)
                    prev = claimed.get((row, ds, key))
                    if prev is not None:
                        if prev[0] != d.name and prev[1] != v:
                            conflicts[(ds, prev[0] + " vs " + d.name)] = is_secondary
                        continue
                    claimed[(row, ds, key)] = (d.name, v)
                    grid.readouts[row] = readout
                    grid.put(row, ds, key, v)
                    n_cells += 1
                for raw_nc in ("n_classes_eval", "n_classes"):
                    if metrics.get(raw_nc):
                        grid.n_classes[ds] = int(metrics[raw_nc])
                # The LVIS runs score the deliberate 5k-image stratified subset
                # (see DATASET_META's note); mark the column so the header says
                # so. Drop this once full-split reruns replace the subset dirs.
                if task == "lvis_region_recognition":
                    grid.mark_subset(row, ds)
                used = True
        if used:
            grid.n_files += 1
            n_runs += 1
    for (ds, pair), loser_secondary in sorted(conflicts.items()):
        if loser_secondary:
            logger.info("bench column %s: %s — the secondary shard's reference column "
                        "defers to the dedicated shard (expected)", ds, pair)
        else:
            logger.warning(
                "bench column %s got DIFFERENT values for the same row+metric from %s — "
                "kept the first; exclude one tree via report.bench_exclude", ds, pair)
    return n_runs, n_cells


def join_macro(path: Path, grid: Grid) -> int:
    """Join the offline macro recomputation onto region cells that already exist."""
    joined = 0
    for rec in json.loads(path.read_text()):
        ds, model = rec["dataset"], canonical_model(rec["model"])
        if ds not in grid.cells.get(model, {}):
            logger.warning("macro record for unknown cell %s/%s — skipped", ds, model)
            continue
        for raw, key in (("top1_macro", "top1_macro"), ("top5_macro", "top5_macro")):
            if rec.get(raw) is not None:
                grid.put(model, ds, key, float(rec[raw]))
                joined += 1
        if rec.get("n_classes"):
            grid.n_classes[ds] = int(rec["n_classes"])
    return joined


MICRO_MACRO_GAP = "top1_micro_macro_gap"


def add_micro_macro_gap(grid: Grid) -> int:
    """Fill ``top1 − top1_macro`` on every cell that carries both.

    Run AFTER ``join_macro``, since most macro values arrive from the offline
    recomputation rather than from the results files. Cells holding only one of
    the two are left empty: a gap against a missing half is not a small number,
    it is no number.
    """
    added = 0
    for model, per_ds in grid.cells.items():
        for ds, cell in per_ds.items():
            micro, macro = cell.get("top1"), cell.get("top1_macro")
            if micro is None or macro is None:
                continue
            grid.put(model, ds, MICRO_MACRO_GAP, micro - macro)
            added += 1
    return added


def add_saco_means(grid: Grid) -> int:
    """Synthesise one ``saco_mean_<annotator>`` column per annotator protocol.

    Strictly all-or-nothing per (row, metric): a mean over whichever domains
    happen to have finished would move when a shard lands, so a row that is
    missing even one domain gets no cell rather than a number that silently
    means something different from its neighbours. Domains are weighted
    equally — this is a mean over domains, not over regions, so a large domain
    cannot carry the column.

    ``n`` is summed instead of averaged: the reader wants the total support
    behind the mean, and a "mean number of regions" is not a useful quantity.
    """
    added = 0
    for ann in _ANNOTATORS:
        domains = [f"saco_{dom}_{ann}" for dom, _ in _SACO_DOMAINS]
        missing = [d for d in domains if d not in grid.datasets]
        if missing:
            logger.info("no %s%s column: %d of %d domains absent from the results tree",
                        SACO_MEAN_PREFIX, ann, len(missing), len(domains))
            continue
        mean_ds = f"{SACO_MEAN_PREFIX}{ann}"
        for model, per_ds in list(grid.cells.items()):
            cells = [per_ds.get(d) for d in domains]
            if any(c is None for c in cells):
                continue
            for metric in {m for c in cells for m in c}:
                values = [c.get(metric) for c in cells]
                if any(v is None for v in values):
                    continue
                total = sum(values)
                grid.put(model, mean_ds, metric,
                         total if metric == "n" else total / len(values))
                added += 1
            if mean_ds in per_ds and any((model, ds) in grid.subset_rows for ds in domains):
                grid.mark_subset(model, mean_ds)
        if mean_ds not in grid.datasets:      # no row spanned every domain
            continue
        # The header carries the aggregate's own footprint, not any one domain's.
        if all(d in grid.n_images for d in domains):
            grid.n_images[mean_ds] = sum(grid.n_images[d] for d in domains)
    return added


# --------------------------------------------------------------------------- #
# Row selection
# --------------------------------------------------------------------------- #
def filter_models(grid: Grid, *, include: list[str], exclude: list[str]) -> list[str]:
    """Restrict the grid to rows matching ``include`` and not ``exclude``.

    Both are fnmatch globs over the **row key**, which carries the readout suffix
    (``base_CLIP-L-336::crop``): a checkpoint glob (``base_CLIP-L-336*``) therefore
    keeps *every* readout of that checkpoint, including readouts harvested after
    this config was written — a MaskInversion sweep that lands later needs no
    config edit to appear.

    An empty ``include`` keeps everything, so a report that wants the whole tree
    simply declares no patterns. Columns left holding no value at all are dropped
    with the rows: a column of nothing but dashes is noise, and the dataset views
    already report a declared-but-absent column rather than pretending it ran.

    Returns the dropped row keys, sorted, for the provenance list.
    """
    if not include and not exclude:
        return []
    kept = {m for m in grid.models
            if (not include or any(fnmatch(m, p) for p in include))
            and not any(fnmatch(m, p) for p in exclude)}
    for p in include:
        # A data gap, not a code bug: the row may be a sweep still in flight, so
        # this warns rather than raising (a typo shows up as the same warning plus
        # a row count that does not match what was asked for).
        if not any(fnmatch(m, p) for m in grid.models):
            logger.warning("report.model_include pattern %r matches no harvested row", p)
    if not kept:
        raise SystemExit(
            f"report.model_include {include} / model_exclude {exclude} left 0 of "
            f"{len(grid.models)} rows — the table would be empty. Harvested rows: "
            f"{sorted(grid.models)}")
    dropped = sorted(grid.models - kept)
    grid.models = kept
    grid.cells = {k: v for k, v in grid.cells.items() if k in kept}
    grid.readouts = {k: v for k, v in grid.readouts.items() if k in kept}
    still_filled = {ds for per_ds in grid.cells.values() for ds in per_ds}
    empty = sorted(grid.datasets - still_filled)
    if empty:
        logger.info("dropped %d column(s) left empty by the row filter: %s",
                    len(empty), ", ".join(empty))
    grid.datasets = still_filled
    logger.info("row filter: kept %d rows, dropped %d", len(kept), len(dropped))
    return dropped


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #
_FAMILY_ORDER = ["SigLIP2-L", "CLIP-L/336", "DINOv3.txt-L"]


def _meta_key(model_key: str) -> str:
    """One MODEL_META entry serves a whole alpha sweep — and every readout of it."""
    return split_alpha(split_readout(model_key)[0])[0]


def _model_section(model_key: str, meta: "ModelMeta | None") -> str:
    """Line-of-work sub-heading inside a backbone group in the model picker.

    ``family`` (the backbone) stays the PRIMARY grouping; this is the second
    level, so one CLIP-L/336 heading no longer mixes the frozen base, the AAAI
    curriculum and the WiSE-FT sweep. Read off the MODEL_META key prefix — the
    exact prefixes ``_model_sort_key`` already orders base→AAAI→WiSE-FT by, so
    the sections render in that order with no extra sort. A family with a single
    section is rendered flat by the picker, so this label is only ever seen where
    two or more lines share a backbone.
    """
    if meta is not None and meta.is_base:
        return "base"
    stem = _meta_key(model_key)
    if stem.startswith("aaai_"):
        return "AAAI"
    if stem.startswith("rbb_"):
        return "WiSE-FT"
    if stem.startswith("textregion"):
        return "TextRegion"
    return "other"


def _natural(text: str):
    """Digit-aware sort key: `anchor α=2.5` orders before `anchor α=10`.

    Type tags keep str-vs-float comparisons from ever meeting: re.split with a
    capturing group alternates text and number positions, so equal-structure
    labels compare their numbers numerically and unlike labels compare text.
    """
    return [(1, float(t)) if i % 2 else (0, t)
            for i, t in enumerate(re.split(r"(\d+(?:\.\d+)?)", text))]


def _model_sort_key(key: str):
    meta = MODEL_META.get(_meta_key(key))
    fam = meta.family if meta else "zz"
    fam_i = _FAMILY_ORDER.index(fam) if fam in _FAMILY_ORDER else len(_FAMILY_ORDER)
    stem, ro = split_readout(key)
    return (fam_i, 0 if (meta and meta.is_base) else 1, _meta_key(key),
            split_alpha(stem)[1] or 0.0,
            _natural("" if ro == DEFAULT_READOUT else ro))


def _dataset_sort_key(key: str):
    groups = ([G_CORE] + [g for g, _ in _ANNOTATORS.values()]
              + [G_REFEXP, G_LVIS, G_FGOVD, G_OVSEG, G_INS, G_RETR])
    meta = DATASET_META.get(key)
    grp = meta.group if meta else "Other"
    order = list(DATASET_META)
    return (groups.index(grp) if grp in groups else len(groups),
            order.index(key) if key in order else 999, key)


#: TWO different knobs are both called α in this table, and they are unrelated:
#: the WiSE-FT interpolation weight (a property of the WEIGHTS, swept per
#: checkpoint) and MaskInversion's anchor regulariser (a property of the
#: READOUT, paper 4.2's ``alpha * (1 - cos(LET, global))``). The anchor value is
#: carried inside the readout label, where the harvest puts it; parsing it back
#: out here gives it its own payload field, and so its own labelled column,
#: instead of leaving a reader to spot it inside a long string and read it as
#: the WiSE-FT one.
_READOUT_ANCHOR_RE = re.compile(r"anchor α=(\d+(?:\.\d+)?)")


def _anchor_alpha(readout: str) -> float | None:
    """MaskInversion's anchor-regulariser weight for one readout label.

    ``None`` for any non-MaskInversion readout — the knob does not exist there,
    which is a different statement from "it is zero". A MaskInversion readout
    with no ``anchor α=`` suffix is the main shard, which
    ``conf/eval/maskinversion_region.yaml`` pins at
    ``protocol.mask_inversion.alpha: 0.0`` (anchor off).
    """
    m = _READOUT_ANCHOR_RE.search(readout)
    if m:
        return float(m.group(1))
    return 0.0 if readout.startswith("MaskInversion") else None


def print_results(grid: Grid, stream: TextIO) -> None:
    """Write one TSV row per available measurement using the table's metric units."""
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("dataset", "model", "readout", "metric", "value", "unit", "n_scored", "scope"))
    for dataset in sorted(grid.datasets, key=_dataset_sort_key):
        for row in sorted(grid.models, key=_model_sort_key):
            scope = "subset" if (row, dataset) in grid.subset_rows else ""
            cells = grid.cells[row].get(dataset, {})
            model, readout = split_readout(row)
            readout = grid.readouts.get(row, readout)
            for metric, value in cells.items():
                if metric == "n":
                    continue
                if METRIC_META[metric].fmt == "count":
                    formatted, unit = f"{value:g}", "count"
                else:
                    formatted = f"{100 * value:.2f}"
                    unit = "pp" if metric == "top1_micro_macro_gap" else "%"
                count = cells.get("n")
                n_scored = "" if count is None else f"{count:g}"
                writer.writerow((dataset, model, readout, metric, formatted, unit,
                                 n_scored, scope))


def build_payload(grid: Grid, *, strict_meta: bool) -> dict:
    unknown = sorted({_meta_key(m) for m in grid.models} - set(MODEL_META))
    if unknown:
        msg = (f"{len(unknown)} model tag(s) in the results tree have no MODEL_META entry, "
               f"so their backbone/training columns would be blank: {unknown}")
        if strict_meta:
            raise SystemExit(msg + "\nAdd them to MODEL_META, or pass report.strict_meta=false.")
        logger.warning(msg)

    models = []
    for key in sorted(grid.models, key=_model_sort_key):
        meta = MODEL_META.get(_meta_key(key))
        # The alpha lives in the STEM, not in the row key: a non-default readout
        # SUFFIXES the key (`rbb_s2_maphead_a0.5::crop`), so splitting the raw key
        # leaves every crop / MaskInversion row at alpha=None — which showed up as
        # four identically-labelled rows with a blank α column, and made "the α=1
        # endpoints" unselectable on any readout but the default.
        alpha = split_alpha(split_readout(key)[0])[1]
        # Spelled out in the row label too: a bare "α=0.5" next to a readout that
        # also carries an α is the exact ambiguity the separate columns fix.
        # The DAGGER comes from `early_stop`, never written into the label by
        # hand: the marker on the row and the caveat box that explains it are then
        # generated from one field and cannot drift apart. It goes on the FIRST
        # label segment — the run/curriculum, which is what was stopped early —
        # rather than at the end, where it would read as a property of the last
        # thing named ("MAP head†") and would land mid-label once the WiSE-FT
        # suffix is appended.
        label = key if meta is None else meta.label
        if meta is not None and meta.early_stop:
            head, sep, rest = label.partition(" · ")
            label = f"{head}†{sep}{rest}"
        if alpha is not None:
            label += f"  WiSE-FT α={alpha:g}"
        readout = grid.readouts.get(key, DEFAULT_READOUT)
        models.append({
            "key": key, "label": label,
            "readout": readout,
            "anchorAlpha": _anchor_alpha(readout),
            "family": meta.family if meta else "unknown provenance",
            "section": _model_section(key, meta),
            "backbone": meta.backbone if meta else "",
            "alpha": alpha,
            "trained": meta.trained if meta else "",
            "trainableParams": meta.trainable if meta else None,
            "totalParams": meta.total if meta else None,
            "dataSource": meta.data_source if meta else "",
            "dataN": meta.data_n if meta else None,
            "isBase": bool(meta and meta.is_base),
            "baseKey": meta.base_key if meta else None,
            "note": meta.note if meta else "",
            "earlyStop": meta.early_stop if meta else "",
        })

    datasets = []
    for key in sorted(grid.datasets, key=_dataset_sort_key):
        meta = DATASET_META.get(key)
        if meta is None:
            logger.warning("dataset %r has no DATASET_META entry — shown unlabelled", key)
        n_reg = max((c.get(key, {}).get("n", 0) for c in grid.cells.values()), default=0)
        datasets.append({
            "key": key,
            "label": meta.label if meta else key,
            "group": meta.group if meta else "Other",
            "note": meta.note if meta else "",
            "source": grid.sources.get(key, ""),
            "nRegions": int(n_reg) or None,
            "nImages": grid.n_images.get(key),
            # Whether `n` counts regions or whole images — the ImageNet-S and
            # retrieval columns score images, so calling those "regions" would
            # misdescribe them in the tooltip.
            "perRegion": (meta.group if meta else "") not in (G_INS, G_RETR)
                         and not key.startswith("ovseg_sam2:"),
            "limited": key in grid.limited,
            "nClasses": grid.n_classes.get(key),
            "headline": bool(meta and meta.headline),
            "defaultOn": bool(meta and meta.default_on),
        })

    # Only metrics that some cell actually carries. A disabled source (e.g.
    # report.retrieval_root=null) otherwise leaves its metrics in the picker as
    # dead entries that select nothing.
    _present = {mk for per_ds in grid.cells.values() for cell in per_ds.values() for mk in cell}
    metrics = [{"key": k, "label": m.label, "short": m.short, "higherBetter": m.higher_better,
                "neutral": m.neutral, "fmt": m.fmt, "defaultOn": m.default_on,
                "group": m.group, "scope": m.scope}
               for k, m in METRIC_META.items() if k in _present]

    # Which (dataset, metric) pairs actually hold a number. Precomputed here so
    # the picker can SHOW coverage live instead of the reader having to remember
    # which metrics exist on which dataset.
    coverage = {
        d["key"]: sorted(
            m["key"] for m in metrics
            if any(m["key"] in grid.cells.get(mo["key"], {}).get(d["key"], {}) for mo in models)
        )
        for d in datasets
    }

    # Views resolved against what was actually harvested (see DATASET_VIEWS).
    present_ds = {d["key"] for d in datasets}
    ds_views = []
    for v in DATASET_VIEWS:
        keys, missing = resolve_dataset_view(v, present_ds)
        if missing:
            logger.info("dataset view %r: %d of %d columns absent from the results "
                        "tree (%s)", v.id, len(missing), len(keys) + len(missing),
                        ", ".join(missing))
        if not keys:
            logger.warning("dataset view %r resolves to no column — it will render "
                           "disabled", v.id)
        ds_views.append({"id": v.id, "label": v.label, "note": v.note,
                         "keys": keys, "nMissing": len(missing)})
    mo_views = []
    for v in MODEL_VIEWS:
        keys = resolve_model_view(v, models)
        if not keys:
            logger.warning("model view %r (families %s) matches no row — it will "
                           "render disabled", v.id, list(v.patterns))
        mo_views.append({"id": v.id, "label": v.label, "note": v.note, "keys": keys})

    return {"datasets": datasets, "metrics": metrics, "models": models,
            "cells": grid.cells, "coverage": coverage,
            "views": {"datasets": ds_views, "models": mo_views}}


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def _note(fid: str, placeholder: str) -> str:
    """An empty autosaved note box. ``data-ph`` drives the CSS ``:empty`` prompt —
    injected after the tag name rather than by rewriting the class attribute,
    which ``editable`` renders with a trailing space."""
    inner = editable("", fid).replace("<span ", f'<span data-ph="{esc(placeholder)}" ', 1)
    return f'<div class="note-box"><span class="note-label">Custom note</span>{inner}</div>'


#: The WiSE-FT half. Shown only when some row carries a WiSE-FT α: a table of
#: frozen backbones under different readouts has no WiSE-FT axis at all, and
#: telling its reader to "read the α column first" would send them looking for a
#: column that is not there.
_WISEFT_ALPHA_NOTE = """<p><b>Read the WiSE-FT α column first.</b> Each finetune
appears several times — the WiSE-FT sweep interpolates weights between the base
backbone (α=0, shown once as the shared <span class="mtag">base</span> row) and
the finetune (α=1). The training columns describe the α=1 endpoint; intermediate
rows are that same training partially applied, not separate runs.</p>"""

#: The MaskInversion half. Two columns headed "α" would invite exactly the wrong
#: reading — that an anchor α=2.5 row is a 2.5-weight interpolation, which is not
#: a thing — so whenever an anchor row is on screen the distinction is spelled
#: out, not left to the column headers.
_ANCHOR_ALPHA_NOTE = """<p><b>Two different things are called α.</b>
<b>WiSE-FT α</b> is a property of the <i>weights</i>: how far a checkpoint is
interpolated from its base towards the finetune. <b>anchor α</b> is a property of
the <i>readout</i>: the weight on MaskInversion's anchor regulariser
(α&nbsp;×&nbsp;(1&nbsp;−&nbsp;cos(LET,&nbsp;global))), swept 1 / 2.5 / 5 / 10
against the α=0 rung that leaves it off. They are independent — a row can carry
both, and neither is comparable to the other. A &ldquo;&mdash;&rdquo; under
<b>anchor α</b> means the row is not a MaskInversion readout, so the knob does
not exist for it; that is not the same as it being zero.</p>"""


def _alpha_callout(payload: dict) -> str:
    """How to read whichever α columns this build actually has.

    Each half is independent: a frozen-backbone table has anchor rows but no
    WiSE-FT sweep, a finetune table the reverse, and the AAAI build has both.
    Emitting a callout for an absent column is what this guards against.
    """
    parts = []
    if any(m.get("alpha") is not None for m in payload["models"]):
        parts.append(_WISEFT_ALPHA_NOTE)
    if any(m.get("anchorAlpha") is not None for m in payload["models"]):
        parts.append(_ANCHOR_ALPHA_NOTE)
    if not parts:
        return ""
    return f"""<div class="callout">{"".join(parts)}</div>

"""


def _early_stop_callout(payload: dict) -> str:
    """Explain the † on rows whose training was stopped early, or "" if none show.

    Generated from `ModelMeta.early_stop`, the same field that puts the dagger on
    the label, so the marker and its explanation cannot disagree — and the box
    disappears by itself once those checkpoints are replaced by converged ones.
    Rows are deduplicated by META key: a checkpoint's crop / WiSE-FT rows all
    carry the dagger, but the caveat names each checkpoint once.
    """
    seen: dict[str, tuple[str, str]] = {}
    for m in payload["models"]:
        if not m.get("earlyStop"):
            continue
        seen.setdefault(_meta_key(m["key"]), (m["label"].split("  WiSE-FT")[0],
                                              m["earlyStop"]))
    if not seen:
        return ""
    items = "".join(f"<li><code>{esc(lbl)}</code> — {esc(why)}</li>"
                    for lbl, why in sorted(seen.values()))
    return f"""<div class="callout"><p><b>† {len(seen)} checkpoint(s) here are NOT
converged.</b> Training was stopped by hand partway through, so these rows are a
snapshot of a run in progress, not a finished model — reading them head-to-head
against the converged rows understates them by an unknown amount, and that gap is
not a property of the method. The dagger marks every row of such a checkpoint
(including its crop and WiSE-FT rows).</p>
<ul>{items}</ul>
<p>The best checkpoint of a stopped run is still selected on the same
<code>val/dev/mean</code> probe as every other row, so the comparison is
well-defined — just not a comparison of equals.</p></div>

"""


def _crop_coverage_callout(payload: dict) -> str:
    """What the crop rows actually cover — counted from the payload, not asserted.

    An earlier hand-written version of this callout claimed no CLIP crop numbers
    existed; they do now (the shard landed), which is exactly why the counts are
    read off the grid here instead of being written down.
    """
    rows = [m for m in payload["models"] if m.get("readout") == "crop"]
    if not rows:
        return ""
    n_ds = len(payload["datasets"])
    per_fam: dict[str, list[int]] = {}
    for m in rows:
        per_fam.setdefault(m["family"], []).append(len(payload["cells"].get(m["key"], {})))
    bits = "; ".join(
        f"<b>{esc(fam)}</b> — {len(v)} row{'s' if len(v) > 1 else ''}, "
        f"{min(v)}{'' if min(v) == max(v) else f'–{max(v)}'} of {n_ds} columns filled"
        for fam, v in sorted(per_fam.items()))
    n_obj = sum(1 for m in rows if "objectnet" in payload["cells"].get(m["key"], {}))
    obj = ("" if n_obj == len(rows) or "objectnet" not in {d["key"] for d in payload["datasets"]}
           else f" ObjectNet crop is blank on {len(rows) - n_obj} of the {len(rows)} crop "
                "rows: it is the heaviest shard in the suite and was OOM-killed at ~89 GB "
                "wherever it was attempted.")
    return f"""<div class="callout"><p><b>The crop rows are unevenly populated.</b> Crop is
the honest reference for a region readout, but it was run shard by shard, so its
coverage differs per row: {bits}.{obj} A blank crop cell is a shard that was not
run or was OOM-killed, never a zero — check the row's own coverage before reading
a crop comparison as a result.</p></div>

"""


def _provenance_gap_callout(payload: dict) -> str:
    """Which shown rows recorded no git commit. Named rows only, gated on presence."""
    gaps = {"base_CLIP-L-336": "base_CLIP-L-336", "base_DINOv3txt-L": "base_DINOv3txt-L"}
    shown = {_meta_key(m["key"]) for m in payload["models"]}
    named = [v for k, v in gaps.items() if k in shown]
    if not named:
        return ""
    codes = " and ".join(f"<code>{esc(n)}</code>" for n in named)
    verb = "records" if len(named) == 1 else "record"
    fams = "family" if len(named) == 1 else "families"
    return f"""<div class="callout"><p><b>Provenance gap on {len(named)} eval row
{fams}.</b> <code>base_SigLIP2-L</code> records its git commit in
<code>predictions_meta.json</code>; {codes} {verb} <code>null</code>. Those runs
needed a commit that is not in this repository's history, so they came from a
checkout whose state was not captured — the numbers are usable, but not exactly
reproducible from this repository.</p></div>

"""


def _maskinversion_callout(payload: dict) -> str:
    """Protocol note for the MaskInversion rows, or "" when none are in the table.

    The hyperparameters are NOT written here: they are carried in each row's own
    readout label, which the export builds from the results json, so this text
    cannot drift from the run. Everything below is context that no results file
    records — an A/B and a published number — and is therefore prose.

    The external calibration is CLIP-only (the paper's number is a CLIP-L/14
    one), so it is emitted only when a CLIP MaskInversion row is on show; the
    SigLIP2 ladder gets the protocol paragraph without a comparison it cannot
    support.
    """
    rows = [m for m in payload["models"]
            if str(m.get("readout", "")).startswith("MaskInversion")]
    if not rows:
        return ""
    # The calibration needs the row that actually scored COCO: the anchor-α sweep
    # shards did not, and picking the first CLIP row blindly printed "the CLIP row
    # … scores not measured here" next to a published number.
    clips = [m for m in rows if _meta_key(m["key"]) == "base_CLIP-L-336"]
    clip = next((m for m in clips
                 if payload["cells"].get(m["key"], {}).get("coco_instances", {}).get("top1")
                 is not None), None) or (clips[0] if clips else None)
    row = clip or rows[0]
    stem = _meta_key(row["key"])
    label = next((m["label"] for m in payload["models"] if m["key"] == stem), stem)
    plural = ("" if len(rows) == 1 else
              f" {len(rows)} such rows are shown — the variants differ only in the "
              "optimisation recipe named in the readout label, never in the weights.")
    calib = ""
    if clip is not None:
        # Read the COCO cell back out of the grid rather than restating it, so the
        # comparison against the published number cannot go stale.
        coco = payload["cells"].get(clip["key"], {}).get("coco_instances", {}).get("top1")
        ours = "not measured here" if coco is None else f"{100 * coco:.2f}"
        calib = (" For external calibration the paper's published COCO Acc@1 at "
                 f"CLIP-L/14 is <b>56.0</b>; the CLIP row <code>{esc(clip['readout'])}"
                 f"</code> scores {ours}, but at @336 rather than their @224 backbone, "
                 "so it is a consistency check, not a reproduction.")
    return f"""<div class="callout"><p><b>MaskInversion is a readout, not a
model.</b> <code>{esc(row["readout"])}</code> runs on the <em>same frozen</em>
<code>{esc(stem)}</code> checkpoint as the {esc(label)} base row — MaskInversion
(<a href="https://arxiv.org/abs/2407.20034">arXiv:2407.20034</a>) optimises a
localized embedding per region at test time against the region mask; no weights
change and nothing is pooled. It costs ~10× a crop forward pass
(~120–250 ms/region vs ~12 ms).{plural} The exact settings are in each row label and
come from the run: <b>lr 0.1 is MaskInversion's official class default</b> (their
example script overrides it to 0.5) — an A/B on 300 fixed COCO images measured
lr 0.5 at 0.3531 vs 0.5748 top-1, i.e. ~20 points worse, and image_size 336 at
0.5470, ~2.8 points worse than 448 (~3.3 points on all of COCO val2017).{calib}
ImageNet-S was measured for these rows and is deliberately <em>absent</em> from the
<code>IN-S919</code> columns: those come from a different runner and prompt
template, so the cells are not comparable.</p></div>

"""


def render_html(payload: dict, *, provenance: list[str], generated: str,
                title: str, heading: str, notes_key: str, narrative: str | None) -> str:
    css = (_ASSETS / "unified_table.css").read_text()
    js = (_ASSETS / "unified_table.js").read_text()
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    n_cells = sum(len(mm) for m in payload["cells"].values() for mm in m.values())
    prov = "\n".join(f"<li>{p}</li>" for p in provenance)
    # Every report variant is served from the same origin, so a shared key would
    # show one table's typed notes inside another's.
    narrative_html = ("" if not narrative else
                      f" Narrative version:\n<code>{esc(narrative)}</code>.")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{css}</style></head><body>

<div class="wrap">
<h1>{editable(heading, "title")}</h1>
<p class="sub">Generated {esc(generated)} · {len(payload['models'])} models ×
{len(payload['datasets'])} dataset columns · {n_cells:,} values read from per-run
results files.</p>

<p>Rows are models; columns are dataset × metric. The description columns —
backbone, what was trained, trainable parameters, training data — sit on the left
and stay frozen while you scroll sideways. Everything is client-side: hide
datasets or models, sort by any column, switch to Δ-vs-base, and copy the visible
view out as CSV or LaTeX. The URL tracks the current view, so a link reproduces
exactly the table you are looking at.</p>

<p>To drop a single row, click the <b>×</b> next to its model name. It is the quick
way to prune a comparison down to the rows you want side by side, and it changes
the numbers you are shown: the heatmap, "mark best" and rank mode are all scaled
over the <i>visible</i> rows, so they re-scale as soon as one goes. The row count
under the table says how many are hidden and carries a <b>show all</b> link;
since the × writes to the same row set as the <b>Models (rows)</b> picker, a
single row can also be brought back by re-ticking its chip there. To drop the
crop baseline wholesale instead, untick <b>crops</b> next to the α-steps box —
that one is a display filter, so the rows come back by re-ticking it rather than
from <b>show all</b>. <b>α steps</b> works the same way and clears the sweep rungs
of <i>both</i> α ladders at once: the WiSE-FT steps (keeping base and α=1) and the
MaskInversion anchor sweep (keeping anchor α=0, the rung with the anchor off).</p>

<p>The <b>▴</b> and <b>▾</b> beside each model name reorder rows by hand: a row
swaps with its visible neighbour, so putting any two rows next to each other in
whatever order you want is a click or two. Ordering by hand pins a manual order
(it also drops the family separators, which only mean something while rows are
grouped by family) and takes over from any column sort — a live sort would
otherwise pull the row straight back. <b>reset order</b> under the table returns
to the generated ordering, and the manual order rides along in the URL, so a
link reproduces the row order you arranged.</p>

<p>The two top rows of buttons are the quick way in: <b>Datasets</b> picks a
column set, <b>Models</b> picks a row set, and they are independent — the table is
the product of the two, so "the fine-grained columns for just the CLIP family" is
two clicks. A greyed-out button is a view whose runs are not in this build.</p>

{_alpha_callout(payload)}{_note("note-intro", "Your reading of the table…")}
</div>

<div class="panel">
  <div class="row">
    <span class="hint" title="Column set. Independent of the model view below — the
table is the product of the two.">Datasets:</span>
    <span class="views" id="view-ds"></span>
  </div>
  <div class="row">
    <span class="hint" title="Row set. Independent of the dataset view above.">Models:</span>
    <span class="views" id="view-mo"></span>
    <label class="inline" title="On (default): every rung of both α sweeps is shown.
Off: hide the intermediate rungs of BOTH — the WiSE-FT steps (α=0.25 / 0.5 / 0.75),
keeping the base and the α=1 endpoint, and the MaskInversion anchor sweep
(anchor α=1 / 2.5 / 5 / 10), keeping the anchor α=0 rung it is measured against.
Applies to every row, not just to a model view."><input type="checkbox" id="asteps"> α steps</label>
    <label class="inline" title="On (default): the crop-baseline rows are shown.
Off: hide every crop row at once — the same regions cut to pixels and encoded whole
— to read a table of pooled / MaskInversion / alpha readouts on its own. The heatmap,
mark-best and rank all re-scale over what is left."><input type="checkbox" id="crops"> crops</label>
    <label class="inline" title="On (default): the MaskInversion readout rows are shown —
every rung of the ladder and the anchor sweep. Off: hide them all at once to read the
table without the test-time-optimisation family. MAP key-bias pooling keeps its own row
(a different optimisation, deliberately not in this family)."><input type="checkbox" id="maskinv"> MaskInversion</label>
    <label class="inline" title="On (default): the TextRegion readout rows are shown —
the faithful recipe (multi-res + global-patch filter) and the stripped native-res rung.
Off: hide both."><input type="checkbox" id="textregion"> TextRegion</label>
  </div>
  <div class="row">
    <span class="hint">Preset (sets every axis at once):</span>
    <button data-preset="headline">Headline</button>
    <button data-preset="sweep">Full α sweep</button>
    <button data-preset="saco">SACo · all annotators</button>
    <button data-preset="gains">Gains vs base</button>
    <button data-preset="all">Everything</button>
    <button id="reset">Reset</button>
  </div>
  <div class="row">
    <label class="inline">Filter rows
      <input type="text" id="q" placeholder="lora, clip, cc3m, head…"></label>
    <span class="seg">
      <button data-mode="abs">absolute</button>
      <button data-mode="delta">Δ vs base</button>
      <button data-mode="rank">rank</button>
    </span>
    <button id="t-heat">heatmap</button>
    <button id="t-best">mark best</button>
    <label class="inline">decimals
      <input type="number" id="dec" min="0" max="4" step="1" style="width:3.5rem"></label>
    <button id="csv">copy CSV</button>
    <button id="tex">copy LaTeX</button>
    <button id="dl">download CSV</button>
  </div>
  <details class="picker"><summary>Datasets (columns)</summary>
    <div class="picker-body" id="pick-ds"></div></details>
  <details class="picker"><summary>Metrics</summary>
    <div class="picker-body" id="pick-me"></div></details>
  <details class="picker"><summary>Models (rows)</summary>
    <div class="picker-body" id="pick-mo"></div></details>
  <details class="picker"><summary>Description columns</summary>
    <div class="picker-body" id="pick-meta"></div></details>
</div>

<div class="status" id="status"></div>
<div class="tablewrap"><table class="grid" id="tbl"></table></div>
<div class="status">
  <span class="legend" id="legend"></span>
  <span>&mdash; = not run, still running, or lost to an OOM-killed shard</span>
</div>

<div class="wrap">
<h2>How to read it</h2>
<dl>
  <dt><b>Dataset views</b></dt>
  <dd><b>Basic reasoning</b> is coarse-vocabulary region recognition — COCO,
  COCO-Stuff/Object, LVIS, ReImageNet-hard, VG, ImageNet-A, ObjectNet, the SACo
  mean and ImageNet-S919: does the region embedding name the right common object.
  <b>Fine-grained reasoning</b> is language-conditioned discrimination — RefCOCO /
  RefCOCO+ / RefCOCOg, PhraseCut and FG-OVD: which region the expression means, or
  which caption the region takes against attribute-substituted hard negatives.
  The remaining buttons break one aggregated family back into its parts —
  <b>every domain plus the aggregate</b>, so the spread behind a mean is visible
  next to it (SACo's six domains + mean, FG-OVD's eight tracks + macro, the RefExp
  splits, both LVIS geometries, every ImageNet-S conditioning). RefExp has no mean
  column on purpose: those are splits of one benchmark with different
  candidate-set sizes, and averaging them is not a defined quantity.</dd>
  <dt><b>Model views</b></dt>
  <dd>One backbone family per button, with everything built on it — every readout
  of the frozen base and every finetune of it. <b>α steps</b> off (the default)
  keeps the base rows and the α=1 endpoints, which is the comparison these views
  are for; tick it to bring the intermediate WiSE-FT steps back. The views set
  rows only, so whichever dataset view is active stays active.</dd>
  <dt><b>Δ vs base</b></dt>
  <dd>Each cell minus the same cell on that model's <em>own</em> base backbone, so
  a SigLIP2 finetune is scored against SigLIP2 and a CLIP finetune against CLIP.
  Blue = better than base, red = worse; lower-is-better metrics are flipped so
  blue always means "good".</dd>
  <dt><b>rank</b></dt>
  <dd>Rank within the column among the rows currently visible — hide the models
  you are not comparing and the ranks follow.</dd>
  <dt><b>micro vs macro</b></dt>
  <dd><code>top1</code> is per region, so frequent classes dominate;
  <code>top1 macro</code> is the per-class mean, and on COCO/ReImageNet it sits up
  to 29 points above micro. Macro exists only for closed-vocabulary sets — SACo
  and VG score against per-image phrase sets, where a per-class mean is not a
  meaningful quantity.</dd>
  <dt><b>top1 − macro</b></dt>
  <dd>The signed gap between the two, computed in the report on every cell that
  has both. <b>Negative</b> means the model is better on rare classes than on
  frequent ones; <b>positive</b> means the reverse; the magnitude is how unevenly
  accuracy is spread over classes, independent of how high it is. It is a
  <b>diagnostic with no better direction</b>, so unlike every other column it is
  left unpainted by the heat map, and rank mode orders it by |gap| — smallest
  spread first. Blank wherever macro is missing: on the open-vocabulary sets it
  does not exist, and on a closed-vocabulary cell it means
  <code>recompute_macro.py</code> has not covered that row.</dd>
  <dt><b>crop-readout columns</b></dt>
  <dd>The honest reference for a pooling finetune: the region cut out of the
  pixels and run through the ordinary global encode, i.e. what an untuned backbone
  can do with no region-aware readout.</dd>
  <dt><b>SACo annotators a / b / c / union</b></dt>
  <dd><b>Protocol A</b> (columns <code>a</code>, <code>b</code>, <code>c</code>) loads
  <em>one</em> annotator per split. Running the three separately and averaging uses
  all three, but double-counts a region two annotators masked and penalises a label
  one annotator marked absent while another marked it present.
  <b>Protocol B</b> (the <code>union</code> columns) merges the three per image:
  <b>positives</b> are the union of every annotator's masks for a present phrase,
  with near-duplicate masks of the <em>same</em> phrase deduped at IoU ≥ 0.9 (mask
  IoU when both masks exist, else box IoU; annotators are visited a→b→c so the
  earliest annotator's mask is the one kept — deterministic). <b>Hard negatives are
  consensus</b>: a phrase is a distractor only if <em>no</em> annotator found it, so
  cross-annotator label ambiguity never counts against a model. Union columns
  therefore hold roughly twice the regions of a single annotator and are
  <em>not</em> comparable cell-for-cell with a protocol-A column — compare union
  against union.
  <span class="hint">Loader: <code>datasets/saco_gold/instances.py</code>
  (<code>_load_saco_gold_union</code>); driver flag
  <code>SACO_ANNOTATORS=union</code>.</span></dd>
  <dt><b>SACo mean</b></dt>
  <dd>The single SACo number: the <b>unweighted mean over the six held-out
  domains</b> within one annotator protocol, so <code>fg_food</code> counts as much
  as <code>sa1b</code> and the column is not carried by whichever domain has the
  most regions. It is <b>all-or-nothing</b> — a row is blank unless every one of
  the six domains has that metric, so a still-running or OOM-killed shard leaves
  a gap rather than a mean that quietly covers fewer domains than the row above it.
  Computed in the report, not by the eval driver. <code>metaclip</code> is
  <b>not</b> in the mean and has no column of its own: it is the
  checkpoint-selection domain, so the whole SACo block here is held-out.</dd>
  <dt><b>how much of each set was scored</b></dt>
  <dd>Every column is the <b>full split — no subsampling</b> (<code>limit=0</code>
  on all runs). Hover a dataset header for its exact image / region / class counts.
  COCO is all of val2017: 4,952 images and 36,781 regions, the complete instance
  set (the 48 images short of 5,000 are those with no instance annotations).
  ImageNet-A is all 7,500 images. The one deliberately-sized set is Visual Genome,
  a 5,000-image test shard built disjoint from the dev shard.</dd>
</dl>

<h2>Caveats that change what a column means</h2>

<div class="callout"><p><b>Not every column is a fair comparison.</b> SACo
<code>metaclip</code> is the checkpoint-selection domain — its gain is the metric
the model was selected to maximise, so it is <b>excluded from this table</b>
(no column, and outside the SACo mean); its results are still on disk under the
results root, they are just not evidence. On ImageNet-A and ObjectNet
there is no GT box, so SAM3 is text-prompted with the label and misses fall back
to the whole image; <code>top1 loc</code> is the clean number there.</p></div>

{_early_stop_callout(payload)}{_maskinversion_callout(payload)}{_crop_coverage_callout(payload)}{_provenance_gap_callout(payload)}{_note("note-caveats", "Caveats that matter for your reading…")}

<h2>Provenance</h2>
<ul>{prov}</ul>

<footer>Generated by <code>scripts/report_gen/paper_eval_unified_report.py</code>
from per-run results files; macro columns from
<code>scripts/eval/recompute_macro.py</code>.{narrative_html}
Notes you type are saved in this browser only.</footer>
</div>

<script>const DATA = {data};</script>
<script>{js}</script>
<script>
  const KEY = '{esc(notes_key)}';
  const store = JSON.parse(localStorage.getItem(KEY) || '{{}}');
  for (const el of document.querySelectorAll('.edit')) {{
    const k = el.dataset.k;
    if (store[k] !== undefined) el.innerHTML = store[k];
    el.addEventListener('input', () => {{
      store[k] = el.innerHTML;
      localStorage.setItem(KEY, JSON.stringify(store));
    }});
  }}
</script>
</body></html>
"""


# --------------------------------------------------------------------------- #
@hydra.main(version_base=None, config_path="../../conf",
            config_name="report_gen/paper_eval_unified_report")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_format = str(cfg.report.format)
    if output_format not in {"tsv", "html"}:
        raise ValueError(f"report.format must be tsv or html, got {output_format!r}")
    if output_format == "html":
        setup(cfg, _PROJECT_ROOT)
    else:
        update_path_config(cfg, _PROJECT_ROOT)
    out_base, report_base = get_base_path(cfg, _PROJECT_ROOT), get_report_path(cfg, _PROJECT_ROOT)

    def _resolve(value, base: Path) -> Path:
        p = Path(str(value))
        return p if p.is_absolute() else base / p

    grid, provenance = Grid(), []

    results_root = _resolve(cfg.report.results_root, out_base)
    if results_root.is_dir():
        n = harvest_region(results_root, grid)
        provenance.append(f"Region grid ({n} runs): <code>{esc(str(results_root))}</code>")
        logger.info("region grid: %d results.json", n)
    else:
        logger.info("no region grid at %s", results_root)

    # Additional region trees, same layout and same contract as results_root.
    # The SEAR checkpoint runs write their own tree (`aaai_eval_region`, separate
    # from the baselines' `paper_eval_region`), and folding it
    # in here is what puts those rows in the same table as the columns they are
    # meant to be compared against. Missing is FATAL, unlike the optional sources
    # below: naming a tree that is not there means the rows you asked for would be
    # silently absent from a table that still renders.
    for extra in (cfg.report.get("extra_results_roots") or []):
        root = _resolve(extra, out_base)
        if not root.is_dir():
            raise SystemExit(
                f"report.extra_results_roots names a missing tree: {root}\n"
                "Remove it, or point it at the sweep's results root.")
        n = harvest_region(root, grid)
        provenance.append(f"Region grid, additional tree ({n} runs): "
                          f"<code>{esc(str(root))}</code>")
        logger.info("extra region grid %s: %d results.json", root, n)

    crop_root = _resolve(cfg.report.crop_root, out_base) if cfg.report.crop_root else None
    if crop_root and crop_root.is_dir():
        n = harvest_region(crop_root, grid, readout="crop")
        provenance.append(f"Crop-readout baseline ({n} runs): <code>{esc(str(crop_root))}</code>")
        logger.info("crop baseline: %d results.json", n)
    elif crop_root:
        logger.warning("no crop tree at %s — crop columns absent", crop_root)

    # Additional crop trees, same contract as crop_root. `extra_results_roots`
    # cannot serve this: it harvests with DEFAULT_READOUT, so a crop tree folded
    # in there would land on — and, being harvested later, silently overwrite —
    # the POOLING row of the same model. A crop sweep that is not the paper's own
    # needs its own tree for the reason crop_root's comment gives (the results
    # path is per (tag, dataset, model), so `aaai_s2_clip_large_hn` would collide
    # with the pooling run's directory), and therefore its own key here. The AAAI
    # checkpoints' crop region grid writes to `aaai_eval_crop`, matching how their
    # pooling grid writes to `aaai_eval_region` rather than the paper tree.
    # Missing is FATAL, exactly as for extra_results_roots: naming a tree that is
    # not there means the rows you asked for are silently absent from a table that
    # still renders.
    for extra in (cfg.report.get("extra_crop_roots") or []):
        root = _resolve(extra, out_base)
        if not root.is_dir():
            raise SystemExit(
                f"report.extra_crop_roots names a missing tree: {root}\n"
                "Remove it, or point it at the crop sweep's results root.")
        n = harvest_region(root, grid, readout="crop")
        provenance.append(f"Crop readout, additional tree ({n} runs): "
                          f"<code>{esc(str(root))}</code>")
        logger.info("extra crop tree %s: %d results.json", root, n)

    # Same contract as crop_root, and for the same reason it needs its own key
    # rather than a slot in `extra_results_roots`: a results.json records no
    # readout, so the harvest has to be TOLD what tree it is reading. Folded in as
    # an extra root it would take DEFAULT_READOUT and its cells would land on —
    # and, being harvested later, be silently discarded against — the pooling row
    # of the same model.
    vp_root = (_resolve(cfg.report.value_pool_root, out_base)
               if cfg.report.get("value_pool_root") else None)
    if vp_root and vp_root.is_dir():
        n = harvest_region(vp_root, grid, readout=VALUE_POOL_READOUT)
        provenance.append(f"MaskCLIP value-pooling readout ({n} runs): "
                          f"<code>{esc(str(vp_root))}</code>")
        logger.info("value-pool readout: %d results.json", n)
    elif vp_root:
        logger.warning("no value-pool tree at %s — those columns absent", vp_root)

    # A file, a GLOB, or a LIST of either. An ImageNet-S grid may be run as one
    # shard per model family, each writing its own metrics.json. Results are keyed
    # by (variant, model), so the shards are unioned here. A glob matching nothing warns; a plain path that does not exist
    # warns. Both are data gaps, not config bugs: a shard may still be running.
    ins_spec = cfg.report.imagenet_s_json
    ins_items = ([] if not ins_spec else
                 [str(x) for x in ins_spec] if isinstance(ins_spec, (list, ListConfig))
                 else [str(ins_spec)])
    n_ins, ins_srcs = 0, []
    for item in ins_items:
        if any(c in item for c in "*?["):
            # An ABSOLUTE glob (another user's report dir, e.g. when the CLIP-L
            # and DINOv3.txt IN-S runs were made by different users) cannot go through
            # `report_base.glob`, which rejects a rooted pattern; the stdlib glob
            # takes it directly. Relative patterns stay anchored at report_base.
            if Path(item).is_absolute():
                shards = sorted(Path(m) for m in glob.glob(item))
            else:
                shards = sorted(report_base.glob(item))
            if not shards:
                logger.warning("no ImageNet-S shard matches %s — those columns absent",
                               item if Path(item).is_absolute() else report_base / item)
                continue
            n_ins += sum(harvest_imagenet_s(p, grid) for p in shards)
            ins_srcs.append(f"{esc(item)} ({len(shards)} shard(s))")
        else:
            path = _resolve(item, report_base)
            if not path.is_file():
                logger.warning("no ImageNet-S metrics at %s — those columns absent", path)
                continue
            n_ins += harvest_imagenet_s(path, grid)
            ins_srcs.append(esc(str(path)))
    if ins_srcs:
        provenance.append(f"ImageNet-S919 ({n_ins} model-variant cells): "
                          f"<code>{'</code>, <code>'.join(ins_srcs)}</code>")
        logger.info("imagenet-s: %d cells from %d source(s)", n_ins, len(ins_srcs))

    retr = _resolve(cfg.report.retrieval_root, out_base) if cfg.report.retrieval_root else None
    if retr and retr.is_dir():
        n = harvest_retrieval(retr, grid)
        provenance.append(f"COCO retrieval ({n} runs): <code>{esc(str(retr))}</code>")
        logger.info("retrieval: %d results.json", n)
    elif retr:
        logger.warning("no retrieval tree at %s — those columns absent", retr)

    bench_inc = [str(g) for g in cfg.report.bench_include]
    bench_exc = [str(g) for g in cfg.report.bench_exclude]
    bench_sec = [str(g) for g in cfg.report.bench_secondary]
    # The primary bench tree, then any additional ones. A per-user AAAI eval
    # writes its bench dirs into THAT user's report dir (e.g. the CLIP-L and
    # DINOv3.txt ablations may have run under different users), so those rows
    # can live outside the current user's tree. Absolute paths pass through
    # `_resolve` unchanged; a missing extra root is FATAL, for the same reason
    # `extra_results_roots` is — a silently absent set of rows in a table that
    # still renders is the worse failure.
    #
    # CRUCIAL: an extra root is another user's WHOLE report dir, which holds their
    # own reruns of the shared paper benchmarks (their `refexp_clipl_*`,
    # `lvis_maskinv_*`, … each carrying a `base_CLIP-L-336` / `base_SigLIP2-L`
    # reference column). Harvested under the primary `bench_include`, those base
    # columns would land on THIS table's base rows and, being last, overwrite the
    # canonical cells this checkout produced with a different user's protocol.
    # So the extra roots are scoped to the CLIP/DINO checkpoint shards ONLY —
    # `aaai_*clip_large*` / `aaai_*dino_large*`, whose columns are their own
    # checkpoints alone (no base reference), disjoint from every existing row.
    # `aaai_*` on its own would be too broad: those users also carry
    # `aaai_*base_siglip2_b*` reference shards that would land on — and, being
    # last, overwrite — this checkout's own base_SigLIP2-B cells. The primary
    # root keeps the full include (it needs refexp_*/lvis_*/… for this checkout's
    # own paper shards).
    bench_roots: list[tuple[Path, list[str]]] = [
        ((_resolve(cfg.report.bench_root, report_base)
          if cfg.report.bench_root else report_base), bench_inc)]
    # Overridable, because which of another user's shards are SAFE to pull in is
    # a property of what THIS table already holds, not a constant: a glob is
    # admissible exactly when its columns are disjoint from this checkout's rows.
    # The default stays the CLIP/DINO pair the comment above justifies.
    _EXTRA_BENCH_INCLUDE = [
        str(g) for g in (cfg.report.get("extra_bench_include")
                         or ["aaai_*clip_large*", "aaai_*dino_large*"])
    ]
    for extra in (cfg.report.get("extra_bench_roots") or []):
        r = _resolve(extra, report_base)
        if not r.is_dir():
            raise SystemExit(
                f"report.extra_bench_roots names a missing tree: {r}\n"
                "Remove it, or point it at the other user's report dir.")
        bench_roots.append((r, _EXTRA_BENCH_INCLUDE))
    if bench_inc:
        tot_runs = tot_cells = 0
        for br, inc in bench_roots:
            if not br.is_dir():
                logger.warning("no bench tree at %s — refexp/LVIS/FG-OVD/ovseg columns "
                               "from it absent", br)
                continue
            n_runs, n_cells = harvest_region_bench(
                br, grid, include=inc, exclude=bench_exc, secondary=bench_sec)
            tot_runs += n_runs
            tot_cells += n_cells
            logger.info("region-benchmark suite %s (include=%s): %d runs, %d cells",
                        br, inc, n_runs, n_cells)
        roots_html = "</code>, <code>".join(esc(str(br)) for br, _ in bench_roots)
        provenance.append(
            f"Region-benchmark suite ({tot_runs} runs, {tot_cells} cells): discovered under "
            f"<code>{roots_html}</code> matching <code>{esc(', '.join(bench_inc))}"
            f"</code> (extra roots restricted to <code>aaai_*</code>); only the paper "
            f"readouts (MAP-head pooling + crop) are folded in — the full model × readout "
            f"matrices live in the "
            f"<a href='../region_bench/index.html'>region-bench report</a>.")

    for location in cfg.report.joint_segmentation_json:
        path = _resolve(location, out_base)
        if path.is_file():
            n = harvest_joint_segmentation(path, grid)
            provenance.append(f"SAM2 segmentation ({n} results): <code>{esc(str(path))}</code>")
            logger.info("SAM2 segmentation: %d results from %s", n, path)
        else:
            logger.info("no SAM2 segmentation metrics at %s", path)

    macro = (_resolve(cfg.report.macro_json, out_base) if cfg.report.macro_json
             else results_root / "macro_recompute.json")
    if macro.is_file():
        n = join_macro(macro, grid)
        provenance.append(
            f"Macro accuracy ({n} values): <code>{esc(str(macro))}</code>, recomputed from "
            "<code>predictions.jsonl</code> by <code>scripts/eval/recompute_macro.py</code>, "
            "which validates itself by reproducing the stored micro exactly.")
        logger.info("joined %d macro values", n)
    else:
        provenance.append("Macro accuracy: <b>absent</b> — run "
                          "<code>scripts/eval/recompute_macro.py</code> to add those columns.")
        logger.warning("no macro json at %s — macro columns will be empty", macro)

    # After the macro join: most macro values arrive from it, not from the
    # results files, so computing the gap earlier would find only a handful.
    n = add_micro_macro_gap(grid)
    if n:
        provenance.append(
            f"micro−macro gap ({n} values): computed here as <code>top1 − top1_macro</code> "
            "on every cell that carries both; cells with only one of the two are left blank.")
    logger.info("micro-macro gaps: %d values", n)

    # After the macro join, so a macro column would be averaged too if SACo ever
    # gains one.
    n = add_saco_means(grid)
    if n:
        provenance.append(
            f"SACo domain means ({n} values): computed here as the unweighted mean over the "
            f"six held-out SACo domains ({', '.join(sorted(_VALIDATION_DOMAINS))} is reserved "
            f"for checkpoint selection and excluded), per annotator protocol, and only for "
            f"rows where every domain carries that metric.")
    logger.info("saco means: %d values", n)

    if grid.skipped_metrics:
        logger.info("metrics present in the results files but not tabled: %s",
                    sorted(grid.skipped_metrics))

    if not grid.models:
        raise SystemExit(
            "No benchmark results found. Check report.results_root, report.bench_root, "
            "report.imagenet_s_json, and report.joint_segmentation_json."
        )

    # Last, so the row filter sees every readout and every derived column: a
    # filter applied mid-harvest would drop rows a later source still adds.
    inc = [str(p) for p in (cfg.report.model_include or [])]
    exc = [str(p) for p in (cfg.report.model_exclude or [])]
    dropped = filter_models(grid, include=inc, exclude=exc)
    if dropped:
        provenance.append(
            f"Row filter: {len(grid.models)} rows kept, {len(dropped)} dropped by "
            f"<code>report.model_include={esc(str(inc))}</code> / "
            f"<code>model_exclude={esc(str(exc))}</code>. Dropped: "
            f"<code>{esc(', '.join(dropped))}</code>. Nothing was deleted from the "
            "results tree — the unfiltered table is a second report over the same files.")

    if output_format == "tsv":
        print_results(grid, sys.stdout)
        return

    payload = build_payload(grid, strict_meta=bool(cfg.report.strict_meta))
    html = render_html(payload, provenance=provenance,
                       generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                       title=str(cfg.report.title), heading=str(cfg.report.heading),
                       notes_key=str(cfg.report.notes_key),
                       narrative=(str(cfg.report.narrative) if cfg.report.narrative
                                  else None))

    out = report_out_dir(cfg, str(cfg.report.out_subdir), _PROJECT_ROOT) / str(cfg.report.filename)
    out.write_text(html)
    logger.info("wrote %s (%.2f MB) — %d models x %d datasets",
                out, out.stat().st_size / 1e6, len(payload["models"]), len(payload["datasets"]))


if __name__ == "__main__":
    main()
