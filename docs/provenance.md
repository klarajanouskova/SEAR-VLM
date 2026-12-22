# Checkpoint and data provenance

The paper checkpoints were trained with the training code and recipes in this repository. Each run is named after its recipe under [conf/finetune/](../conf/finetune/). Its best checkpoint is the one with the highest development-suite mean, evaluated eight times per epoch and at step 0. The table lists the selected step of each run.

Each recipe holds out 2,000 CC3M images for its in-training validation loss, so a STRAP epoch has 1,998,000 training images: 3,902 steps at 512 images per batch, 10,406 at 192, 7,804 at 256, and 2,601 at 768. Evaluations run at every eighth of an epoch, rounded to a step, and at the end of each epoch. Every selected step below lies on that grid. For example, 24,875 is the third evaluation of the seventh epoch (6 × 3,902 + 1,463) and 83,248 is the end of the eighth epoch at batch 192 (8 × 10,406).

| Paper model | Run and recipe | Selected step |
| --- | --- | --- |
| SEAR-SigLIP2 | `aaai_s1_qwen_large_hn` | 24,875 |
| SEAR-SigLIP2-LoRA | `aaai_s1_qwen_large_loraall_hn` | 83,248 |
| SEAR-CLIP | `aaai_s1_qwen_clip_hn` | 12,194 |
| SEAR-CLIP-LoRA | `aaai_s1_qwen_clip_loraall_hn` | 40,323 |
| SEAR-DINOv3 | `aaai_s1_qwen_dino_hn` | 28,777 |
| SEAR-DINOv3-LoRA | `aaai_s1_qwen_dino_loraall_hn` | 33,167 |
| SEAR-EVA-CLIP | `aaai_s1_qwen_eva02_hn` | 18,207 |
| SEAR-EVA-CLIP-LoRA | `aaai_s1_qwen_eva02_loraall_hn` | 13,169 |
| SEAR-EVA-CLIP-L (SFF-CLIP comparison) | `aaai_s1_qwen_eva02_large_hn` | 10,730 |

The grounded-concept comparison (Table 7), the hard-negative comparison (Table 23), and an unpublished single-stage base ablation use the following runs.

| Run and recipe | Selected step |
| --- | --- |
| `aaai_s1_large` | 24,404 |
| `aaai_s1_large_loraall` | 45,938 |
| `aaai_s2_large_hn`, warm-started from `aaai_s1_large` | 976 |
| `aaai_s2_large_loraall_hn`, warm-started from `aaai_s1_large_loraall` | 976 |
| `aaai_s1_base` | 22,968 |
| `aaai_s2_base_hn`, warm-started from `aaai_s1_base` | 488 |
| `aaai_s2_base_nohn`, warm-started from `aaai_s1_base` | 488 |
| `aaai_s1_qwen_base_hn` | 28,290 |
| `aaai_s1_qwen_base_nohn` | 15,120 |

All runs use seed 0. The STRAP runs (`aaai_s1_qwen_*` and the `aaai_s2_*` stage) use the frozen STRAP key indexes listed in the [STRAP guide](../strap/README.md), with their SHA-256 hashes. The grounded-concept stage-1 runs (`aaai_s1_large`, `aaai_s1_large_loraall`, `aaai_s1_base`) use their own frozen indexes, named in the [CC3M](../conf/data/cc3m_longsv_full_np.yaml) and [DataComp](../conf/data/datacomp_recapdiverse_concepts_full.yaml) configs. Those stores are not part of the STRAP release. The [converter](../scripts/preprocess/strap_from_parquet.py) rebuilds the STRAP indexes from the release and compares them with these hashes. With the same indexes, a rerun with the same recipe, data, and seed reproduces the training setup. It will not give bit-identical weights, because GPU kernels and library versions differ.

The trained weights are on Hugging Face ([collection](https://huggingface.co/collections/Klarka/sear-vlm-6b2a8f6c9041ed318e42c7a0)); each model card names its recipe and training step. [scripts/release/export_release.py](../scripts/release/export_release.py) exports them and [finetune/release.py](../finetune/release.py) loads them. The headline values in the paper come from the original evaluation runs. This repository's tests check the method, the data pipeline, and the benchmark protocols on CPU. They do not rerun the GPU benchmarks.

Not recorded: the original Qwen generation settings for STRAP, and the full set of appendix-only sweeps listed under [Not included in this release](../README.md#not-included-in-this-release).
