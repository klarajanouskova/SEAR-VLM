# Training

Use the [local Python environment](../README.md#set-up-python) and a CUDA GPU with BF16 support. Prepare the images and annotations from the STRAP release as described in the [STRAP guide](../strap/README.md#prepare-the-training-data). Place benchmark data according to the [evaluation guide](evaluation.md) and build the Visual Genome development shard as described [there](evaluation.md#data): checkpoint selection reads it. The main runs start from the pretrained backbone, use the same two STRAP sources, and select the best checkpoint on the disjoint development suite. The paper describes the development metric in Appendix D.1 and the optimization in Appendix E.

| Paper model | Hydra recipe under `finetune/` | Images per batch |
| --- | --- | --- |
| SEAR-SigLIP2 | `aaai_s1_qwen_large_hn` | 512 |
| SEAR-SigLIP2-LoRA | `aaai_s1_qwen_large_loraall_hn` | 192 |
| SEAR-CLIP | `aaai_s1_qwen_clip_hn` | 512 |
| SEAR-DINOv3 | `aaai_s1_qwen_dino_hn` | 512 |
| SEAR-EVA-CLIP | `aaai_s1_qwen_eva02_hn` | 768 |
| SEAR-EVA-CLIP-LoRA | `aaai_s1_qwen_eva02_loraall_hn` | 512 |
| SEAR-CLIP-LoRA | `aaai_s1_qwen_clip_loraall_hn` | 192 |
| SEAR-DINOv3-LoRA | `aaai_s1_qwen_dino_loraall_hn` | 256 |
| SEAR-EVA-CLIP-L (SFF-CLIP comparison) | `aaai_s1_qwen_eva02_large_hn` | 512 |

The recipe names keep the labels of the original runs. `aaai` is the name of the checkpoint line and of the output folder. `s1_qwen` is single-stage training on STRAP from the pretrained backbone, the setting of every paper model. `s1` without `qwen` and `s2` are the two stages of the grounded-concept comparison described [below](#grounded-concept-and-base-scale-recipes). `large` and `base` are the SigLIP2 size, `loraall` adds LoRA to the vision blocks, and `hn` or `nohn` says whether hard negatives are used.

Each recipe in the table has a matching checkpoint group in [conf/eval/aaai_ckpt/](../conf/eval/aaai_ckpt/). The DINOv3 LoRA run used 256 images per batch. Appendix E gives 192 for all LoRA runs, which holds for SigLIP2 and CLIP. The EVA02-CLIP recipes are not described in the paper. They use symmetric InfoNCE, and the B/16 LoRA run adapts the last 11 of 12 blocks.

The paper ran SigLIP2 head-only training on one A100 40 GB GPU and LoRA training on one H200 140 GB GPU. The reported peak memory was 20.7 GB and 102 GB, respectively, in Table 22.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/finetune/finetune.py \
    --config-name finetune/aaai_s1_qwen_large_hn \
    run_name=aaai_s1_qwen_large_hn_local
```

Weights & Biases logging is off by default. To enable it, add `logging.enabled=true logging.entity=<your-entity>`.

On smaller GPUs, lower `data.batch_size`. If host RAM or the dataloader is limiting, lower `data.num_workers`. A lower batch size changes the contrastive in-batch negatives. Record the override with the run.

The checkpoint directory is `<path.ckpt>/finetune/aaai/<run_name>/`. Evaluation loads `best/model.safetensors` through the training recipe. For a separate rerun, use a distinct `run_name` and point evaluation to the new checkpoint. To resume that run after interruption, set `resume_from` to its `last/` directory and `resume_mode=full`. A full resume needs a checkpoint written by this code.

While a run is in progress, `last/` is written in a lean resume-only format (`trainable_state.safetensors` and `lean_checkpoint.json`, no `model.safetensors`). It stores the trainable parameters, buffers, optimizer, scheduler, RNG state, and step counters, but not the frozen pretrained trunk. A resume rebuilds the trunk from the recipe and checks it against a stored fingerprint. Resume a lean `last/` only with `resume_mode=full` or `extend`, using the same recipe, backbone, and `mixed_precision`. Evaluation and `resume_mode=weights` need a full checkpoint: `best/`, or `last/` after the final epoch. The evaluation loaders stop with an error when given a lean directory. Set `last_checkpoint_format=full` to write every `last/` in the full format.

To start from the weights of another checkpoint, such as a `best/` directory, set `resume_from` to it and use `resume_mode=weights`.

The SigLIP2 head-only run uses the in-batch SigLIP objective, AdamW at 5e-4, weight decay 0.05, 500 warmup steps, cosine decay, and eight epochs. The LoRA variant trains rank-16, alpha-32 adapters in the 24 vision blocks at 1e-4, while the pooling head keeps 5e-4. CLIP, DINOv3, and EVA02-CLIP use symmetric InfoNCE. All recipes use seed 0, up to six eligible regions per image, three text granularities, and up to two hard negatives per region. DINOv3.txt uses Facebook Research's DINOv3 Hub entry point. Its gated backbone weights must be available to the loader.

During training, the two label fields are rendered as `a photo of {label}` (`text.template: "a photo of {basic_label}"` in the recipe). The brief description is used verbatim, without a template. Appendix E of the paper gives the training template as `This is a photo of {}.`, but that is the evaluation template. The checkpoints were trained with `a photo of {label}`.

## Grounded-concept and base-scale recipes

The `aaai_s1_large*` and `aaai_s2_large*` recipes capture the grounded-concept comparison in Table 7. Place the grounded-concept annotation stores and frozen indexes under `<path.data>/grounded_concepts/cc3m/` and `<path.data>/grounded_concepts/datacomp/`. The paths are defined in the [CC3M](../conf/data/cc3m_longsv_full_np.yaml) and [DataComp](../conf/data/datacomp_recapdiverse_concepts_full.yaml) configs. The stage-2 recipes require an explicit stage-1 checkpoint for the weights-only warm start: pass `resume_from=<stage-1 run>/best`. The matched SigLIP2-B/16@384 pair `aaai_s2_base_hn` and `aaai_s2_base_nohn`, warm-started from `aaai_s1_base`, supports the development hard-negative comparison in Table 23. The single-stage base pair `aaai_s1_qwen_base_hn` and `aaai_s1_qwen_base_nohn` repeats that comparison without the grounded-concept stage. It is an additional ablation that no paper table reports. The grounded-concept annotation stores are not part of the public STRAP release. The [provenance guide](provenance.md) records the training runs behind the paper checkpoints.
