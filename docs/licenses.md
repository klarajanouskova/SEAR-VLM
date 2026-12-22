# Licenses

## Code

The code in this repository is released under the [MIT License](../LICENSE), except [models/_alpha_clip/](../models/_alpha_clip/), which is Alpha-CLIP under Apache-2.0. See its [LICENSE](../models/_alpha_clip/LICENSE) and [NOTICE](../models/_alpha_clip/NOTICE.md).

## Model weights

The MIT License above does not cover the SEAR weights. They are finetuned versions of pretrained models, so each model is released under the license of its backbone. Every release folder contains the matching `LICENSE` and a `NOTICE`. `scripts/release/export_release.py` writes both.

| Models | Backbone | License of the weights |
| --- | --- | --- |
| SEAR-SigLIP2, SEAR-SigLIP2-LoRA | [SigLIP 2](https://huggingface.co/google/siglip2-large-patch16-384) (Google) | [Apache-2.0](../licenses/Apache-2.0.txt) |
| SEAR-CLIP, SEAR-CLIP-LoRA | [CLIP](https://github.com/openai/CLIP) (OpenAI) | [MIT](../licenses/CLIP-MIT.txt) |
| SEAR-EVA-CLIP, SEAR-EVA-CLIP-LoRA, SEAR-EVA-CLIP-L | [EVA-CLIP](https://huggingface.co/QuanSun/EVA-CLIP) (BAAI) | [MIT](../licenses/EVA-MIT.txt) |
| SEAR-DINOv3, SEAR-DINOv3-LoRA | [DINOv3 and dino.txt](https://github.com/facebookresearch/dinov3) (Meta) | [DINOv3 License](../licenses/DINOv3-LICENSE.md) |

**SEAR-DINOv3 is built with DINOv3.** The DINOv3 License applies to anyone who uses or redistributes these weights. It requires a copy of the license with every redistribution and restricts some uses. Read it before you use them.

A release holds only the finetuned tensors. The pretrained backbone is downloaded from its own source under its own terms, and access to the DINOv3 weights has to be requested from Meta.

OpenAI's CLIP repository carries the MIT License. The Hugging Face page of the CLIP-L/14@336 weights states no separate license. OpenAI's [model card](https://github.com/openai/CLIP/blob/main/model-card.md) describes the model as a research output and lists deployed use as out of scope.

## Data

The [STRAP](https://huggingface.co/datasets/vrg-prague/STRAP) annotations and the benchmark datasets are not part of this repository and keep their own licenses. See the [dataset sources](datasets.md).
