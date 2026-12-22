# SEAR-VLM

[Paper](https://arxiv.org/abs/2612.35003) · [Project page](https://klarajanouskova.github.io/SEAR-VLM/) · [STRAP website](https://klarajanouskova.github.io/STRAP/) · [STRAP dataset](https://huggingface.co/datasets/vrg-prague/STRAP)

Reproduction code for *SEAR-VLM: Semantic Embedding for Any Region Learned with Structured MLLM Annotations* (AAAI 2027). SEAR-VLM encodes an image once, then pools its cached patch tokens over query masks or boxes. STRAP supplies structured region–text supervision.

| Location | Contents |
| --- | --- |
| [models/](models/), [regions/](regions/), [pooling/](pooling/) | Cached patch tokens, box and mask mapping, and region readouts for SigLIP2, CLIP, DINOv3.txt, and EVA02-CLIP |
| [finetune/](finetune/), [conf/finetune/](conf/finetune/) | Head-only and LoRA training, objectives, hard negatives, checkpoint selection, and key ablation recipes |
| [strap/](strap/), [scripts/preprocess/](scripts/preprocess/), [datasets/](datasets/) | Full annotation prompt and schema, original corpus-key preprocessing, and training and evaluation loaders |
| [evaluation/](evaluation/), [conf/eval/](conf/eval/), [scripts/eval/](scripts/eval/) | Paper benchmarks, baseline readouts, SAM2 segmentation, and timing |
| [maskinversion/](maskinversion/), [textregion/](textregion/), [models/alphaclip.py](models/alphaclip.py), [models/eva02clip.py](models/eva02clip.py) | Region baselines: MaskInversion and LeGrad, TextRegion, Alpha-CLIP, and the EVA02-CLIP crop baseline. [evaluation/dense/region_embedders.py](evaluation/dense/region_embedders.py) exposes them as readouts |
| [localization/](localization/) | SAM3 and OWLv2 wrappers and the optional store of their predicted masks and boxes |
| [dense/](dense/), [attention/](attention/), [util/](util/) | Sliding-window dense features, attention restriction, and path, report, and PyTorch helpers |
| [scripts/report_gen/](scripts/report_gen/) | Print a table from saved evaluation metrics and normalize historical baseline outputs |
| [sear_vlm.py](sear_vlm.py) | Load a released model and embed boxes, masks and text |
| [docs/](docs/) | Dataset sources, training and evaluation commands, checkpoint and data provenance, and licenses |
| [tests/](tests/) | CPU tests for the method, dataset adapters, and benchmark protocols |

## Set up Python

Run these commands from the repository root on Linux. Use Python 3.12 and a virtual environment. The reference stack uses PyTorch 2.10.0, torchvision 0.25.0, Transformers 5.0.0, and Hydra 1.3.2. The example below uses the CUDA 12.8 wheel. Choose a wheel that matches your GPU and driver from the [PyTorch 2.10 installation page](https://pytorch.org/get-started/previous-versions/#v2100).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

For config checks, result summaries, or a small CPU evaluation, use the CPU wheel index `https://download.pytorch.org/whl/cpu`. For GPU evaluation, confirm the last command reports `True`. The paper training recipes use BF16.

ImageNet-S, LVIS, and the Visual Genome shard builder read WordNet through NLTK. Download it once with `python -c "import nltk; nltk.download('wordnet')"`.

### Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests run on CPU. Tests that need a benchmark dataset or a GPU skip when it is missing. A few tests download pretrained SigLIP2, SigLIP, and CLIP weights from the Hugging Face Hub. Skip those offline with `python -m pytest -q -m 'not weights'`.

## Use a SEAR model

[sear_vlm.py](sear_vlm.py) encodes an image once and then embeds any number of boxes or masks. Run it from the repository root.

```python
from PIL import Image
from sear_vlm import SEAR

model = SEAR.from_pretrained("hf://Klarka/SEAR-SigLIP2", device="cuda")  # or a local release folder
image = model.encode_image(Image.open("photo.jpg"))
regions = model.encode_boxes(image, [(40, 60, 320, 410)])  # x1, y1, x2, y2 in pixels
texts = model.encode_texts(["a photo of a dog", "a photo of a cat"])
print((regions @ texts.T).argmax(dim=-1))
```

`encode_masks` takes boolean masks of the image's size. A release holds only the finetuned tensors. The pretrained backbone is downloaded from its original source and checked against the one used in training.

The released models are on Hugging Face ([collection](https://huggingface.co/collections/Klarka/sear-vlm-6b2a8f6c9041ed318e42c7a0)). Pass any of them as `hf://Klarka/<model>`.

| Model | Backbone | Trained | License of the weights |
| --- | --- | --- | --- |
| [SEAR-SigLIP2](https://huggingface.co/Klarka/SEAR-SigLIP2) | SigLIP2-L/16, 384 px | pooling head | Apache-2.0 |
| [SEAR-SigLIP2-LoRA](https://huggingface.co/Klarka/SEAR-SigLIP2-LoRA) | SigLIP2-L/16, 384 px | pooling head + LoRA | Apache-2.0 |
| [SEAR-CLIP](https://huggingface.co/Klarka/SEAR-CLIP) | CLIP-L/14, 336 px | pooling head | MIT |
| [SEAR-CLIP-LoRA](https://huggingface.co/Klarka/SEAR-CLIP-LoRA) | CLIP-L/14, 336 px | pooling head + LoRA | MIT |
| [SEAR-DINOv3](https://huggingface.co/Klarka/SEAR-DINOv3) | DINOv3.txt-L/16 | pooling head | DINOv3 License |
| [SEAR-DINOv3-LoRA](https://huggingface.co/Klarka/SEAR-DINOv3-LoRA) | DINOv3.txt-L/16 | pooling head + LoRA | DINOv3 License |
| [SEAR-EVA-CLIP](https://huggingface.co/Klarka/SEAR-EVA-CLIP) | EVA02-CLIP-B/16, 224 px | pooling head | MIT |
| [SEAR-EVA-CLIP-LoRA](https://huggingface.co/Klarka/SEAR-EVA-CLIP-LoRA) | EVA02-CLIP-B/16, 224 px | pooling head + LoRA | MIT |
| [SEAR-EVA-CLIP-L](https://huggingface.co/Klarka/SEAR-EVA-CLIP-L) | EVA02-CLIP-L/14, 336 px | pooling head | MIT |

## Run on your hardware

The [local path profile](conf/path/local.yaml) expects inputs under `data/` and writes outputs under `outputs/`, `checkpoints/`, and `reports/`. To use another location, copy it to the Git-ignored `conf/path/site.yaml`, edit the roots, and run `export SEAR_PATH_CONFIG=conf/path/site.yaml`. Relative root values resolve against the checkout. See the [dataset sources](docs/datasets.md) and [STRAP input layout](strap/README.md).

The launchers are Python scripts with Hydra configs and can be run directly from a shell. Use `CUDA_VISIBLE_DEVICES=0` to select one NVIDIA GPU. Add `--cfg job` to inspect a launch config without loading datasets or model weights.

| Run | Entry point |
| --- | --- |
| Train a SEAR checkpoint | `python scripts/finetune/finetune.py --config-name finetune/<recipe>`. [Training commands and reference hardware](docs/training.md) |
| Evaluate a frozen backbone or checkpoint | `python scripts/eval/run.py --config-name eval/sear_region`. [COCO smoke and checkpoint examples](docs/evaluation.md#first-run) |
| Run a dense benchmark | `python scripts/eval/dense_bench.py --config-name eval/<benchmark>` for LVIS, FG-OVD, referring expressions, and ImageNet-S. [Benchmark configs](docs/evaluation.md#entry-points) |
| Score SAM2 proposal masks | `python scripts/eval/ovseg_joint.py --config-name eval/ovseg_joint_aaai_s1_qwen_large_hn`. [Segmentation inputs](docs/evaluation.md#entry-points) |
| Measure synthetic region-readout timing | `python scripts/eval/region_method_timing.py`. [Timing and full benchmark protocols](docs/evaluation.md) |

## Print benchmark results

After running evaluations, print the saved metrics as a tab-separated table.

```bash
python scripts/report_gen/paper_eval_unified_report.py --config-name report_gen/aaai_tables
```

See the [results guide](docs/evaluation.md#print-results) for input paths and the optional HTML view.

The training corpus is released separately as [STRAP](https://huggingface.co/datasets/vrg-prague/STRAP). The [provenance guide](docs/provenance.md) describes the training runs behind the paper checkpoints and the gaps that affect exact reruns.

## Not included in this release

These inputs are needed for some runs and are not part of this repository:

- The trained SEAR weights. They will be published on Hugging Face. The code that loads them is included, see [Use a SEAR model](#use-a-sear-model).
- The PixCLIP baseline. The PixCLIP repository has no license, so its code cannot be redistributed here. The paper's PixCLIP rows come from our port of its inference code, run on the authors' [checkpoint](https://huggingface.co/HudeKing/PixCLIP_B_16). The size-matched Alpha-CLIP-B/16 and CLIP-B/16 rows are included as `conf/eval/*alphaclip_b16*.yaml`.
- The STRAP training images and annotations. The [STRAP guide](strap/README.md#prepare-the-training-data) shows how to download and convert them. The DataComp images come from their original URLs, so some are no longer available.
- The Visual Genome development and test shards. Build them from the raw Visual Genome annotations with [scripts/preprocess/build_vg_val.py](scripts/preprocess/build_vg_val.py). Checkpoint selection during training reads the development shard.
- A precomputed store of SAM3 and OWLv2 predictions. The store is an optional cache. Without it, run the localizer during evaluation, see [evaluation data](docs/evaluation.md#data).

Some appendix experiments are described in the paper but have no runnable configs here:

- The driver for the WiSE-FT sweep figure. Single WiSE-FT points can still be evaluated, see [evaluation](docs/evaluation.md#entry-points).
- The GPT-5.4 versus Qwen3.6-35B-A3B annotation-quality comparison against Visual Genome.
- The annotation-source ablation over alternative annotation stores. The [training recipes](docs/training.md) for the grounded-concept versus STRAP comparison are included, but the grounded-concept annotation stores are not part of the STRAP release.
- The text-granularity ablation and the training-data scaling sweep.
- The region-size breakdown of recognition accuracy.
- The train–test overlap audit (SSCD and exact-hash matching).
- Earlier region finetunes (`rbb_*` rows) and the CLIP and DINOv3 stage-1 grounded-concept pretrains and two-stage LoRA-all runs listed in the results report, whose recipes are not released. The two-stage pool-head CLIP and DINOv3 recipes are included, but they warm-start from those unreleased stage-1 checkpoints.

## License

The code is released under the [MIT License](LICENSE), except [models/_alpha_clip/](models/_alpha_clip/), which is Alpha-CLIP under Apache-2.0.

The MIT License does not cover the model weights. Each SEAR model is released under the license of its backbone: Apache-2.0 for SEAR-SigLIP2, MIT for SEAR-CLIP and SEAR-EVA-CLIP, and the [DINOv3 License](licenses/DINOv3-LICENSE.md) for SEAR-DINOv3 (built with DINOv3). See [docs/licenses.md](docs/licenses.md).

Pretrained backbones and datasets keep the licenses of their original releases. See [dataset sources](docs/datasets.md).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{janouskova2026searvlm,
  title         = {{SEAR-VLM}: Semantic Embedding for Any Region Learned with Structured {MLLM} Annotations},
  author        = {Janouskova, Klara and Moravcikova, Zuzana and Kisel, Nikita and Matas, Jiri},
  journal       = {arXiv preprint arXiv:2612.35003},
  eprint        = {2612.35003},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  year          = {2026}
}
```

## Acknowledgements

SEAR-VLM builds on the following projects.

| Role | Projects |
| --- | --- |
| Backbones | [SigLIP and SigLIP 2](https://github.com/google-research/big_vision), [CLIP](https://github.com/openai/CLIP), [DINOv3 and dino.txt](https://github.com/facebookresearch/dinov3), [EVA02-CLIP](https://github.com/baaivision/EVA), which adapts [BEiT](https://github.com/microsoft/unilm) |
| Model loading | [Transformers](https://github.com/huggingface/transformers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [timm](https://github.com/huggingface/pytorch-image-models) |
| Region baselines | [Alpha-CLIP](https://github.com/SunzeY/AlphaCLIP) (vendored), [MaskInversion](https://github.com/WalBouss/MaskInversion) and [LeGrad](https://github.com/WalBouss/LeGrad) (reimplemented), [TextRegion](https://github.com/avaxiao/TextRegion) (reimplemented, with its class-name lists), [MaskCLIP](https://github.com/chongzhou96/MaskCLIP) (value-pooling readout) |
| Masks and boxes | [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), [OWLv2](https://github.com/google-research/scenic) |
| Training | [PEFT](https://github.com/huggingface/peft) for LoRA, [Accelerate](https://github.com/huggingface/accelerate), [Hydra](https://github.com/facebookresearch/hydra), [WiSE-FT](https://github.com/mlfoundations/wise-ft) weight interpolation |
| Evaluation | [TorchMetrics](https://github.com/Lightning-AI/torchmetrics), [COCO API](https://github.com/cocodataset/cocoapi), [REFER](https://github.com/lichengunc/refer), [PhraseCut](https://github.com/ChenyunWu/PhraseCutDataset), [FG-OVD](https://github.com/lorebianchi98/FG-OVD), [ImageNet-S](https://github.com/LUSSeg/ImageNet-S), the [ReCLIP](https://github.com/allenai/reclip) evaluation convention with [MAttNet](https://github.com/lichengunc/MAttNet) proposals |

The benchmark datasets and the training image collections are listed in [dataset sources](docs/datasets.md).

