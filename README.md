# SEAR-VLM

**SEAR-VLM: Semantic Embedding for Any Region Learned with Structured MLLM Annotations**
Klara Janouskova\*, Zuzana Moravcikova\*, Nikita Kisel, Jiri Matas. Visual Recognition Group, CTU in Prague (\*equal contribution)

This is the **`website` branch**: the project website for the SEAR-VLM paper, a static single-page
site, no build step, in the same style as the [STRAP site](https://github.com/klarajanouskova/STRAP).
The code lives on [`main`](https://github.com/klarajanouskova/SEAR-VLM/tree/main); the two branches are
kept separate, so do not merge one into the other.

**Training data:** SEAR-VLM is trained on the **STRAP** dataset:
[project page](https://klarajanouskova.github.io/STRAP/) ·
[dataset on Hugging Face](https://huggingface.co/datasets/vrg-prague/STRAP) ·
[website repository](https://github.com/klarajanouskova/STRAP)

## Paper (coming soon)

> We introduce **SEAR-VLM**, which turns a pretrained vision–language model (VLM) into a region
> encoder by conditioning its pooling head on the query region. Each image is encoded once, after
> which the supplied boxes or masks restrict pooling attention over its cached patch tokens to
> produce embeddings in the pretrained image–text space.
>
> To supply its supervision, we introduce the **STRAP** (STructured Region Annotations single Pass)
> dataset. A single pass of an open-weight multimodal large language model (MLLM) returns a
> machine-readable record that jointly localizes and describes the objects in each image, avoiding
> multi-stage annotation pipelines. We annotate 2M web images with no human labels.
>
> When finetuning only the pooling head, **SEAR-SigLIP2** improves over the frozen SigLIP2 readout
> on five fine-grained benchmarks by 15.6 percentage points on average and by 11.8 percentage
> points on seven open-vocabulary region-recognition benchmarks. We also apply SEAR-VLM to DINOv3
> and CLIP, outperforming all evaluated CLIP-based region methods.

The preprint will be posted on arXiv soon and linked from the site once it is public.

## Method in brief

- **Encode once.** A frozen ViT maps the image to patch tokens; their keys and values are cached.
- **Condition the pooling head.** A query region (box or arbitrary mask) enters as an additive
  attention mask over those tokens. On SigLIP2 the head is the pretrained MAP head, architecturally
  unchanged.
- **One embedding per region**, in the pretrained image–text space, scored directly against the
  frozen text encoder. Each extra region costs ~0.06 ms on an A100, against 7.1 ms for crop
  re-encoding.
- **Train only the head** (12.6M parameters on SigLIP2-L) on STRAP region–text pairs; LoRA on the
  vision blocks is optional. The same recipe is applied to CLIP and DINOv3.

## Main results (SigLIP2-L/16-384, top-1)

| | PhraseCut | RefCOCO | RefCOCO+ | RefCOCOg | FG-OVD |
|---|---|---|---|---|---|
| SigLIP2 – baseline | 55.7 | 45.6 | 49.5 | 59.6 | 35.6 |
| SEAR-SigLIP2 | **73.4** | 62.0 | **60.7** | 72.6 | 55.4 |
| SEAR-SigLIP2-LoRA | 72.8 | **63.3** | 59.5 | **73.8** | **56.9** |

| | COCO | LVIS | SACo | ReIN-hard | VG-5k | Stuff-171 | Object-81 |
|---|---|---|---|---|---|---|---|
| SigLIP2 – baseline | 67.2 | 41.1 | 55.9 | 58.4 | 38.3 | 32.3 | 70.5 |
| SEAR-SigLIP2 | 77.2 | 49.7 | 59.4 | **68.7** | 57.0 | 52.1 | 82.1 |
| SEAR-SigLIP2-LoRA | **78.5** | **50.0** | **60.2** | 67.3 | **57.1** | **52.9** | **82.4** |

Region tuning loses on the dominant-object controls (ImageNet-S, ImageNet-A, ObjectNet), where the
untuned model is best. The site and the paper carry the full tables, including the comparison to
prior CLIP-based region methods.

## Structure

- `index.html`: the project page (nav, hero, abstract, method, results, STRAP, release, citation)
- `src/styles.css`: stylesheet shared with the STRAP site (fixed VRG muted palette) + SEAR-VLM-specific additions at the end
- `src/main.js`: dark-mode toggle + BibTeX copy
- `src/charts.js`: the result charts (plain SVG, no dependencies); the numbers are in the data block at the top and repeated in the collapsed tables in `index.html`
- `assets/images/`: favicon and paper figures, each in a light and a `_dark` version that the page swaps with the theme. `method_pipeline*.svg` and `strap_annotation*.svg` are vector exports of the paper's `sear_pipeline_{light,dark}.pdf` and `strap_annotation_{light,dark}.pdf` (`pdftocairo -svg`; the embedded photo is re-encoded as JPEG to keep the file small). `results_radar.png` and `ovseg_horse.png` are rendered from `teaser_spider.pdf` and `sear_ovseg_horse.pdf`; their `_dark` versions are recoloured from those (lightness inverted, hues kept; photo and segmentation panels untouched)
- `.nojekyll`: tells GitHub Pages to serve the files as-is

## Local preview

In VSCode: **Run Task** (`Cmd+Shift+P` → "Tasks: Run Task", or `Cmd+Shift+B` for the default) and pick one of the tasks in `.vscode/tasks.json`:

- **Show SEAR-VLM website (serve + open browser)**: default build task; starts the server and opens the page
- **Serve SEAR-VLM website (localhost:8000)**: server only

Stop either one by killing its terminal. Or from a terminal:

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## Before deploying: open TODOs

Search `index.html` for `TODO`:

- [x] Author list, affiliations, point-of-contact email
- [x] Paper title + abstract, method and results from the paper
- [x] Links to the STRAP project page and the STRAP dataset on Hugging Face
- [x] Venue badge (AAAI 2027)
- [ ] Paper (arXiv) links: nav, hero, release table, footer (currently disabled)
- [x] Code: nav and hero buttons, release table (they work once the repository is public)
- [ ] Model weights: release table
- [ ] Real BibTeX entry (needs the arXiv id/eprint fields)

## Deploying

GitHub Pages serves this branch at https://klarajanouskova.github.io/SEAR-VLM/ (Settings → Pages →
"Deploy from a branch" → `website`, `/ (root)`). Every push to `website` redeploys the site.

## License

The **website in this repository** (HTML, CSS, JS and the accompanying text) is released under the
MIT License (see [`LICENSE`](LICENSE)). The STRAP release is licensed separately, as stated on the
[STRAP site](https://klarajanouskova.github.io/STRAP/).
