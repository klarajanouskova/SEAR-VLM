# STRAP

[prompt.txt](prompt.txt) and [schema.json](schema.json) are the full 138-line prompt and 478-line JSON schema used to annotate STRAP. They specify one structured output per image. The annotations were generated with Qwen3.6-35B-A3B using constrained JSON decoding. The original generation and serving settings are not recorded.

The [official STRAP release](https://huggingface.co/datasets/vrg-prague/STRAP) provides the annotations in Parquet and documents the image join keys. See [dataset sources](../docs/datasets.md#training-data) for the corresponding image collections. The training configs read one JSON file per image and an index of the images to use. [strap_from_parquet.py](../scripts/preprocess/strap_from_parquet.py) creates both from the release.

## Prepare the training data

The commands assume the default `data/` root and run from the repository root. The annotations take about 2 million small files, and the images need far more space.

1. Accept the conditions on the [dataset page](https://huggingface.co/datasets/vrg-prague/STRAP), log in with `hf auth login`, and download the annotations:

   ```bash
   hf download vrg-prague/STRAP --repo-type dataset --local-dir data/strap/parquet
   ```

2. CC3M: convert the annotations, then extract their images from the [CC3M WebDataset mirror](https://huggingface.co/datasets/pixparse/cc3m-wds):

   ```bash
   python scripts/preprocess/strap_from_parquet.py strap.config=cc3m
   hf download pixparse/cc3m-wds --repo-type dataset --local-dir data/cc3m-wds --include "cc3m-train-*.tar"
   python scripts/preprocess/extract_wds_annotated.py
   ```

3. DataComp: download the images from their URLs with [img2dataset](https://github.com/rom1504/img2dataset), then convert the annotations. Install img2dataset in a separate environment.

   ```bash
   img2dataset --url_list data/strap/parquet/datacomp --input_format parquet \
       --url_col url --caption_col original_caption --resize_mode no \
       --output_format files --output_folder data/recap-datacomp-1b-wds-extracted/train
   python scripts/preprocess/strap_from_parquet.py strap.config=datacomp
   ```

   The converter finds each image by its `uid`, the MD5 of caption and URL, which it computes from the `.json` file next to the image. It therefore also works with images extracted from the [Recap-DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) layout. Images that are no longer online are left out.

The converter reports whether the resulting index is identical to the one used in the paper. For DataComp this needs the original image numbering and all images, so a fresh download gives a different index.

## Layout

The inputs are under `path.data`. Paths without a trailing slash are files.

| Source | Extracted image tree | Annotation store | Index |
| --- | --- | --- | --- |
| CC3M | `cc3m-wds-extracted/` | `strap/annots/cc3m/` | `strap/indexes/cc3m_qwen_aaai_1m.frozen.txt` |
| DataComp | `recap-datacomp-1b-wds-extracted/train/<TAR5>/<MEMBER9>.jpg` | `strap/annots/datacomp/` | `strap/indexes/datacomp_qwen_aaai_1m.frozen.txt` |

The CC3M run used a seed-0 subsample of the July 18, 2026 snapshot (1,015,615 records). DataComp used the July 21, 2026 snapshot (1,061,486 records), re-binned and JSON-validated before seed-0 subsampling. Each final index has 1,000,000 keys, sorted, one per line.

```text
cca849372f04ba7bb1b8ad54332bc084f51c4521bb8e2eed3bc5815804ac9eb2  cc3m_qwen_aaai_1m.frozen.txt
f3505091f840830f3dab8e78850522f4546434e22d3d1d14a8fa168b4b54e421  datacomp_qwen_aaai_1m.frozen.txt
```

The other [preprocessing scripts](../scripts/preprocess/) were used to build the original stores. They freeze and subsample annotation keys, extract the annotated CC3M WebDataset members, and re-bin DataComp annotation JSON to the Recap-DataComp image tree. DataComp computes `TAR5 = MEMBER9 // 10000`. CC3M uses the WebDataset IDs. The independently downloaded CC3M image tree has overlapping stems for different images.

The typed parser is in [datasets/api_schema/objects_parts_structured/](../datasets/api_schema/objects_parts_structured/). The two [training input configs](../conf/data/) expose the annotation store and key index locations. Use the original snapshots and matching hashes for comparisons with the paper.
