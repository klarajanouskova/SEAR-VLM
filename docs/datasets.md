# Dataset sources

The [evaluation guide](evaluation.md) gives the paper's splits and geometry. The [path profile](../conf/path/local.yaml) sets the data root.

## Evaluation datasets

| Dataset | Files to obtain and upstream source |
| --- | --- |
| COCO | COCO 2017 train and val images and instance annotations for recognition and the COCO-based benchmarks below. RefCOCO also uses the COCO 2014 train split. [COCO downloads](https://cocodataset.org/#download) |
| COCO-Stuff-171 and COCO-Object-81 | COCO 2017 validation images, instance annotations, and the COCO-Stuff validation pixel maps. The evaluators derive both label sets from these inputs. [COCO 2017 Stuff annotations](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm#L469) · [COCO-Stuff project](https://github.com/nightrome/cocostuff) |
| LVIS | LVIS v1 validation annotations and the matching COCO 2017 images. [LVIS v1 validation annotations](https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip) |
| RefCOCO, RefCOCO+, and RefCOCOg | Cleaned REFER annotations and the corresponding COCO images. The MAttNet candidate-box variant uses the `*_dets_dict.json` files in ReCLIP's proposal archive. [REFER downloads](https://github.com/lichengunc/refer#download) · [ReCLIP](https://github.com/allenai/reclip) · [Proposal archive mirror](https://huggingface.co/datasets/CresCat01/RefCOCO-Triplets/blob/main/reclip_data.tar.gz) |
| Visual Genome and PhraseCut | Visual Genome images and annotations, plus PhraseCut val/test annotations and split metadata for the referring-mask benchmark. SEAR-VLM uses additional frozen Visual Genome evaluation and development shards listed in the [evaluation guide](evaluation.md#data). [Visual Genome downloads](https://visualgenome.org/api/v0) · [PhraseCut release](https://github.com/ChenyunWu/PhraseCutDataset) |
| FG-OVD | The eight benchmark JSONs and their matching COCO 2017 images. The mask-conditioned variant also uses PACO-LVIS annotations. [FG-OVD benchmark files](https://github.com/lorebianchi98/FG-OVD/tree/main/benchmarks) · [PACO release](https://github.com/facebookresearch/paco) |
| SA-Co/Gold | Meta's annotations and corresponding images. The paper uses six test domains and the separate MetaCLIP development domain. [Meta's download pointers](https://github.com/facebookresearch/sam3#sa-co-dataset) · [SA-Co/Gold dataset card](https://huggingface.co/datasets/facebook/SACo-Gold) |
| ImageNet-1K | ILSVRC 2012 validation images for ReImageNet and ImageNet-S919. The training-time drift check also uses the train split. [ImageNet downloads](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) |
| ReImageNet | Validation reannotations, matched to ILSVRC 2012 validation images. SEAR-VLM selects the hard subset in its evaluation config. [ReImageNet project](https://vrg.fel.cvut.cz/reimagenet) · [Annotation release](https://huggingface.co/datasets/vrg-prague/ReImageNet) |
| ImageNet-S919 | Validation masks and split metadata, matched to ILSVRC 2012 validation images. [ImageNet-S release](https://github.com/LUSSeg/ImageNet-S) |
| ImageNet-A and ObjectNet | The published test images. [ImageNet-A release](https://github.com/hendrycks/natural-adv-examples) · [ObjectNet download](https://objectnet.dev/download.html) |

## Training data

| Dataset | Files to obtain and upstream source |
| --- | --- |
| STRAP | CC3M and DataComp annotation splits. The dataset card explains how to match the annotations to images using `cc3m_wds_key` and `uid`. [Official STRAP release](https://huggingface.co/datasets/vrg-prague/STRAP) |
| CC3M | Google's original URL and caption metadata, or the hosted image shards keyed for the STRAP release. [Conceptual Captions](https://github.com/google-research-datasets/conceptual-captions) · [CC3M WebDataset mirror](https://huggingface.co/datasets/pixparse/cc3m-wds) |
| DataComp-1B | Original metadata for matching by `uid`. The paper's local image tree follows the Recap-DataComp shard layout. [DataComp-1B metadata](https://huggingface.co/datasets/mlfoundations/datacomp_1b) · [Recap-DataComp-1B release](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) |

The public STRAP release stores annotations in Parquet. The [STRAP guide](../strap/README.md#prepare-the-training-data) gives the commands that download it and convert it to the layout the training recipes read.
