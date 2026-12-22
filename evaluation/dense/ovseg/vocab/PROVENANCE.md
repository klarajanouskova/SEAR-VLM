# Vendored vocabulary files — provenance

Only two of TextRegion's vocabulary files are included here, `cls_coco_object.txt`
and `cls_coco_stuff.txt`. Both are copied **verbatim** from the
official TextRegion repository to avoid silent class-name divergence from the
paper's benchmark tables:

- Repo:   https://github.com/avaxiao/TextRegion
- Commit: `e392cd292ea34d7cf419789bf16df7d3590b639b` (cloned 2026-07-07)
- Path:   `configs/cls_*.txt`

Format (TextRegion `get_cls_idx`): one class per line; a line may contain
several synonym queries separated by `"; "` that all map to the same class
index (used by `cls_coco_object.txt`, whose first line is the multi-synonym
*background* class). Files: coco_stuff (171), coco_object (81 = background +
80 things).

TextRegion inherits these lists from the SCLIP / ClearCLIP / GroupViT
lineage of training-free open-vocabulary segmentation evaluations, so the
same files also match those baselines' vocabularies.

md5sums at vendor time:

```
14582307b68e7849d711e4db79dc7604  cls_coco_object.txt
2d025c4203763ced2e27ec26b7c2a700  cls_coco_stuff.txt
```
