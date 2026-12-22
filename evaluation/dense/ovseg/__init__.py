"""Open-vocabulary semantic-segmentation benchmarks (COCO-Stuff / COCO-Object)
— three protocols on the shared ``evaluation.dense`` encoder surface:

- Protocol B (``seg_gtmask_retrieval``, :mod:`.retrieval`) — GT-mask class
  retrieval (MaskInversion protocol): pool each GT-masked region through the
  attention head, rank against the dataset vocabulary, top-1/5/10. The smoke
  test for Protocol A: no proposals, no pasting — embedding quality only.
- Protocol C (``patchtext_seg``, :mod:`.patchtext`) — patch-text zero-shot
  semantic segmentation (TCL convention): per-patch features vs class-name
  text embeddings, vocabulary argmax per patch, upsample, standard mIoU.
  Motivation evidence only (TIPSv2 inverse-scaling table).
- Protocol A (``ovseg_regions``, :mod:`.regions`) — open-vocab segmentation
  via region tokens: SAM2.1 automatic mask proposals → mask-conditioned
  region embedding (one backbone forward, MAP head per region) → classify vs
  vocabulary → paste onto pixels → mIoU. TextRegion's six-benchmark suite
  with our trained region head swapped in.

Benchmark GT + vocabularies: :mod:`.data` / :mod:`.vocab` (TextRegion class
lists vendored verbatim, see ``vocab/PROVENANCE.md``). Scoring:
:mod:`.miou`. This subpackage plugs into the ``evaluation.dense`` registries
(dataset key ``semseg``) — see ``docs/evaluation.md``.
"""

from evaluation.dense.ovseg.retrieval import task_seg_gtmask_retrieval
from evaluation.dense.ovseg.patchtext import task_patchtext_seg
from evaluation.dense.ovseg.regions import task_ovseg_regions

__all__ = [
    "task_seg_gtmask_retrieval",
    "task_patchtext_seg",
    "task_ovseg_regions",
]
