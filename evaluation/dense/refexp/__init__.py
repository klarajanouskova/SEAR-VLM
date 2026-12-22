"""Referring-expression benchmarks: RefCOCO / RefCOCO+ / RefCOCOg / PhraseCut.

Two protocols on referring-expression data:

- **Protocol A** (``refexp_rec``, :mod:`.rec_runner`) — zero-shot referring
  expression comprehension: select the correct box among the image's
  candidate boxes given an expression. Candidate sources: GT object boxes and
  MAttNet detection proposals (the ReCLIP-lineage convention).
- **Protocol B** (``refexp_mask_cls``, :mod:`.mask_cls_runner`) — referring
  expression classification over candidate masks (MaskInversion protocol):
  top-1/5/10 accuracy plus mIoU/oIoU of the selected mask.

Dataset parsing is self-contained (:mod:`.refer_parser`, :mod:`.phrasecut_parser`
— no dependency on the py2-era ``refer`` library); loaders in
:mod:`.samples_refexp` plug into ``evaluation.dense.samples.load_benchmark_dataset``.
"""

from evaluation.dense.refexp.mask_cls_runner import run_refexp_mask_cls_entry, task_refexp_mask_cls
from evaluation.dense.refexp.rec_runner import run_refexp_rec_entry, task_refexp_rec

__all__ = [
    "run_refexp_rec_entry",
    "run_refexp_mask_cls_entry",
    "task_refexp_rec",
    "task_refexp_mask_cls",
]
