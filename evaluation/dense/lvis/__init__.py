"""LVIS v1 zero-shot region classification (CLOC Table-2 protocol).

- :mod:`loader`  — direct LVIS JSON parsing (no ``lvis`` API package), the
  COCO image-path resolver, class-name normalization, and the vocabulary
  carrier (:class:`~evaluation.dense.lvis.loader.LvisVocabulary`).
- :mod:`metrics` — macro (per-class) top-1/top-5 accuracy with the LVIS
  rare/common/frequent decomposition and COCO-style size bands.
- :mod:`runner`  — the ``lvis_region_recognition`` task: conditioned MAP-head
  region readout (box- and mask-conditioned) against the fixed 1203-class
  vocabulary, plus the internal baseline readouts (crop, unconditioned MAP
  head, GAP, TextRegion-style value pooling).
"""

from evaluation.dense.lvis.loader import LvisVocabulary, load_lvis  # noqa: F401
from evaluation.dense.lvis.runner import task_lvis_region_recognition  # noqa: F401
