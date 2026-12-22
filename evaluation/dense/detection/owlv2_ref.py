"""Off-the-shelf OWLv2 reference detector for the OWL-localization task.

Wraps HuggingFace ``Owlv2ForObjectDetection`` as a drop-in reference column in
the dense benchmark's OWL-localization metric, evaluated on the SAME samples /
candidate query sets / GT as our SigLIP2 detectors so the numbers are directly
comparable.

OWLv2 is a different model family (its own ~960px square-padded preprocessing and
text-conditioned box head), so it does NOT go through the SigLIP2 ``Encoder``
path. Instead this module produces, per image, the
``(boxes, per-query class logits, objectness)`` triple that
:class:`evaluation.metrics.detection.OwlEvalAccumulator` consumes — identical bookkeeping to
``evaluation.dense.detection.task_owl_localization`` — and returns a flat metrics dict the
bench merges in as another encoder column.

Model loading is NOT done here — it goes through the repo's single OWLv2 loader,
:func:`localization.owlv2.load_owlv2`, and the forward through
:func:`localization.owlv2.owlv2_forward`. This module owns only the two things
that are specific to the *reference-detector role*:

* **No sigmoid.** ``owlv2_forward`` returns raw class/objectness logits and
  :class:`OwlEvalAccumulator` sigmoids them itself, so the score is squashed
  exactly once. (The ``run_owlv2_grounding`` helpers next to it return
  probabilities — feeding those to the accumulator would double-sigmoid.)
* **No NMS.** The candidates are the objectness top-k, straight through, matching
  how the SigLIP2 detector columns feed the same accumulator; the greedy NMS in
  ``run_owlv2_grounding`` is a *grounding*-side dedup, not part of this metric.
* Coordinates: OWLv2 pads the image to a square (image anchored top-left, gray
  pad on the bottom/right) then resizes to 960, so ``pred_boxes`` are normalised
  to that square. We un-pad them back to the original-image normalised frame
  (divide x by ``W/M``, y by ``H/M``; ``M = max(W, H)``) before scoring against
  the original-normalised GT.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from evaluation.dense.geometry import xywh_norm_to_cxcywh
from evaluation.metrics.detection import OwlEvalAccumulator

logger = logging.getLogger(__name__)


@dataclass
class Owlv2Reference:
    """A loaded OWLv2 detector + the processor needed to run it."""

    name: str
    model: object
    processor: object
    device: torch.device


def build_owlv2_reference(
    model_id: str,
    device: torch.device,
    *,
    label: str,
    cache_dir: str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Owlv2Reference:
    """Load OWLv2 (via :func:`localization.owlv2.load_owlv2`) as a reference detector.

    ``dtype`` defaults to fp32 — this is a *reference column* whose numbers get
    published next to ours, so it stays dtype-stable rather than following the
    grounding pipelines onto bf16. ``cache_dir`` implies ``local_files_only``
    (for machines without internet access).
    """
    from localization.owlv2 import load_owlv2

    processor, model = load_owlv2(
        model_id, str(device), dtype, cache_dir=cache_dir,
        local_files_only=bool(cache_dir),
    )
    return Owlv2Reference(name=label, model=model, processor=processor, device=device)


@torch.no_grad()
def _detect(ref: Owlv2Reference, image, cand: list[str], top_k: int):
    """Per image: ``(cand_boxes (K,4) cxcywh orig-norm, logits (K,Q), obj (K,))``.

    Scores stay as LOGITS — the accumulator sigmoids them (see module docstring).
    """
    from localization.owlv2 import owlv2_forward

    w, h = image.size
    boxes, logits, obj = owlv2_forward(ref.processor, ref.model, image, cand, str(ref.device))
    boxes = boxes.clone()
    # Un-pad: square-normalised -> original-image normalised (pad anchored top-left).
    m = float(max(w, h))
    sx, sy = w / m, h / m
    boxes[:, 0] /= sx
    boxes[:, 2] /= sx
    boxes[:, 1] /= sy
    boxes[:, 3] /= sy
    k = min(int(top_k), obj.shape[0])
    top = obj.topk(k).indices
    return boxes[top], logits[top], obj[top]


@torch.no_grad()
def eval_owlv2_localization(
    ref: Owlv2Reference,
    samples: list,
    global_vocab: list[str],
    *,
    top_k: int = 100,
    iou_thr: float = 0.5,
    detection_score: str = "class_x_objectness",
) -> dict[str, float]:
    """OWL-localization metrics for OWLv2 over ``samples``.

    Mirrors :func:`evaluation.dense.detection.task_owl_localization`'s accumulator loop
    exactly (same per-image candidate set, same GT, same
    :class:`OwlEvalAccumulator`, same ``detection_score`` — the reference
    column must be scored by the same rule as the columns it is compared against),
    only swapping the candidate-box production for OWLv2 inference — so the
    returned dict (grounding recall, top-1 IoU, mAP) sits in the same table as
    our detectors.
    """
    meter = OwlEvalAccumulator(
        iou_thr=iou_thr, recall_ks=(1, 5, 10),
        detection_score=detection_score, compute_map=True,
    )
    for s in samples:
        cand = s.candidate_labels(global_vocab)
        cidx = {c: i for i, c in enumerate(cand)}
        gt_boxes, gt_qidx = [], []
        for ins in s.instances:
            if ins.label not in cidx:
                continue
            gt_boxes.append(xywh_norm_to_cxcywh(ins.box_xywh_norm))
            gt_qidx.append(cidx[ins.label])
        if not gt_boxes:
            continue
        image = s.load_image()
        cand_boxes, cand_logits, cand_obj = _detect(ref, image, list(cand), top_k)
        meter.update(
            cand_boxes=cand_boxes,
            cand_class_logits=cand_logits,
            cand_objectness=cand_obj,
            gt_boxes=torch.tensor(gt_boxes, dtype=torch.float32, device=ref.device),
            gt_query_idx=torch.tensor(gt_qidx, dtype=torch.long, device=ref.device),
            query_strings=list(cand),
            image_size=image.size,
        )
    return {k: float(v) for k, v in meter.compute().items()}
