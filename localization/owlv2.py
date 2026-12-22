"""OWLv2 backend: the repo's ONLY OWLv2 loader + forward.

Sibling of :mod:`localization.sam3`. OWLv2 (``Owlv2ForObjectDetection``) is an
open-vocabulary detector: in a *single* forward it emits a fixed set of box
proposals, each with a class-agnostic ``objectness`` score (text-independent)
and a similarity logit against every text query —

  1. run once with all sub-captions / class names as the text queries;
  2. take the objectness top proposals (class-agnostic "what are the objects");
  3. read off the ``boxes x queries`` score matrix (every box scored against
     every query, for free, in that same pass).

Every OWLv2 consumer in the repo goes through :func:`load_owlv2` here — the
caption-grounding / box-refinement pipelines, the dense-benchmark region sources
and ``detector_recognition`` (:mod:`evaluation.dense.localizers`), the reference
detector column (:mod:`evaluation.dense.detection.owlv2_ref`) and the per-token
dense seg encoder (:mod:`evaluation.dense.zeroshot_segmentation.owlv2_encoder`).
The three-way split is only in what they do with the outputs:

* :func:`owlv2_forward` — RAW model outputs (logits, square-normalised boxes).
  The reference detector consumes this directly: its metric accumulator applies
  its own sigmoid, so the scores must NOT be sigmoided here.
* :func:`run_owlv2_grounding` / :func:`run_owlv2_proposals` /
  :func:`run_owlv2_grounding_batch` — the grounding view: sigmoid probabilities,
  pixel ``xyxy`` boxes, objectness top-k + greedy NMS.
* the seg encoder just needs ``(processor, model)`` and drives the tower itself.

OWLv2 produces boxes only (no masks), so emitted regions carry ``mask=None``.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

DEFAULT_OWLV2_MODEL = "google/owlv2-base-patch16-ensemble"


# ---------------------------------------------------------------------------
# SDPA attention (throughput knob)
# ---------------------------------------------------------------------------
# OWLv2 has no native SDPA path in transformers 5.0 (``_supports_sdpa=False``), so
# ``attn_implementation="sdpa"`` raises. Its attention is the classic CLIP-style
# eager bmm→softmax→bmm, which materialises a full (B·heads, tokens, tokens) score
# matrix — the expensive part at 3600 vision tokens. We monkeypatch the class
# forward to a fused ``F.scaled_dot_product_attention`` call (flash/mem-efficient
# kernels), numerically equivalent and much lighter on memory (enables bigger
# batches too). Patched once, process-wide, only when SDPA is requested.
_EAGER_OWLV2_FORWARD = None


def _sdpa_owlv2_forward(self, hidden_states, attention_mask=None,
                        causal_attention_mask=None, output_attentions=False):
    """Drop-in ``Owlv2Attention.forward`` using SDPA (returns ``(output, None)``).

    Falls back to the saved eager forward when attention weights are requested
    (SDPA can't return them) — the grounding path never sets output_attentions.
    """
    if output_attentions:
        return _EAGER_OWLV2_FORWARD(self, hidden_states, attention_mask,
                                    causal_attention_mask, output_attentions)
    bsz, tgt_len, embed_dim = hidden_states.size()
    # (B, heads, seq, head_dim). NOTE: no pre-scaling of q — SDPA applies `scale`.
    q = self._shape(self.q_proj(hidden_states), tgt_len, bsz)
    k = self._shape(self.k_proj(hidden_states), -1, bsz)
    v = self._shape(self.v_proj(hidden_states), -1, bsz)
    # Combine the two additive float masks (B,1,t,s) into one (broadcasts over heads).
    attn_mask = causal_attention_mask
    if attention_mask is not None:
        attn_mask = attention_mask if attn_mask is None else attn_mask + attention_mask
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
    out = out.transpose(1, 2).reshape(bsz, tgt_len, embed_dim)
    return self.out_proj(out), None


def _enable_owlv2_sdpa() -> None:
    """Swap ``Owlv2Attention.forward`` for the SDPA version (idempotent)."""
    global _EAGER_OWLV2_FORWARD
    from transformers.models.owlv2 import modeling_owlv2 as _m

    if getattr(_m.Owlv2Attention.forward, "_is_sdpa_patch", False):
        return
    _EAGER_OWLV2_FORWARD = _m.Owlv2Attention.forward
    _sdpa_owlv2_forward._is_sdpa_patch = True
    _m.Owlv2Attention.forward = _sdpa_owlv2_forward


def load_owlv2(model_id: str, device: str, dtype: torch.dtype, cache_dir: str | None = None,
               attn: str | None = None, compile_vision: bool = False,
               local_files_only: bool = False):
    """Load OWLv2 processor + model from HuggingFace. Returns ``(processor, model)``.

    THE single OWLv2 loader (see module docstring) — grounding, the dense-bench
    reference detector and the dense seg encoder all come through here.

    ``cache_dir`` routes ``from_pretrained`` at the checkpoint dir (the snapshots
    live under ``cfg.path.ckpt``, and the repo's ``HF_HUB_CACHE`` redirect lands
    after ``transformers`` is imported, so relying on the env alone is not
    enough). ``local_files_only`` forbids the network, for machines without
    internet access.

    Throughput knobs:
      * **fast image processor** (``use_fast=True``) — the 960² resize/normalize is
        the per-image CPU bottleneck; the fast processor runs it as batched torch
        ops, on GPU when ``device="cuda"``. The chosen pixel device is stashed on
        the processor for the forward helpers.
      * ``attn="sdpa"`` — monkeypatch attention to SDPA (see :func:`_enable_owlv2_sdpa`).
      * ``compile_vision`` — ``torch.compile`` the vision tower (fixed 960² input,
        ``dynamic=True`` so a varying image-batch doesn't re-trace).
      * ``dtype`` — bf16 on CUDA for the grounding pipelines; the eval columns pass
        ``torch.float32`` so their published numbers are dtype-stable.
    """
    # huggingface_hub 1.2.x doesn't validate PEP-604 unions, which breaks every
    # transformers-5 processor __call__. Same shim the rest of the repo uses.
    from models._hf_compat import patch_hf_union_validator

    patch_hf_union_validator()
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    print(f"  Loading OWLv2 ({model_id}) on {device} …  cache_dir={cache_dir}  "
          f"dtype={dtype} attn={attn} compile={compile_vision}")
    kwargs: dict = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if local_files_only:
        kwargs["local_files_only"] = True
    # VLM_OWLV2_SLOW_PROC=1 forces the legacy slow (PIL/numpy) processor — a
    # benchmark escape hatch to measure the fast-processor speedup on one node.
    want_fast = os.environ.get("VLM_OWLV2_SLOW_PROC") not in ("1", "true", "True")
    try:
        processor = Owlv2Processor.from_pretrained(model_id, use_fast=want_fast, **kwargs)
    except (ValueError, TypeError) as exc:  # no fast processor for this checkpoint
        print(f"  [proc] fast image processor unavailable ({type(exc).__name__}) — using slow")
        processor = Owlv2Processor.from_pretrained(model_id, **kwargs)
    is_fast = bool(getattr(processor.image_processor, "is_fast", False))
    # Do the resize/normalize on-GPU when we have a fast processor + CUDA.
    processor._pixel_device = device if (is_fast and device == "cuda") else None

    # OWLv2 has no native SDPA (_supports_sdpa=False): load eager, patch if asked.
    model = Owlv2ForObjectDetection.from_pretrained(
        model_id, torch_dtype=dtype, **kwargs).to(device).eval()
    if attn == "sdpa":
        _enable_owlv2_sdpa()
    elif attn and attn != "eager":
        print(f"  [attn] {attn!r} not supported for OWLv2 — using eager")
    if compile_vision:
        model.owlv2.vision_model = torch.compile(model.owlv2.vision_model, dynamic=True)
    print(f"  OWLv2 ready  dtype={dtype}  fast_proc={is_fast}  "
          f"pixel_device={processor._pixel_device}  attn={'sdpa' if attn == 'sdpa' else 'eager'}"
          f"{'  +compile' if compile_vision else ''}")
    return processor, model


# ---------------------------------------------------------------------------
# Geometry helpers (numpy)
# ---------------------------------------------------------------------------

def _cxcywh_to_xyxy_pixels(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """OWLv2 ``pred_boxes`` (cxcywh, normalised to the padded square) -> pixel xyxy.

    OWLv2 pads the image to a square of side ``max(w, h)`` before resizing, so the
    normalised boxes are relative to that square — the official post-processing
    scales every coord by ``max(w, h)`` (see ``Owlv2ImageProcessor._scale_boxes``).
    """
    side = max(w, h)
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1) * side
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return xyxy


def _iou_batch(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a0 = (box[2] - box[0]) * (box[3] - box[1])
    a1 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = a0 + a1 - inter
    return np.where(union > 0, inter / union, 0.0)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Greedy non-max suppression. Returns kept indices (highest score first)."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[_iou_batch(boxes[i], boxes[rest]) < iou_thresh]
    return keep


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _make_inputs(processor, texts: list[list[str]], images, device: str, model_dtype):
    """Preprocess text+images to model-ready inputs on ``device``.

    OWLv2's text tower has 16 position embeddings — queries longer than that crash
    the forward, so we truncate (short n-grams unaffected; long whole-caption
    phrases get clipped rather than erroring). When the fast processor supports it
    (``processor._pixel_device``) the resize/normalize runs on GPU. Pixel values
    are cast to ``model_dtype`` (bf16/fp16) to match the vision stack.
    """
    kwargs = dict(text=texts, images=images, return_tensors="pt", truncation=True, max_length=16)
    pdev = getattr(processor, "_pixel_device", None)
    if pdev is not None:  # fast processor: do resize/normalize on this device
        kwargs["device"] = pdev
    inputs = processor(**kwargs).to(device)
    if inputs.get("pixel_values") is not None and inputs["pixel_values"].dtype != model_dtype:
        inputs["pixel_values"] = inputs["pixel_values"].to(model_dtype)
    return inputs


@torch.no_grad()
def owlv2_forward(processor, model, image: Image.Image, queries: list[str], device: str):
    """One OWLv2 forward — the RAW model outputs, on ``device``, as float32 tensors.

    Returns ``(pred_boxes (N,4), class_logits (N,Q), objectness_logits (N,))``:

    * ``pred_boxes`` are ``cxcywh`` **normalised to OWLv2's padded square** (the
      image is padded to ``max(W, H)``, anchored top-left, before the 960² resize),
      i.e. exactly what the model emits — callers own the un-padding (see
      :func:`_cxcywh_to_xyxy_pixels` for the pixel-``xyxy`` view).
    * both score tensors are **logits, un-sigmoided**. Consumers that want
      probabilities sigmoid once themselves (the grounding helpers below); the
      detection metric accumulator does its own sigmoid, so handing it
      probabilities would square them.
    """
    model_dtype = next(model.parameters()).dtype
    inputs = _make_inputs(processor, [list(queries)], image, device, model_dtype)
    outputs = model(**inputs)
    logits = outputs.logits[0].float()          # (N, Q) raw class logits vs queries
    pred_boxes = outputs.pred_boxes[0].float()  # (N, 4) cxcywh, square-normalised
    objectness_logits = getattr(outputs, "objectness_logits", None)
    objectness = (objectness_logits[0].float() if objectness_logits is not None
                  else logits.max(dim=1).values)
    return pred_boxes, logits, objectness


def _grounding_arrays(processor, model, image: Image.Image, queries: list[str], device: str):
    """The grounding view of :func:`owlv2_forward`: numpy, sigmoided, pixel xyxy.

    Returns ``(boxes_xyxy (N,4) pixel, scores (N,Q), obj (N,))``.
    """
    pred_boxes, logits, objectness = owlv2_forward(processor, model, image, queries, device)
    scores = torch.sigmoid(logits).cpu().numpy()         # (N, Q)
    obj = torch.sigmoid(objectness).cpu().numpy()        # (N,) class-agnostic
    w, h = image.size
    boxes_xyxy = _cxcywh_to_xyxy_pixels(pred_boxes.cpu().numpy(), w, h)
    return boxes_xyxy, scores, obj


def _select_candidates(boxes: np.ndarray, obj: np.ndarray, objectness_top_k: int, nms_iou: float):
    """Class-agnostic preselection: top-objectness proposals, then NMS to dedup."""
    n = len(obj)
    k = min(objectness_top_k, n)
    top = np.argpartition(-obj, k - 1)[:k] if k < n else np.arange(n)
    return top[_nms(boxes[top], obj[top], nms_iou)]


def run_owlv2_grounding(
    processor,
    model,
    image: Image.Image,
    queries: list[str],
    device: str,
    *,
    objectness_top_k: int = 80,
    nms_iou: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """One forward: class-agnostic proposals + the full box x query score matrix.

    Returns ``(boxes_xyxy, scores)`` where ``boxes_xyxy`` is ``(M, 4)`` pixel boxes
    for the ``M`` class-agnostic candidates (objectness top-k, NMS-deduplicated)
    and ``scores`` is ``(M, Q)`` — each candidate's sigmoid similarity to each of
    the ``Q`` queries, aligned to ``queries`` order.
    """
    boxes_xyxy, scores, obj = _grounding_arrays(processor, model, image, list(queries), device)
    cand = _select_candidates(boxes_xyxy, obj, objectness_top_k, nms_iou)
    return boxes_xyxy[cand], scores[cand]


def run_owlv2_proposals(
    processor,
    model,
    image: Image.Image,
    device: str,
    *,
    objectness_top_k: int = 80,
    nms_iou: float = 0.5,
    dummy_query: str = "object",
) -> tuple[np.ndarray, np.ndarray]:
    """Class-agnostic box proposals only (objectness), no text scoring.

    OWLv2's objectness head is text-independent, so a single throwaway query is
    enough to run the forward. Returns ``(boxes_xyxy (M,4) pixel, objectness (M,))``
    for the objectness-top-k, NMS-deduplicated candidates — used to feed a
    different semantic scorer (e.g. SigLIP2).
    """
    boxes_xyxy, _scores, obj = _grounding_arrays(processor, model, image, [dummy_query], device)
    cand = _select_candidates(boxes_xyxy, obj, objectness_top_k, nms_iou)
    return boxes_xyxy[cand], obj[cand]


def run_owlv2_grounding_batch(
    processor,
    model,
    images: list[Image.Image],
    queries_list: list[list[str]],
    device: str,
    *,
    objectness_top_k: int = 80,
    nms_iou: float = 0.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Batched OWLv2: ground several images in ONE forward (image parallelism).

    Each image has its own query list; the processor pads queries to the batch max.
    Returns one ``(boxes_xyxy (M,4) pixel, scores (M, Q_i))`` per image, sliced back
    to that image's query count. OWLv2 is tiny (~0.9 GiB), so a single image badly
    under-uses an A100 — batching images saturates it.
    """
    model_dtype = next(model.parameters()).dtype
    inputs = _make_inputs(processor, [list(q) for q in queries_list], list(images), device, model_dtype)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.float()          # (B, N, maxQ)
    pred_boxes = outputs.pred_boxes.float()  # (B, N, 4)
    objectness_logits = getattr(outputs, "objectness_logits", None)

    results = []
    for b, queries in enumerate(queries_list):
        qn = len(queries)
        lb = logits[b, :, :qn]               # (N, Q_i)
        objb = objectness_logits[b].float() if objectness_logits is not None else lb.max(dim=1).values
        scores = torch.sigmoid(lb).cpu().numpy()
        obj = torch.sigmoid(objb).cpu().numpy()
        w, h = images[b].size
        boxes = _cxcywh_to_xyxy_pixels(pred_boxes[b].cpu().numpy(), w, h)
        cand = _select_candidates(boxes, obj, objectness_top_k, nms_iou)
        results.append((boxes[cand], scores[cand]))
    return results
