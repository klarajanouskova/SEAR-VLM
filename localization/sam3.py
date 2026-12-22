"""SAM3 backend: loading and prompted instance segmentation.

Self-contained model-specific code for the box-refinement pipeline. Knows only
how to turn a PIL image + a prompt (text or box) into a list of scored
instance-segment dicts in the image's original pixel space::

    [{"mask": (H, W) bool, "bbox": (x1, y1, x2, y2), "score": float}, ...]

The backbone-agnostic scoring / selection logic lives in
:mod:`localization.refine`; this module is the only place that imports
``transformers``' SAM3 classes, so swapping in a different segmentation backend
later means adding a sibling module, not touching the refinement core.

This is the repo's ONLY SAM3 loader (:func:`load_sam3`); every SAM3 caller
goes through it.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sam3(
    sam_model_id: str,
    device: str,
    hf_token: str | None,
    dtype: torch.dtype,
    cache_dir: str | None = None,
    attn: str | None = None,
):
    """Load SAM3 processor + model from HuggingFace. Returns ``(processor, model)``.

    THE single SAM3 loader — every SAM3 consumer in the repo comes through here.

    ``cache_dir`` routes downloaded weights to a chosen location (e.g.
    ``cfg.path.ckpt``) instead of the default ``~/.cache/huggingface``. Auth
    still resolves from ``~/.cache/huggingface/token`` unless ``hf_token`` is set.
    ``attn`` selects the attention implementation (``"sdpa"`` / ``"eager"``).
    """
    # huggingface_hub 1.2.x doesn't validate PEP-604 unions, which breaks every
    # transformers-5 processor __call__. Same shim the rest of the repo uses.
    from models._hf_compat import patch_hf_union_validator

    patch_hf_union_validator()
    from transformers import Sam3Processor, Sam3Model

    print(f"  Loading SAM3 ({sam_model_id}) on {device} …  cache_dir={cache_dir}  dtype={dtype} attn={attn}")
    kwargs: dict = {"torch_dtype": dtype}
    if hf_token:
        kwargs["token"] = hf_token
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    processor = Sam3Processor.from_pretrained(sam_model_id, **kwargs)
    model_kwargs = dict(kwargs)
    if attn:
        model_kwargs["attn_implementation"] = attn
    model = Sam3Model.from_pretrained(sam_model_id, **model_kwargs).to(device).eval()
    print(f"  SAM3 ready  dtype={dtype}")
    return processor, model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _segments_from_result(result: dict) -> list[dict]:
    """Convert one post-processed SAM3 result into score-sorted segment dicts."""
    segments: list[dict] = []
    for mask_t, score in zip(result.get("masks", []), result.get("scores", [])):
        mask_np = mask_t.cpu().numpy().astype(bool)
        if not mask_np.any():
            continue
        ys, xs = np.where(mask_np)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        segments.append({"mask": mask_np, "bbox": bbox, "score": float(score)})
    segments.sort(key=lambda s: s["score"], reverse=True)
    return segments


def run_sam3(
    processor,
    sam_model,
    image: Image.Image,
    text_prompt: str,
    device: str,
    threshold: float = 0.5,
    mask_threshold: float = 0.0,
) -> list[dict]:
    """Text-prompted instance segmentation for a single image.

    Returns segments sorted by score (see module docstring). A text query
    returns *every* instance of the concept in the image — the refinement layer
    is responsible for assigning those instances to annotation objects. Empty
    list when nothing clears *threshold*.
    """
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sam_model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]
    return _segments_from_result(result)


def encode_image(processor, sam_model, image: Image.Image, device: str):
    """Run the (heavy, prompt-independent) SAM3 vision encoder once.

    Returns ``(vision_embeds, original_sizes)`` where ``vision_embeds`` is a
    ``Sam3VisionEncoderOutput`` reusable across any number of text prompts (see
    :func:`run_sam3_text_batch`) and ``original_sizes`` is the list used as
    ``target_sizes`` when post-processing masks back to pixel space. This is the
    image-encoder-reuse optimization: the ViT runs once per image instead of
    once per prompt.
    """
    img_inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        vision_embeds = sam_model.get_vision_features(pixel_values=img_inputs["pixel_values"])
    return vision_embeds, img_inputs["original_sizes"].tolist()


def _expand_vision_embeds(vision_embeds, k: int):
    """Repeat a batch-1 ``Sam3VisionEncoderOutput`` to batch size *k*.

    Needed to feed ``k`` text prompts for one image through a single model
    forward: the decoder requires the vision batch dim to match the text batch.
    Repeats every tensor (and tuple-of-tensors) field along dim 0; ``k == 1``
    returns the input unchanged.
    """
    if k == 1:
        return vision_embeds

    def _rep(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x.repeat(k, *([1] * (x.dim() - 1)))
        if isinstance(x, (tuple, list)):
            return type(x)(_rep(t) for t in x)
        return x

    return type(vision_embeds)(**{key: _rep(val) for key, val in vision_embeds.items()})


# SAM3's processor tokenizes text prompts in a fixed 32-token window
# (transformers ``Sam3Processor.__call__`` -> ``tokenizer(..., padding="max_length",
# max_length=32)``) and does NOT truncate. A prompt exceeding 32 tokens therefore
# keeps its extra tokens and can no longer be stacked with the padded 32-token
# ones, so the batch tensor build fails ("unable to create tensor / excessive
# nesting"). SAM3's text encoder only ever sees 32 tokens, so clipping an
# over-long prompt to that window is exactly what ``truncation=True`` would do —
# loss-free for the short concept / noun phrases SAM3 is prompted with, and the
# only way a long re-caption's concept phrases can be grounded at all.
_SAM3_TEXT_MAX_TOKENS = 32


def _clip_prompts_to_text_window(processor, prompts: list[str],
                                 max_tokens: int = _SAM3_TEXT_MAX_TOKENS) -> list[str]:
    """Truncate any prompt that tokenizes past SAM3's fixed text window.

    Returns *prompts* unchanged when all fit (the common case — SAM3 prompts are
    short phrases). An over-long prompt is re-encoded to its first tokens with a
    small margin so decode -> re-tokenize drift can't push it back over the limit.
    """
    tok = processor.tokenizer
    lens = tok(list(prompts), add_special_tokens=True)["input_ids"]
    if all(len(ids) <= max_tokens for ids in lens):
        return list(prompts)
    budget = max(1, max_tokens - tok.num_special_tokens_to_add() - 4)
    out: list[str] = []
    n_clipped = 0
    for p, ids in zip(prompts, lens):
        if len(ids) <= max_tokens:
            out.append(p)
            continue
        content = tok(p, add_special_tokens=False)["input_ids"][:budget]
        out.append(tok.decode(content, skip_special_tokens=True).strip() or p[:1])
        n_clipped += 1
    # Truncation is intentional (SAM3's text window is fixed) but must be
    # observable: a silently clipped refine-cascade sentence can ground a
    # different instance than the full description would.
    print(f"  SAM3: clipped {n_clipped}/{len(prompts)} prompt(s) to the "
          f"{max_tokens}-token text window")
    return out


def run_sam3_text_batch(
    processor,
    sam_model,
    vision_embeds,
    original_sizes,
    prompts: list[str],
    device: str,
    threshold: float = 0.5,
    mask_threshold: float = 0.0,
) -> list[list[dict]]:
    """Text-prompted segmentation for *prompts* reusing precomputed *vision_embeds*.

    One model forward over the whole batch of prompts (the vision encoder is
    skipped — only text encoder + decoder run). Returns one segment list per
    prompt, aligned with *prompts* order. ``original_sizes`` is the
    ``encode_image`` output for the single image these prompts target.

    Prompts longer than SAM3's 32-token text window are clipped to it
    (:func:`_clip_prompts_to_text_window`) so long-caption concept phrases don't
    break batching.
    """
    if not prompts:
        return []
    prompts = _clip_prompts_to_text_window(processor, prompts)
    text = processor(text=list(prompts), return_tensors="pt").to(device)
    k = len(prompts)
    ve = _expand_vision_embeds(vision_embeds, k)
    with torch.no_grad():
        outputs = sam_model(
            vision_embeds=ve,
            input_ids=text["input_ids"],
            attention_mask=text["attention_mask"],
        )
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=[original_sizes[0]] * k,
    )
    return [_segments_from_result(results[i]) for i in range(k)]


def run_sam3_box(
    processor,
    sam_model,
    image: Image.Image,
    box: tuple[int, int, int, int],
    device: str,
    threshold: float = 0.5,
    mask_threshold: float = 0.0,
) -> list[dict]:
    """Geometric (visual) box-prompted segmentation.

    Prompts SAM3 with a single positive bounding box (e.g. the LLM box) instead
    of text. Returns the same segment dicts as :func:`run_sam3`.

    Box format is xyxy pixel coords nested as ``[image][box][coords]``; label 1
    marks a positive box (see the SAM3 model docs).
    """
    x1, y1, x2, y2 = box
    inputs = processor(
        images=image,
        input_boxes=[[[float(x1), float(y1), float(x2), float(y2)]]],
        input_boxes_labels=[[1]],
        return_tensors="pt",
    ).to(device)
    # The processor emits float32 box coords, but the model (loaded bf16 on CUDA)
    # projects them through a bf16 Linear — cast to the model dtype to match.
    # (The text path avoids this: prompts are int token ids, not float coords.)
    try:
        model_dtype = next(sam_model.parameters()).dtype
        if "input_boxes" in inputs:
            inputs["input_boxes"] = inputs["input_boxes"].to(model_dtype)
    except StopIteration:
        pass
    with torch.no_grad():
        outputs = sam_model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]
    return _segments_from_result(result)


def run_sam3_box_batch(
    processor,
    sam_model,
    vision_embeds,
    original_sizes,
    boxes: list[tuple[int, int, int, int]],
    device: str,
    threshold: float = 0.5,
    mask_threshold: float = 0.0,
    batch_size: int = 8,
) -> list[list[dict]]:
    """Box-prompted segmentation for several boxes reusing precomputed *vision_embeds*.

    The box analogue of :func:`run_sam3_text_batch`: the (heavy, prompt-independent)
    vision encoder runs once — its output is passed in as *vision_embeds* — and is
    shared across every box, and up to *batch_size* boxes are segmented in **one
    decoder forward**. Each box is an independent visual prompt: the vision embeds
    and the shared "visual" prompt ``input_ids`` are expanded to the chunk size so
    the batch dim carries one box per element (exactly the single-box
    :func:`run_sam3_box` computation, replicated across the batch and with
    ``pixel_values`` swapped for the shared *vision_embeds*). Refining an image's
    many OWLv2 boxes thus costs one encode + ``ceil(len(boxes) / batch_size)``
    decoder forwards, not one full pass per box.

    ``batch_size=1`` degrades to a per-box loop (each forward shaped exactly like
    :func:`run_sam3_box`), the correctness reference the batched path is validated
    against. ``original_sizes`` is the :func:`encode_image` output for the single
    image these boxes target — the processor scales each pixel-space box into the
    model's input frame from it (its ``original_sizes`` path, no image needed).
    Returns one segment list per box, aligned with *boxes* order (empty list for a
    box that segments nothing above *threshold*).
    """
    if not boxes:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    h, w = int(original_sizes[0][0]), int(original_sizes[0][1])
    try:
        model_dtype = next(sam_model.parameters()).dtype
    except StopIteration:
        model_dtype = None

    out: list[list[dict]] = []
    for start in range(0, len(boxes), batch_size):
        chunk = boxes[start:start + batch_size]
        k = len(chunk)
        # One image slot per box (input_boxes is nested [image][box][coords]); the
        # processor emits a single shared "visual" input_ids regardless of k.
        enc = processor(
            input_boxes=[[[float(b[0]), float(b[1]), float(b[2]), float(b[3])]] for b in chunk],
            input_boxes_labels=[[1]] * k,
            original_sizes=[[h, w]] * k,
            return_tensors="pt",
        ).to(device)
        if model_dtype is not None and "input_boxes" in enc:
            enc["input_boxes"] = enc["input_boxes"].to(model_dtype)   # match bf16 box Linear
        model_inputs = {key: val for key, val in enc.items() if key != "original_sizes"}
        # Expand the shared prompt tensors + vision embeds to the box batch dim so
        # each box is decoded independently against the same image.
        for key in ("input_ids", "attention_mask"):
            t = model_inputs.get(key)
            if t is not None and t.shape[0] == 1 and k > 1:
                model_inputs[key] = t.expand(k, *t.shape[1:])
        ve = _expand_vision_embeds(vision_embeds, k)
        with torch.no_grad():
            outputs = sam_model(vision_embeds=ve, **model_inputs)
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=[[h, w]] * k,
        )
        out.extend(_segments_from_result(results[i]) for i in range(k))
    return out
