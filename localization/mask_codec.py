"""Compact, JSON-safe encoding of boolean masks via COCO RLE.

Masks are the heavy part of a refinement artifact. We store them as
``pycocotools`` *compressed* RLE, with the ``counts`` byte-string base64-encoded
so the whole thing is valid JSON (COCO's own latin-1 trick is fragile across
loaders). A typical instance mask is a few hundred bytes to a few KB this way,
versus ~(H*W) bits raw.

Wire format (one mask)::

    {"size": [h, w], "counts": "<base64 of compressed-RLE counts>"}
"""
from __future__ import annotations

import base64

import numpy as np
from pycocotools import mask as _coco_mask


def encode_mask(mask: np.ndarray) -> dict:
    """Encode a 2-D boolean (or 0/1) mask to a JSON-safe RLE dict."""
    if mask.ndim != 2:
        raise ValueError(f"encode_mask expects a 2-D mask, got shape {mask.shape}")
    rle = _coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = base64.b64encode(counts).decode("ascii")
    else:  # already a str (uncompressed/legacy) — keep as-is, mark accordingly
        counts = base64.b64encode(counts.encode("ascii")).decode("ascii")
    h, w = rle["size"]
    return {"size": [int(h), int(w)], "counts": counts}


def decode_mask(d: dict) -> np.ndarray:
    """Decode an RLE dict produced by :func:`encode_mask` to a boolean mask."""
    counts = base64.b64decode(d["counts"])
    rle = {"size": [int(d["size"][0]), int(d["size"][1])], "counts": counts}
    return _coco_mask.decode(rle).astype(bool)
