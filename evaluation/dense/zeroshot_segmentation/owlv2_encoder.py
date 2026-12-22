"""Off-the-shelf OWLv2 as a *per-token* dense encoder for zero-shot segmentation.

The :class:`~evaluation.dense.detection.owlv2_ref.Owlv2Reference` path exposes OWLv2 only as a
detector (boxes) for the OWL-localization metric. This module instead exposes
OWLv2's **per-patch text-aligned features** so it can be dropped into
:func:`evaluation.dense.zeroshot_segmentation.task_zeroshot_segmentation` as an ordinary ``per_token``
encoder column, evaluated on the SAME samples / GT masks / patch↔text-cosine
readout as our SigLIP2 encoders.

How the dense readout is produced (verified against transformers 5.0):

* image side — ``model.image_embedder(pixel_values)`` returns per-patch embeds
  ``(1, g, g, 768)`` (``g = image_size/patch_size = 60`` at 960px). We project
  them through OWLv2's own ``class_head.dense0`` to the joint 512-d space (the
  exact projection the detector's class head applies before comparing to text).
* text side — ``owlv2.get_text_features(...)`` returns a
  ``BaseModelOutputWithPooling`` under Transformers 5.0;
  we take ``.pooler_output`` and apply ``owlv2.text_projection`` → joint 512-d.

Per-patch class scores are then the cosine of these two (the seg task normalizes
and upsamples), reproducing OWLv2's class logits up to the head's logit
scale/shift (irrelevant to the threshold-swept mIoU).

Preprocessing caveat: the eval cache square-**resizes** to 960 (``letterbox=
False``) — the SAME warp every other encoder gets, so GT-mask→patch mapping is
consistent and the comparison is fair. OWLv2 was pretrained on *padded* input, so
the warp is mildly unfavourable to it; a padded variant is a follow-up.
"""
from __future__ import annotations

import logging
import types

import torch

logger = logging.getLogger(__name__)


class Owlv2SegEncoder:
    """Duck-typed :class:`evaluation.dense.encoders.Encoder` for OWLv2 dense seg.

    Implements exactly the surface ``task_zeroshot_segmentation`` +
    ``FeatureCache`` touch: ``name``, ``device``, ``semantic_variant``,
    ``image_size``/``patch_size``/``grid_size``, ``vlm.processor`` (for the cache
    transform), ``patch_tokens``, ``dense_patch_features`` and ``text_features``.
    """

    has_detection = False
    semantic_variant = "per_token"

    def __init__(self, *, name, model, image_processor, tokenizer, device,
                 image_size=960, patch_size=16):
        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.grid_size = int(image_size) // int(patch_size)
        # The cache builds its transform from ``encoder.vlm.processor``; the image
        # processor carries the mean/std/rescale OWLv2 expects.
        self.vlm = types.SimpleNamespace(processor=image_processor)

    @torch.no_grad()
    def patch_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Per-patch OWLv2 image embeds ``(1, g*g, 768)`` (pre-joint-projection)."""
        image_embeds = self.model.image_embedder(pixel_values=pixel_values.to(self.device))[0]
        b, h, w, d = image_embeds.shape
        return image_embeds.reshape(b, h * w, d)

    @torch.no_grad()
    def dense_patch_features(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Joint-space per-patch features ``(P, 512)`` via OWLv2's ``class_head.dense0``.

        The seg task reshapes this to ``(g, g, 512)`` and cosines it against text
        (normalisation happens there), so we return the unnormalised projection.
        """
        return self.model.class_head.dense0(patch_tokens.to(self.device))[0]

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        """Joint-space text query embeds ``(N, 512)`` (text_projection ∘ pooler)."""
        tok = self.tokenizer(list(texts), padding="max_length", truncation=True,
                             return_tensors="pt")
        out = self.model.owlv2.get_text_features(
            input_ids=tok["input_ids"].to(self.device),
            attention_mask=tok["attention_mask"].to(self.device),
        )
        return self.model.owlv2.text_projection(out.pooler_output)


def build_owlv2_seg_encoder(model_id: str, device: torch.device, *, label: str,
                            cache_dir: str | None = None,
                            image_size: int = 960,
                            dtype: torch.dtype = torch.float32) -> Owlv2SegEncoder:
    """Load OWLv2 (via the repo's single loader) and wrap it as a dense seg encoder.

    Only ``(processor, model)`` is taken from :func:`localization.owlv2.load_owlv2`
    — this encoder drives the towers itself (``image_embedder`` /
    ``class_head.dense0`` / ``text_projection``) and its pixels come from the eval
    :class:`~evaluation.dense.cache.FeatureCache` transform, NOT from the OWLv2
    processor's own pad-then-resize. That square-warp is deliberate (see the module
    docstring) and is a property of the *task*, not the loader.

    ``dtype`` defaults to fp32: the FeatureCache hands over fp32 pixel values and
    this is a published benchmark column, so it stays dtype-stable.
    """
    from localization.owlv2 import load_owlv2

    proc, model = load_owlv2(
        model_id, str(device), dtype, cache_dir=cache_dir,
        local_files_only=bool(cache_dir),
    )
    return Owlv2SegEncoder(
        name=label, model=model, image_processor=proc.image_processor,
        tokenizer=proc.tokenizer, device=device, image_size=image_size,
    )
