"""Prompt-contrastive head: frozen text features as a fixed classifier.

Path B in the design. The text encoder is run once at construction time
over the per-class prompts (e.g. "a photo of a {classname}"); the resulting
``(num_classes, embed_dim)`` matrix is stored as a frozen buffer and used
as a linear-classifier weight matrix.

Logits are produced as ``logit_scale * (image_norm @ text_norm.T) + logit_bias``,
where ``logit_scale`` and ``logit_bias`` come from the model itself (SigLIP
exposes both; CLIP only ``logit_scale``). The loss is chosen separately:

- ``softmax_ce`` for CLIP — reduces to standard zero-shot classification CE.
- ``siglip_bce`` for SigLIP — matches the model's pretraining objective.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from finetune.heads.base import ClassificationHead


class PromptContrastiveHead(ClassificationHead):
    """Frozen prompt-features classifier.

    Args:
        text_features: ``(num_classes, embed_dim)`` tensor — output of
            ``adapter.encode_class_prompts(prompts)``. Stored unnormalized;
            we normalize on-the-fly so users can swap in re-encoded
            features later if they unfreeze the text tower.
        logit_scale: Either a Python float (already exponentiated) or a
            ``log_scale`` parameter; we accept either by name. Required.
        logit_bias: SigLIP's per-pair bias. Pass ``None`` for CLIP.
        learn_scale_bias: If True, register ``logit_scale`` and ``logit_bias``
            as learnable parameters (initialized from the backbone). Default
            False — the model's calibration usually transfers.
    """

    def __init__(
        self,
        text_features: torch.Tensor,
        logit_scale: float,
        logit_bias: float | None,
        learn_scale_bias: bool = False,
    ):
        super().__init__()
        self.num_classes = text_features.shape[0]
        # Buffer (not parameter) — stays on the right device with .to() and
        # is excluded from the optimizer by default.
        self.register_buffer("text_features", text_features.detach().clone())

        scale_t = torch.tensor(float(logit_scale))
        bias_t = torch.tensor(float(logit_bias)) if logit_bias is not None else None
        if learn_scale_bias:
            self.logit_scale = torch.nn.Parameter(scale_t)
            self.logit_bias = torch.nn.Parameter(bias_t) if bias_t is not None else None
        else:
            self.register_buffer("logit_scale", scale_t)
            if bias_t is not None:
                self.register_buffer("logit_bias", bias_t)
            else:
                self.logit_bias = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        img = F.normalize(features, dim=-1)
        txt = F.normalize(self.text_features, dim=-1)
        logits = self.logit_scale * (img @ txt.T)
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits
