"""Classification heads for VLM finetuning.

A head is an ``nn.Module`` that maps backbone image features
``(B, embed_dim)`` to per-class logits ``(B, num_classes)``. Whether those
logits go through softmax-CE or sigmoid-BCE is the loss's concern.
"""

from finetune.heads.base import ClassificationHead
from finetune.heads.contrastive_scaler import ContrastiveScaler
from finetune.heads.linear import LinearHead
from finetune.heads.prompt_contrastive import PromptContrastiveHead

__all__ = [
    "ClassificationHead",
    "ContrastiveScaler",
    "LinearHead",
    "PromptContrastiveHead",
    "build_head",
]


def build_head(name: str, **kwargs) -> ClassificationHead:
    name = name.lower()
    if name == "linear":
        return LinearHead(**kwargs)
    if name in ("prompt", "prompt_contrastive"):
        return PromptContrastiveHead(**kwargs)
    raise ValueError(f"Unknown head '{name}'. Choose from: linear, prompt_contrastive.")
