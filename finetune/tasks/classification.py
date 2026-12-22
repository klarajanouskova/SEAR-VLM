"""Classification task: ``loss(head(model(px)), label)``.

Covers all four current "classification-shape" recipes — linear probe,
LoRA, full finetune, prompt-contrastive — because they only differ in
(adapter strategy, head, loss). The training step and eval pass are
identical.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from finetune.adapters import apply_strategy
from finetune.evaluator import gathered_accuracy
from finetune.heads import build_head
from finetune.losses import build_loss
from finetune.tasks.base import TrainingTask

if TYPE_CHECKING:
    from models.finetune_adapter import FinetuneAdapter


class ClassificationTask(TrainingTask):
    """One-image-one-label classification.

    Submodules registered as children: ``adapter`` (the backbone wrapper)
    and ``head`` (linear or prompt-contrastive). ``loss_fn`` is also a
    child module so its state (label-smoothing config, etc.) is in the
    checkpoint.
    """

    monitor = "val/top1"
    monitor_mode = "max"

    def __init__(
        self,
        adapter: "FinetuneAdapter",
        head: nn.Module,
        loss_fn: nn.Module,
    ):
        super().__init__()
        self.adapter = adapter
        self.head = head
        self.loss_fn = loss_fn

    @classmethod
    def from_config(cls, cfg: DictConfig, adapter: "FinetuneAdapter") -> "ClassificationTask":
        """Build head + loss + apply adapter strategy from a Hydra config.

        ``adapter`` arrives unfrozen (live text tower etc.) so the head can
        encode class prompts. The freeze/LoRA strategy is applied *after*
        head construction — the same order ``scripts/finetune/finetune.py``
        used to do inline.
        """
        head = _build_head(cfg, adapter)
        apply_strategy(adapter, cfg.adapter.name, **cfg.adapter.get("kwargs", {}))
        loss_fn = build_loss(cfg.loss.name, **cfg.loss.get("kwargs", {}))
        return cls(adapter=adapter, head=head, loss_fn=loss_fn)

    def forward(self, batch: dict) -> torch.Tensor:
        features = self.adapter(batch["pixel_values"])
        logits = self.head(features)
        return self.loss_fn(logits, batch["label"])

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        accelerator: Accelerator,
    ) -> dict[str, float]:
        # ``accelerator.autocast()`` is required because we call submodules
        # (``self.adapter`` / ``self.head``) directly here — only ``task`` (the
        # top-level wrapper) is what ``accelerator.prepare`` instrumented with
        # autocast on forward. Without this, a bf16 adapter feeds bf16
        # features into an fp32 head → mat1/mat2 dtype mismatch. It's a
        # no-op when ``mixed_precision="no"``.
        with accelerator.autocast():
            result = gathered_accuracy(self.adapter, self.head, loader, accelerator)
        return {"val/top1": result.top1, "val/top5": result.top5, "val/n": float(result.n)}

    # ``pool_head.pt`` sidecar: inherited from TrainingTask.on_save (shared
    # LoRA-merging implementation).


# ---------------------------------------------------------------------------
# Head construction (moved out of scripts/finetune/finetune.py).
# ---------------------------------------------------------------------------

def _build_head(cfg: DictConfig, adapter: "FinetuneAdapter") -> nn.Module:
    """Construct the classification head from ``cfg.head``.

    For prompt-contrastive heads, the per-class prompts are encoded once
    with the *live* (not-yet-frozen) text tower; that's why this runs
    before ``apply_strategy``.
    """
    name = cfg.head.name
    if name == "linear":
        return build_head(
            "linear",
            embed_dim=adapter.embed_dim,
            num_classes=int(cfg.head.num_classes),
            bias=bool(cfg.head.get("bias", True)),
        )
    if name in ("prompt", "prompt_contrastive"):
        # Import lazily so the ImageNet-prompts module is only loaded when
        # actually building a prompt-contrastive head.
        from datasets.imagenet.imagenet_prompts import get_imagenet_classnames

        # Default to SigLIP's own zero-shot template ("This is a photo of {c}.",
        # lowercased at tokenization time), not OpenAI CLIP's "a photo of a {c}".
        prompt_template = str(cfg.head.get("prompt_template", "This is a photo of {c}."))
        classnames = get_imagenet_classnames(str(cfg.head.get("classnames", "openai")))
        prompts = [prompt_template.format(c=c) for c in classnames]
        text_features = adapter.encode_class_prompts(prompts)
        logit_scale, logit_bias = adapter.vlm.logit_calibration()
        return build_head(
            "prompt_contrastive",
            text_features=text_features,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            learn_scale_bias=bool(cfg.head.get("learn_scale_bias", False)),
        )
    raise ValueError(f"Unknown head '{name}'.")
