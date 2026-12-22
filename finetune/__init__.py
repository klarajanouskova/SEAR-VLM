"""Finetuning utilities for VLM backbones.

Three orthogonal axes, each its own subpackage / module:

- ``heads``    — what sits on top of the backbone (linear classifier vs.
  contrastive prompt classifier).
- ``losses``   — how predictions are scored (CLIP-style softmax CE vs.
  SigLIP-style sigmoid BCE).
- ``adapters`` — how parameters update (frozen backbone, full finetune, LoRA).

The trainer composes one choice from each axis. Adding a new head, loss, or
adapter only touches its own module.
"""
