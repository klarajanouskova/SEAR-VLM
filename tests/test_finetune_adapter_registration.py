"""Regression tests for FinetuneAdapter backbone registration."""

from __future__ import annotations

import torch
import torch.nn as nn

from finetune.optim import trainable_params
from models.base_vlm import BaseVLM
from models.finetune_adapter import FinetuneAdapter


class _DummyVLM(BaseVLM):
    def __init__(self):
        self.model = nn.Linear(2, 2)

    def encode_image(self, image):
        raise NotImplementedError

    def encode_text(self, text: str):
        raise NotImplementedError

    def get_patch_tokens(self, image):
        raise NotImplementedError

    def encode_region(self, patch_tokens: torch.Tensor, indices: list[int]):
        raise NotImplementedError

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        raise NotImplementedError

    @property
    def patch_size(self) -> int:
        return 1

    @property
    def image_size(self) -> int:
        return 2


class _DummyAdapter(FinetuneAdapter):
    @property
    def embed_dim(self) -> int:
        return 2

    @property
    def lora_target_modules(self) -> list[str]:
        return []

    def image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vlm.model(pixel_values)

    def encode_class_prompts(self, prompts: list[str]) -> torch.Tensor:
        return torch.zeros(len(prompts), self.embed_dim)

    def _vision_tower(self) -> nn.Module:
        return self.vlm.model


def test_finetune_adapter_registers_backbone_module():
    adapter = _DummyAdapter(_DummyVLM())

    named_params = dict(adapter.named_parameters())
    assert named_params["backbone.weight"] is adapter.vlm.model.weight
    assert named_params["backbone.bias"] is adapter.vlm.model.bias

    trainable_ids = {id(p) for p in trainable_params(adapter)}
    assert id(adapter.vlm.model.weight) in trainable_ids
    assert id(adapter.vlm.model.bias) in trainable_ids

    state = adapter.state_dict()
    assert "backbone.weight" in state
    assert "backbone.bias" in state

    adapter.to(dtype=torch.float64)
    assert adapter.vlm.model.weight.dtype is torch.float64
