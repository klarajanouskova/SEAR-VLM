"""Model-side glue: run the hierarchy-level probe over a crop val loader.

Shared by the standalone analysis script and the trainer's step-based
validation. Image and text encoding go through the finetune ``adapter`` (same
paths as :class:`~finetune.tasks.inbatch_contrastive.InBatchContrastiveTask`);
the WordNet resolution + concept-text encoding happen once and are cached in a
:class:`~evaluation.hierarchy.open_vocab.hier_levels.probe.ProbeBank` the caller
can reuse across eval passes.

Single-process assumption: the DataComp crop recipe runs on one GPU, so we
collect embeddings locally rather than gathering across ranks. The string crop
labels make a tensor all-gather awkward; if this is ever run under DDP, add an
``accelerator.gather_for_metrics`` on the embeddings and an object gather on the
labels.
"""
from __future__ import annotations

import numpy as np
import torch

from evaluation.hierarchy.open_vocab.hier_levels.probe import (
    ProbeBank, ProbeConfig, ProbeResult, build_probe_bank, score_image_embeddings,
)


def make_text_encoder(adapter):
    """Return ``list[str] -> np.ndarray`` over the frozen text tower."""
    def encode(prompts: list[str]) -> np.ndarray:
        feats = adapter.frozen_text_features(prompts)
        return feats.detach().float().cpu().numpy()
    return encode


@torch.no_grad()
def gather_image_embeddings(adapter, loader, accelerator) -> tuple[np.ndarray, list[str]]:
    """Encode every crop in ``loader`` -> (``[N, dim]`` embeddings, labels)."""
    embs: list[np.ndarray] = []
    labels: list[str] = []
    with accelerator.autocast():
        for batch in loader:
            feats = adapter(batch["pixel_values"])
            embs.append(feats.detach().float().cpu().numpy())
            labels.extend(batch["text_labels"])
    if not embs:
        return np.zeros((0, 0), dtype=np.float64), []
    return np.concatenate(embs, axis=0), labels


@torch.no_grad()
def probe_over_loader(
    adapter,
    loader,
    accelerator,
    probe_cfg: ProbeConfig,
    *,
    pbank: ProbeBank | None = None,
) -> tuple[ProbeResult, ProbeBank]:
    """One probe pass: encode crops, (build bank once), score per level.

    Pass ``pbank`` back in on later calls to skip WordNet resolution + concept
    encoding — only the image pass + matmul re-run.
    """
    image_emb, labels = gather_image_embeddings(adapter, loader, accelerator)
    if pbank is None:
        pbank = build_probe_bank(labels, make_text_encoder(adapter), probe_cfg)
    result = score_image_embeddings(image_emb, labels, pbank)
    return result, pbank
