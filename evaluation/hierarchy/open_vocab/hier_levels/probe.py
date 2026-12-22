"""Orchestrate the hierarchy-level probe: resolve -> bank -> encode -> score.

This is the model-facing glue, but the model is injected as an ``encode_text``
callable (``list[str] -> [n, dim] array``), so the orchestration is unit-testable
with a fake encoder and shared by both the standalone analysis script and the
trainer's step-based validation.

Caching contract: :func:`build_probe_bank` runs the WordNet
resolution and concept-text encoding **once**; :func:`score_image_embeddings`
is the per-eval hot path and touches no WordNet — only a matmul against the
cached bank embeddings + dict lookups.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError

from evaluation.hierarchy.open_vocab.hier_levels.resolve import (
    HierEntry, ResolveStats, resolve_label_hierarchy,
)
from evaluation.hierarchy.open_vocab.hier_levels.scoring import (
    ConceptBank, LevelStats, PathStats, build_concept_bank,
    score_crop_paths, score_global_levels,
)

#: Very broad WordNet nodes that carry little discriminative signal for SigLIP;
#: dropped by default so they don't flatten the softmax.
DEFAULT_DROP_SYNSETS: tuple[str, ...] = (
    "entity.n.01",
    "physical_entity.n.01",
    "abstraction.n.06",
    "object.n.01",
    "whole.n.02",
    "thing.n.12",
    "matter.n.03",
)


@dataclass(frozen=True, slots=True)
class ProbeConfig:
    min_depth: int = 0
    drop_synsets: tuple[str, ...] = DEFAULT_DROP_SYNSETS
    max_rungs: int | None = None
    prompt_template: str = "a photo of {label}"


@dataclass(slots=True)
class ProbeBank:
    """Everything precomputed once and reused for every eval pass."""

    entries: dict[str, HierEntry]
    resolve_stats: ResolveStats
    bank: ConceptBank
    concept_emb: np.ndarray            # [n_concepts, dim], L2-normalized
    prompts: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    resolve_stats: ResolveStats
    level_stats: list[LevelStats]
    path_stats: PathStats
    bank_size: int
    n_crops_scored: int


def synset_to_text(synset_name: str) -> str:
    """Synset name -> a human prompt token (primary lemma, underscores -> spaces)."""
    try:
        lemma = wn.synset(synset_name).lemmas()[0].name()
    except (WordNetError, IndexError):  # unknown/malformed synset or no lemmas
        lemma = synset_name.split(".")[0]
    return lemma.replace("_", " ")


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def build_probe_bank(
    labels,
    encode_text: Callable[[list[str]], np.ndarray],
    cfg: ProbeConfig,
) -> ProbeBank:
    """Resolve the label vocabulary and encode the concept bank — ONCE.

    ``encode_text`` maps a list of prompt strings to an ``[n, dim]`` array (the
    frozen SigLIP text tower). The returned bank holds L2-normalized concept
    embeddings ready for cosine scoring.
    """
    entries, rstats = resolve_label_hierarchy(
        labels,
        min_depth=cfg.min_depth,
        drop_synsets=cfg.drop_synsets,
        max_rungs=cfg.max_rungs,
    )
    bank = build_concept_bank(entries)
    prompts = [cfg.prompt_template.format(label=synset_to_text(n)) for n in bank.names]
    concept_emb = _l2(np.asarray(encode_text(prompts), dtype=np.float64))
    return ProbeBank(
        entries=entries,
        resolve_stats=rstats,
        bank=bank,
        concept_emb=concept_emb,
        prompts=tuple(prompts),
    )


def score_image_embeddings(
    image_emb: np.ndarray,
    crop_labels: list[str],
    pbank: ProbeBank,
) -> ProbeResult:
    """Per-eval hot path: cosine sims against the cached bank -> per-level stats.

    No WordNet here — only a matmul + the cached ``entries``/``bank`` lookups.
    """
    img = _l2(np.asarray(image_emb, dtype=np.float64))
    sims = img @ pbank.concept_emb.T  # cosine, [n_crops, n_concepts]
    level_stats = score_global_levels(sims, crop_labels, pbank.entries, pbank.bank)
    path_stats = score_crop_paths(sims, crop_labels, pbank.entries, pbank.bank)
    n_scored = sum(
        1 for lab in crop_labels
        if (e := pbank.entries.get(lab)) is not None and e.chain
    )
    return ProbeResult(
        resolve_stats=pbank.resolve_stats,
        level_stats=level_stats,
        path_stats=path_stats,
        bank_size=len(pbank.bank.names),
        n_crops_scored=n_scored,
    )


def result_to_scalars(result: ProbeResult) -> dict[str, float]:
    """Flatten a ProbeResult into ``val/hier_*`` scalars for tracker logging."""
    out: dict[str, float] = {
        "val/hier_unmapped_rate": result.resolve_stats.unmapped_rate,
        "val/hier_expected_depth": result.path_stats.mean_expected_depth,
        "val/hier_bank_size": float(result.bank_size),
    }
    for ls in result.level_stats:
        out[f"val/hier_acc_L{ls.level}"] = ls.top1_acc
        out[f"val/hier_gtprob_L{ls.level}"] = ls.mean_gt_prob
    return out
