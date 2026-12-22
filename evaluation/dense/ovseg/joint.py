"""Threshold-free joint COCO thing/stuff classification and mask fusion.

SAM proposals are classified in the COCO-Stuff-171 vocabulary.  The same
prediction is evaluated in two label spaces: COCO-Stuff keeps all 171 labels,
while COCO-Object maps the 80 thing labels to ``1..80`` and every stuff label
to background ``0``.  No absolute cosine/probability threshold is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.dense.ovseg.vocab import BenchmarkVocab, collapse_queries_to_classes


COCO_THING_CLASSES = 80
COCO_STUFF_CLASSES = 91
COCO_JOINT_CLASSES = COCO_THING_CLASSES + COCO_STUFF_CLASSES


@dataclass(frozen=True)
class JointFusionResult:
    """Joint semantic prediction plus proposal-level diagnostics."""

    joint_map: np.ndarray
    owner_map: np.ndarray
    region_class: np.ndarray
    region_cosine: np.ndarray
    region_evidence: np.ndarray
    covered: np.ndarray


def encode_prompt_ensemble(
    encoder,
    vocab: BenchmarkVocab,
    templates: tuple[str, ...],
    embedder=None,
) -> torch.Tensor:
    """Encode Q vocabulary queries with a normalized prompt-template ensemble.

    Each template must contain exactly one ``{}`` replacement field. Template
    embeddings are normalized, averaged per query, and normalized again.  The
    returned ``(Q, D)`` tensor remains query-level so synonyms can subsequently
    be collapsed with :func:`collapse_queries_to_classes`.
    """
    if not templates:
        raise ValueError("at least one text prompt template is required")
    for template in templates:
        if template.count("{}") != 1:
            raise ValueError(
                f"prompt template must contain exactly one '{{}}': {template!r}"
            )
    prompts = [
        template.format(query)
        for query in vocab.query_words
        for template in templates
    ]
    raw = embedder(prompts) if embedder is not None else encoder.text_features(prompts)
    raw = F.normalize(raw.float(), dim=-1)
    query_features = raw.reshape(len(vocab.query_words), len(templates), -1).mean(dim=1)
    return F.normalize(query_features, dim=-1)


def joint_class_scores(
    region_features: torch.Tensor,
    query_features: torch.Tensor,
    vocab: BenchmarkVocab,
) -> torch.Tensor:
    """Cosine similarities ``(R, C)`` for normalized region/query features."""
    if vocab.num_classes != COCO_JOINT_CLASSES:
        raise ValueError(
            f"joint classification requires {COCO_JOINT_CLASSES} classes, "
            f"got {vocab.num_classes} from {vocab.name!r}"
        )
    if query_features.shape[0] != len(vocab.query_words):
        raise ValueError(
            f"{query_features.shape[0]} query features for "
            f"{len(vocab.query_words)} vocabulary queries"
        )
    region_features = F.normalize(region_features.float(), dim=-1)
    query_features = F.normalize(query_features.float(), dim=-1)
    return collapse_queries_to_classes(region_features @ query_features.T, vocab)


def quality_weighted_max_fusion(
    region_scores: torch.Tensor,
    region_masks: list[np.ndarray],
    proposal_quality: np.ndarray,
    out_hw: tuple[int, int],
    *,
    quality_weight: float,
) -> JointFusionResult:
    """Resolve overlapping masks by semantic evidence plus SAM mask quality.

    For proposal ``r`` the winning semantic class and cosine are computed once.
    Its overlap evidence is

    ``max_class_cosine + quality_weight * log(clamp(SAM proposal quality))``.

    Every pixel is owned by its covering proposal with maximum evidence. This is
    algebraically equivalent to taking ``argmax_c max_r`` of proposal-level
    class scores because each proposal applies a spatially constant score to its
    mask.  Uncovered pixels are ``-1`` in both ``joint_map`` and ``owner_map``.
    """
    h, w = out_hw
    n_regions, n_classes = region_scores.shape
    if n_classes != COCO_JOINT_CLASSES:
        raise ValueError(
            f"expected {COCO_JOINT_CLASSES} joint class columns, got {n_classes}"
        )
    if n_regions != len(region_masks):
        raise ValueError(f"{n_regions} score rows vs {len(region_masks)} masks")
    quality = np.asarray(proposal_quality, dtype=np.float32)
    if quality.shape != (n_regions,):
        raise ValueError(f"proposal quality shape {quality.shape} vs {(n_regions,)}")
    if not np.isfinite(quality_weight):
        raise ValueError(f"quality_weight must be finite, got {quality_weight}")

    cosine, class_idx = region_scores.detach().float().cpu().max(dim=-1)
    region_class = class_idx.numpy().astype(np.int32)
    region_cosine = cosine.numpy().astype(np.float32)
    safe_quality = np.clip(quality, 1e-6, 1.0)
    region_evidence = region_cosine + float(quality_weight) * np.log(safe_quality)

    best = np.full((h, w), -np.inf, dtype=np.float32)
    owner = np.full((h, w), -1, dtype=np.int32)
    # Stable descending-area secondary ordering makes exact evidence ties favor
    # smaller, more specific proposals (they are visited later and use >=).
    areas: list[int] = []
    for mask in region_masks:
        if mask.shape != (h, w):
            raise ValueError(f"mask {mask.shape} vs output {(h, w)}")
        areas.append(int(mask.sum()))
    for index in sorted(range(n_regions), key=lambda i: areas[i], reverse=True):
        mask = region_masks[index]
        wins = mask & (region_evidence[index] >= best)
        best[wins] = region_evidence[index]
        owner[wins] = index

    joint = np.full((h, w), -1, dtype=np.int32)
    covered = owner >= 0
    joint[covered] = region_class[owner[covered]]
    return JointFusionResult(
        joint_map=joint,
        owner_map=owner,
        region_class=region_class,
        region_cosine=region_cosine,
        region_evidence=region_evidence,
        covered=covered,
    )


def joint_to_benchmark(joint_map: np.ndarray, benchmark: str) -> np.ndarray:
    """Map a COCO-Stuff-171 prediction to one benchmark's label space."""
    joint = np.asarray(joint_map)
    valid = joint >= 0
    if np.any(joint[valid] >= COCO_JOINT_CLASSES):
        raise ValueError("joint map contains a label outside [0, 171)")
    if benchmark == "cocostuff":
        return joint.astype(np.int32, copy=True)
    if benchmark == "coco_object":
        # COCO-Object: background=0; COCO thing rank 0..79 -> label 1..80;
        # all 91 stuff winners and uncovered pixels -> background.
        out = np.zeros(joint.shape, dtype=np.int32)
        thing = valid & (joint < COCO_THING_CLASSES)
        out[thing] = joint[thing].astype(np.int32) + 1
        return out
    raise ValueError(
        f"unsupported joint COCO benchmark {benchmark!r}; "
        "expected 'cocostuff' or 'coco_object'"
    )
