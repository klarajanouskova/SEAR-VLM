"""Benchmark vocabularies (vendored TextRegion class lists) + text embedding.

The ``cls_*.txt`` files under ``vocab/`` are verbatim copies from the official
TextRegion repo (see ``vocab/PROVENANCE.md``) so class names cannot silently
diverge from the published benchmark tables. Format (TextRegion
``get_cls_idx``): one class per line; a line may hold several synonym queries
separated by ``"; "`` that map to the same class index — used by
``coco_object``, whose first line is the multi-synonym *background* class.

Text-side convention (documented deviation from TextRegion): TextRegion
ensembles the 80 OpenAI ImageNet templates; this repo's zero-shot convention
is the single SigLIP template ``"This is a photo of {}."`` (lowercased inside
``models.siglip2.tokenize_text``). All three protocols use
:data:`PROMPT_TEMPLATE` so our runs and internal baselines stay comparable
with each other; cross-paper comparisons should note the template difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

_VOCAB_DIR = Path(__file__).parent / "vocab"

# The ONE template used by every ovseg protocol (repo zero-shot convention).
PROMPT_TEMPLATE = "This is a photo of {}."


@dataclass(frozen=True)
class BenchmarkVocab:
    """One benchmark's class vocabulary.

    Args:
        name: benchmark key (``cocostuff`` / ``coco_object``).
        class_names: one display name per class (first synonym), length C.
        query_words: flat query list (synonyms expanded), length Q >= C.
        query_idx: class index of each query, length Q.
        has_background: class 0 is a background class (COCO-Object / VOC-21) —
            drives the ``prob_thd`` low-confidence → background reassignment.
    """

    name: str
    class_names: tuple[str, ...]
    query_words: tuple[str, ...]
    query_idx: tuple[int, ...]
    has_background: bool

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


# benchmark key -> (vendored file, expected class count, has_background).
_VOCAB_FILES: dict[str, tuple[str, int, bool]] = {
    "cocostuff": ("cls_coco_stuff.txt", 171, False),
    "coco_object": ("cls_coco_object.txt", 81, True),
}


def load_vocab(benchmark: str) -> BenchmarkVocab:
    """Parse the vendored class list of one benchmark (fail-fast on drift)."""
    if benchmark not in _VOCAB_FILES:
        raise ValueError(
            f"unknown semseg benchmark {benchmark!r}; known: {sorted(_VOCAB_FILES)}"
        )
    fname, expected, has_bg = _VOCAB_FILES[benchmark]
    path = _VOCAB_DIR / fname
    lines = path.read_text().splitlines()
    class_names: list[str] = []
    query_words: list[str] = []
    query_idx: list[int] = []
    for idx, line in enumerate(lines):
        names = [n.strip() for n in line.split("; ") if n.strip()]
        if not names:
            raise ValueError(f"{path}: empty class line {idx}")
        class_names.append(names[0])
        query_words += names
        query_idx += [idx] * len(names)
    if len(class_names) != expected:
        raise ValueError(
            f"{path}: expected {expected} classes, parsed {len(class_names)} — "
            "vendored vocabulary file drifted (see vocab/PROVENANCE.md)."
        )
    return BenchmarkVocab(
        name=benchmark,
        class_names=tuple(class_names),
        query_words=tuple(query_words),
        query_idx=tuple(query_idx),
        has_background=has_bg,
    )


def encode_queries(encoder, vocab: BenchmarkVocab, emb=None) -> torch.Tensor:
    """Encode every query word through :data:`PROMPT_TEMPLATE` → ``(Q, D)`` raw.

    Args:
        encoder: a dense-benchmark encoder (``text_features``).
        vocab: the benchmark vocabulary.
        emb: optional memoized embedder (``evaluation.dense.cache.text_embedder``)
            — pass it so repeated tasks on one benchmark reuse embeddings.
    """
    prompts = [PROMPT_TEMPLATE.format(w) for w in vocab.query_words]
    if emb is not None:
        return emb(prompts)
    return encoder.text_features(prompts)


def collapse_queries_to_classes(
    query_scores: torch.Tensor, vocab: BenchmarkVocab, mode: str = "max"
) -> torch.Tensor:
    """Collapse per-query scores ``(..., Q)`` to per-class scores ``(..., C)``.

    ``mode="max"`` mirrors TextRegion's background handling (the background
    score is the max over its synonym queries); single-query classes pass
    through unchanged.
    """
    if len(vocab.query_words) == vocab.num_classes:
        return query_scores
    if mode != "max":
        raise ValueError(f"unsupported collapse mode {mode!r}")
    out = query_scores.new_full((*query_scores.shape[:-1], vocab.num_classes), -torch.inf)
    idx = torch.tensor(vocab.query_idx, device=query_scores.device)
    for c in range(vocab.num_classes):
        cols = (idx == c).nonzero(as_tuple=True)[0]
        out[..., c] = query_scores[..., cols].max(dim=-1).values
    return out
