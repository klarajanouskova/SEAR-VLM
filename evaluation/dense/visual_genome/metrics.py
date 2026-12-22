"""Scoring for the two VG-specific probes — pure metric math (no encoder, no I/O).

Object naming reuses ``region_recognition.metrics.RegionRecognitionMeter``
unchanged (that is the whole point: dev and test are scored by the same code).
The two meters here are the probes that protocol cannot express.
"""

from __future__ import annotations

import numpy as np
import torch


class AttributeMeter:
    """Attribute grounding: does the true adjective outrank its family siblings?

    The candidate set is ``"{attr} {noun}"`` over one family with the **noun held
    fixed** (``"red car"`` vs ``"blue car"`` vs ``"green car"``), so object
    identity is worth nothing and only attribute grounding scores. Chance is
    1/|family| — 1/15 for colour, 1/9 for material — and is reported alongside,
    because a model at chance here is a model with no attribute signal at all,
    which is not obvious from the accuracy number by itself.

    Tallied per family and micro-averaged across them.
    """

    def __init__(self) -> None:
        self.hits: dict[str, int] = {}
        self.totals: dict[str, int] = {}
        self.family_sizes: dict[str, int] = {}

    def update(
        self, logits: torch.Tensor, gt_idx: list[int], *, family: str, family_size: int,
    ) -> list[int]:
        """Score one family's regions in one image.

        Args:
            logits: ``(R, C)`` region × in-family candidate logits.
            gt_idx: length-``R`` true candidate column per region.
            family: family name (``"color"`` / ``"material"``).
            family_size: |candidates| — recorded for the chance baseline.

        Returns:
            Per-region argmax column (for viz).
        """
        if not gt_idx:
            return []
        gt_t = torch.tensor(gt_idx, device=logits.device)
        pred = logits.argmax(dim=-1)
        self.hits[family] = self.hits.get(family, 0) + int((pred == gt_t).sum().item())
        self.totals[family] = self.totals.get(family, 0) + len(gt_idx)
        self.family_sizes[family] = family_size
        return pred.tolist()

    def compute(self) -> dict[str, float]:
        m: dict[str, float] = {}
        for fam in sorted(self.totals):
            n = self.totals[fam]
            m[f"attr_top1_{fam}"] = self.hits[fam] / max(1, n)
            m[f"attr_n_{fam}"] = float(n)
            m[f"attr_chance_{fam}"] = 1.0 / max(1, self.family_sizes[fam])
        total = sum(self.totals.values())
        m["attr_top1"] = sum(self.hits.values()) / max(1, total)   # micro-average
        m["attr_n"] = float(total)
        return m


class CaptionRetrievalMeter:
    """Within-image region ↔ phrase retrieval over VG's human region descriptions.

    Each image is its own retrieval problem: ``n`` regions against *that image's*
    ``n`` phrases. The negatives are therefore the other regions of the same
    scene — the hardest and most relevant kind — and no vocabulary is needed.

    This is the one probe whose negatives are guaranteed sound: within one image
    the phrases are distinct (the builder deduplicates them) and each describes
    its own box, so the diagonal really is the only correct answer. Contrast the
    in-domain caption retrieval it superficially resembles, where a global matrix
    over thousands of regions makes every repeat of "a photo of person" a false
    negative against itself.

    Images with fewer than 2 regions are skipped (retrieval over one candidate is
    vacuous). ``chance`` is the mean of 1/n over scored images, so a top-1 at
    chance is immediately legible as no signal.
    """

    def __init__(self) -> None:
        self.i2t_top1 = 0
        self.i2t_top5 = 0
        self.t2i_top1 = 0
        self.n = 0
        self.n5 = 0
        self.n_images = 0
        self.chance: list[float] = []

    def update(self, logits: torch.Tensor) -> None:
        """Score one image. ``logits`` is ``(n, n)``: region × phrase, GT = diagonal."""
        n = int(logits.shape[0])
        if n < 2:
            return
        device = logits.device
        gt = torch.arange(n, device=device)

        self.i2t_top1 += int((logits.argmax(dim=-1) == gt).sum().item())   # region → phrase
        self.t2i_top1 += int((logits.argmax(dim=0) == gt).sum().item())    # phrase → region
        self.n += n
        if n > 5:
            top5 = logits.topk(5, dim=-1).indices
            self.i2t_top5 += int((top5 == gt.unsqueeze(-1)).any(dim=-1).sum().item())
            self.n5 += n
        self.n_images += 1
        self.chance.append(1.0 / n)

    def compute(self) -> dict[str, float]:
        m: dict[str, float] = {
            "caption_i2t_top1": self.i2t_top1 / max(1, self.n),
            "caption_t2i_top1": self.t2i_top1 / max(1, self.n),
            "caption_n_regions": float(self.n),
            "caption_n_images": float(self.n_images),
            "caption_chance": float(np.mean(self.chance)) if self.chance else 0.0,
        }
        if self.n5:
            m["caption_i2t_top5"] = self.i2t_top5 / self.n5
            m["caption_n_top5_regions"] = float(self.n5)
        return m
