"""Region-recognition scoring — pure metric math (no encoder / no I/O).

Kept separate from ``runner.py`` (which owns the encoder forwards, candidate-set
construction, and viz) so the scoring is a small testable unit, matching the
``<task>/metrics.py`` + ``<task>/runner.py`` split used across the package.

For each GT region the runner produces ``logits`` (region × per-image candidate
set); :class:`RegionRecognitionMeter` tracks top-1 / top-5 accuracy and the
hard-negative outranking rate across all regions of one encoder.
"""
from __future__ import annotations

import numpy as np
import torch


class RegionRecognitionMeter:
    """Accumulate region-recognition tallies for ONE encoder across images.

    ``top-5`` is counted only over regions whose candidate set has more than 5
    labels: with ``C <= 5`` every region trivially hits ~1.0, which would inflate
    the mean and make SACo cells incomparable to COCO's 80-way top-5.

    On a predicted ``region_source`` (a ``localized`` flag is passed) there are
    THREE top-1 numbers, and they are not interchangeable — see ``__init__``:
    ``region_top1`` (GT-fallback contaminated), ``region_top1_strict`` (miss =
    wrong; the one comparable to ``detector_recognition``'s ``top1``) and
    ``region_top1_among_localized`` (classification error only; the counterpart
    of ``acc_among_localized``).
    """

    def __init__(self) -> None:
        self.n = 0
        self.top1 = 0
        self.top5 = 0
        self.n5 = 0
        self.neg_outrank = 0
        self.neg_regions = 0
        self.cand_sizes: list[int] = []
        # Per-class tallies for the CLIPSelf-style macro mAcc (mean of per-class
        # accuracies — SFF-CLIP / CLIPSelf report THIS, not the micro top-1, on
        # COCO-panoptic). Keyed by the region's canonical label; filled only when
        # a caller passes `labels` to update(). {label: [n, top1, n5, top5]}.
        self._per_class: dict[str, list[int]] = {}
        # top1_localized/n_localized drive BOTH localization-aware metrics — same
        # numerator (a top-1 hit on an instance the region_source actually
        # matched), different denominators:
        #   region_top1_among_localized = top1_localized / n_localized
        #       top-1 restricted to the localized instances (excludes the
        #       fallback-to-GT ones) — the classification-only view, comparable to
        #       detector_recognition's acc_among_localized.
        #   region_top1_strict         = top1_localized / n
        #       top-1 over ALL scored instances with a localization miss counted
        #       as WRONG — the end-to-end view, and the ONLY one comparable to
        #       detector_recognition's top1 (which is strict in exactly this way).
        # Both are tracked only when a caller passes `localized` (i.e.
        # region_source != "gt"; see runner.py).
        self.top1_localized = 0
        self.n_localized = 0
        self._tracks_localization = False

    def note_candidates(self, n_cand: int) -> None:
        """Record one image's candidate-set size (for ``avg_candidates``)."""
        self.cand_sizes.append(int(n_cand))

    def update(
        self, logits: torch.Tensor, gt_idx: list[list[int]], *, neg_cols: list[int],
        localized: list[bool] | None = None, labels: list[str] | None = None,
    ) -> list[int]:
        """Score one image's regions and return the top-1 predicted columns.

        Args:
            logits: ``(R, C)`` region × candidate similarity logits.
            gt_idx: length-``R`` list of ADMISSIBLE candidate columns per region
                — a region is correct iff the model's top-1/top-5 columns
                intersect its admissible set (the ReaL-style "any of these labels
                counts as correct" rule). Single-name datasets (COCO, SACo-Gold)
                pass a singleton list per region; only ReImageNet's loader
                populates a box's ``extra_labels`` (co-occurring / equivalent
                labels), so everywhere else ``gt_idx[i]`` is a singleton and the
                multi-label admission is a no-op.
            neg_cols: candidate columns that are hard negatives (may be empty).
                The check uses the BEST admissible column, so a negative
                "outranks the truth" only if it beats every correct name.
            localized: length-``R`` "this region's source actually matched a
                detection" flags (``None`` when the region source is ``"gt"``,
                where the concept doesn't apply). Drives
                ``region_top1_among_localized`` / ``region_top1_strict`` /
                ``n_localized_regions``.
            labels: length-``R`` canonical label per region. Optional; when
                given, per-class tallies accumulate and ``compute()`` also
                reports ``region_top1_macro`` / ``region_top5_macro`` — the
                CLIPSelf "mAcc" convention (unweighted mean of per-class
                accuracies), which the COCO-panoptic benchmark quotes.

        Returns:
            The per-region ``argmax`` candidate column (the runner turns these
            into human-readable viz predictions).
        """
        r = len(gt_idx)
        if r == 0:
            return []
        device = logits.device
        n_cand = int(logits.shape[-1])
        k = min(5, n_cand)
        topk_list = logits.topk(k, dim=-1).indices.tolist()  # (R, k)
        hit1 = [topk_list[i][0] in gt_idx[i] for i in range(r)]
        self.top1 += sum(hit1)
        self.n += r
        if localized is not None:
            self._tracks_localization = True
            self.n_localized += sum(bool(x) for x in localized)
            self.top1_localized += sum(1 for i in range(r) if localized[i] and hit1[i])
        hit5: list[bool] | None = None
        if n_cand > 5:
            hit5 = [any(c in gt_idx[i] for c in topk_list[i]) for i in range(r)]
            self.top5 += sum(hit5)
            self.n5 += r
        if labels is not None:
            for i in range(r):
                tally = self._per_class.setdefault(labels[i], [0, 0, 0, 0])
                tally[0] += 1
                tally[1] += int(hit1[i])
                if hit5 is not None:
                    tally[2] += 1
                    tally[3] += int(hit5[i])
        if neg_cols:
            # Best admissible column per region — a hard negative only "outranks
            # the truth" if it beats ALL of the region's correct names.
            true_scores = torch.tensor(
                [logits[i, gt_idx[i]].max().item() for i in range(r)], device=device,
            )
            neg_scores = logits[:, neg_cols]                            # (R, n_neg)
            self.neg_outrank += int((neg_scores > true_scores.unsqueeze(1)).any(dim=1).sum().item())
            self.neg_regions += r
        return logits.argmax(dim=-1).tolist()

    def compute(self) -> dict[str, float]:
        """Flatten the tallies into the reported ``{metric: value}`` dict."""
        m: dict[str, float] = {
            "region_top1": self.top1 / max(1, self.n),
            "n_regions": float(self.n),
            "avg_candidates": float(np.mean(self.cand_sizes)) if self.cand_sizes else 0.0,
        }
        if self.n5:
            m["region_top5"] = self.top5 / self.n5
            m["n_top5_regions"] = float(self.n5)
        if self.neg_regions:
            m["neg_outrank_rate"] = self.neg_outrank / self.neg_regions
        if self._per_class:
            # CLIPSelf mAcc: unweighted mean of per-class accuracies over the
            # classes that HAVE regions (their _macc skips empty classes too).
            per1 = [t[1] / t[0] for t in self._per_class.values() if t[0]]
            m["region_top1_macro"] = sum(per1) / len(per1)
            m["n_classes_scored"] = float(len(per1))
            per5 = [t[3] / t[2] for t in self._per_class.values() if t[2]]
            if per5:
                m["region_top5_macro"] = sum(per5) / len(per5)
        if self._tracks_localization:
            m["region_top1_among_localized"] = self.top1_localized / max(1, self.n_localized)
            # Same numerator, denominator = ALL scored regions: a localization
            # miss is WRONG, whatever the GT-fallback pooling happened to
            # predict. This — not region_top1 — is what detector_recognition's
            # `top1` is comparable to.
            m["region_top1_strict"] = self.top1_localized / max(1, self.n)
            m["n_localized_regions"] = float(self.n_localized)
        return m
