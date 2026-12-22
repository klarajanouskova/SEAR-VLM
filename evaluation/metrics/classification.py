"""Classification metrics (torchmetrics ``Metric`` interface).

``RealAccuracy`` scores argmax predictions against *admissible label sets*
(ReaL protocol: ReImageNet reannotation, ObjectNet merged classes). Top-k
accuracy for plain single-label classification comes straight from
``torchmetrics.classification.MulticlassAccuracy``.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.classification import MulticlassAccuracy

from evaluation.metrics.multilabel import _validate


class RealAccuracy(Metric):
    """Top-1 ReaL accuracy over admissible label sets.

    ``update(scores, target)`` with ``scores`` float ``(B, C)`` and ``target``
    bool ``(B, C)`` where each row's set bits are the image's admissible
    labels (already expanded by any equivalence groups — the dataset's job).

    **Deviation from the standard ReaL protocol**: a row with **no**
    admissible label (ReImageNet category N) counts as *correct* in
    ``real_top1`` — there is no supervision to contradict the prediction.
    Beyer et al. / timm's ``RealLabelsImagenet`` instead *exclude* such rows
    from numerator and denominator, so ``real_top1`` is strictly inflated
    relative to published ReaL-style numbers. Counting-as-correct is the
    ReImageNet default protocol; ``real_top1_labeled`` is the standard
    ReaL convention (labeled rows only), emitted alongside so both are
    always available.

    Compute keys: ``real_top1``, ``real_top1_labeled``, ``real_n``,
    ``real_n_no_label`` (namespaced so the metric composes with ``Counts``
    without key collisions).
    """

    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("n_correct", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_no_label", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, scores: Tensor, target: Tensor) -> None:
        scores, target = _validate(scores, target)
        pred = scores.argmax(dim=1)
        no_label = ~target.any(dim=1)
        hit = target[torch.arange(target.shape[0], device=target.device), pred]
        self.n_correct += (hit | no_label).sum()
        self.n_total += target.shape[0]
        self.n_no_label += no_label.sum()

    def compute(self) -> dict[str, Tensor]:
        top1 = (
            self.n_correct / self.n_total if self.n_total > 0 else torch.zeros(())
        )
        # No-label rows always count correct, so subtracting them from both
        # sides yields exactly the standard-ReaL accuracy over labeled rows.
        n_labeled = self.n_total - self.n_no_label
        top1_labeled = (
            (self.n_correct - self.n_no_label) / n_labeled
            if n_labeled > 0 else torch.zeros(())
        )
        return {
            "real_top1": top1,
            "real_top1_labeled": top1_labeled,
            "real_n": self.n_total,
            "real_n_no_label": self.n_no_label,
        }


class _TopKAccuracy(Metric):
    """``MulticlassAccuracy(top_k=k)`` reporting under the ``top{k}`` key."""

    full_state_update = False

    def __init__(self, num_classes: int, k: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.k = int(k)
        self.acc = MulticlassAccuracy(num_classes=num_classes, top_k=self.k, average="micro")

    def update(self, scores: Tensor, target: Tensor) -> None:
        self.acc.update(scores, target)

    def compute(self) -> dict[str, Tensor]:
        return {f"top{self.k}": self.acc.compute()}

    def reset(self) -> None:
        super().reset()
        self.acc.reset()


def topk_accuracy_collection(
    *, num_classes: int, ks: Sequence[int] = (1, 5), **kwargs
) -> dict[str, Metric]:
    """One ``top{k}`` accuracy metric per k (e.g. ``top1``, ``top5``)."""
    return {f"top{int(k)}": _TopKAccuracy(num_classes, int(k), **kwargs) for k in ks}
