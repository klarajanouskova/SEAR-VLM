"""OWL-style set-prediction matching and losses for dense detection.

DETR/OWL recipe, adapted to the two semantic variants of this project:

- :class:`HungarianMatcher` — one-to-one bipartite assignment between the
  ``P`` per-token predictions and the ``G`` ground-truth boxes of an image,
  minimising a weighted sum of a classification cost, the L1 box distance, and
  ``1 - GIoU``. The classification cost is supplied by the caller so the same
  matcher serves both variants: the *per-token* variant feeds per-token class
  probabilities; the *region-pool* variant (whose class scores are not
  available before pooling) feeds the per-token objectness probability.

- Loss functions (free functions, accelerator-agnostic — the task supplies the
  batch-level ``num_boxes`` normaliser, which is the *world-mean* box count
  under DDP, see :func:`finetune.dist_utils.reduce_num_boxes`; these functions
  only ever see the finished divisor):
    * :func:`geometry_losses` — objectness (sigmoid focal over all tokens) +
      L1 + GIoU (over matched pairs only).
    * :func:`classification_loss_per_token` — sigmoid focal over the full
      ``(P, Q)`` token×query grid (per-token variant), with matched tokens
      positive at their GT's query column and everything else negative
      (the OWL "federated" objective).
    * :func:`classification_loss_matched` — sigmoid focal over the
      ``(M, Q)`` matched-prediction×query grid (region-pool variant), where
      only matched predictions carry a pooled semantic feature.

All boxes are image-normalised cxcywh in ``[0, 1]`` (see
:mod:`finetune.losses.box_ops`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import sigmoid_focal_loss

from finetune.losses.box_ops import generalized_box_iou_cxcywh


class HungarianMatcher(nn.Module):
    """One-to-one matcher between per-token predictions and GT boxes.

    Args:
        w_class: weight on the (caller-supplied) classification cost.
        w_bbox:  weight on the L1 box distance.
        w_giou:  weight on ``1 - GIoU``.
    """

    def __init__(self, *, w_class: float = 1.0, w_bbox: float = 5.0, w_giou: float = 2.0):
        super().__init__()
        self.w_class = float(w_class)
        self.w_bbox = float(w_bbox)
        self.w_giou = float(w_giou)

    @torch.no_grad()
    def match_one(
        self,
        pred_boxes: torch.Tensor,
        gt_boxes: torch.Tensor,
        class_cost: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assign GT boxes to distinct predictions for ONE image.

        Args:
            pred_boxes: ``(P, 4)`` cxcywh predictions.
            gt_boxes:   ``(G, 4)`` cxcywh ground-truth boxes.
            class_cost: ``(P, G)`` classification cost (lower = better match);
                e.g. ``-prob`` of the GT's class under prediction ``p``.

        Returns:
            ``(pred_idx, gt_idx)`` long tensors of length ``G`` (empty when
            ``G == 0``): GT ``gt_idx[k]`` is matched to prediction
            ``pred_idx[k]``. ``pred_idx`` need not be sorted.
        """
        device = pred_boxes.device
        g = gt_boxes.shape[0]
        if g == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty
        l1 = torch.cdist(pred_boxes.float(), gt_boxes.float(), p=1)         # (P, G)
        giou = generalized_box_iou_cxcywh(pred_boxes.float(), gt_boxes.float())  # (P, G)
        cost = self.w_class * class_cost + self.w_bbox * l1 + self.w_giou * (1.0 - giou)
        cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
        pred_idx = torch.as_tensor(rows, dtype=torch.long, device=device)
        gt_idx = torch.as_tensor(cols, dtype=torch.long, device=device)
        return pred_idx, gt_idx


def geometry_losses(
    pred_boxes: torch.Tensor,
    objectness: torch.Tensor,
    gt_boxes: torch.Tensor,
    pred_idx: torch.Tensor,
    gt_idx: torch.Tensor,
    *,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    obj_target: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-image objectness + box (L1, GIoU) loss SUMS (caller normalises).

    Objectness is a sigmoid focal loss over **all** ``P`` tokens. By default the
    target is binary (1 for matched tokens, 0 otherwise — heavy foreground/
    background imbalance, hence focal). Pass ``obj_target`` (a ``(P,)`` tensor) to
    use a soft target instead: the OWL-style objectness that regresses matched
    tokens to their predicted GT-class score (stop-grad) and background to 0, so
    objectness tracks the semantic score rather than a hard label. L1 and GIoU
    are summed over the matched pairs only.

    Returns ``(loss_obj_sum, loss_l1_sum, loss_giou_sum)``; the box terms are
    zero when the image has no GT.
    """
    p = objectness.shape[0]
    if obj_target is None:
        obj_target = torch.zeros(p, device=objectness.device, dtype=objectness.dtype)
        if pred_idx.numel() > 0:
            obj_target[pred_idx] = 1.0
    loss_obj = sigmoid_focal_loss(
        objectness, obj_target, alpha=focal_alpha, gamma=focal_gamma, reduction="sum"
    )

    if gt_idx.numel() == 0:
        zero = pred_boxes.sum() * 0.0
        return loss_obj, zero, zero

    matched_pred = pred_boxes[pred_idx]      # (G, 4)
    matched_gt = gt_boxes[gt_idx]            # (G, 4)
    loss_l1 = F.l1_loss(matched_pred, matched_gt, reduction="sum")
    giou = generalized_box_iou_cxcywh(matched_pred, matched_gt)  # (G, G)
    loss_giou = (1.0 - giou.diag()).sum()
    return loss_obj, loss_l1, loss_giou


def classification_loss_per_token(
    class_logits: torch.Tensor,
    pred_idx: torch.Tensor,
    gt_query_idx: torch.Tensor,
    *,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Per-image sigmoid-focal classification SUM over the ``(P, Q)`` grid.

    Matched token ``pred_idx[k]`` is positive at query column
    ``gt_query_idx[k]``; every other ``(token, query)`` cell is negative. This
    is the OWL "federated" objective: background tokens are pushed to low
    probability for every query. Returns the focal-loss SUM (caller normalises
    by ``num_boxes``).
    """
    target = torch.zeros_like(class_logits)
    if pred_idx.numel() > 0:
        target[pred_idx, gt_query_idx] = 1.0
    return sigmoid_focal_loss(
        class_logits, target, alpha=focal_alpha, gamma=focal_gamma, reduction="sum"
    )


def classification_loss_matched(
    matched_logits: torch.Tensor,
    matched_query_idx: torch.Tensor,
    *,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Per-image sigmoid-focal classification SUM over matched preds ``(M, Q)``.

    Used by the region-pool variant: row ``k`` is the pooled semantic feature
    of matched prediction ``k`` scored against the ``Q`` queries, positive at
    its GT label's column ``matched_query_idx[k]``. Returns the focal-loss SUM
    (caller normalises by ``num_boxes``). Empty input -> a connected zero.
    """
    if matched_logits.numel() == 0:
        return matched_logits.sum() * 0.0
    target = torch.zeros_like(matched_logits)
    target[torch.arange(matched_logits.shape[0], device=matched_logits.device), matched_query_idx] = 1.0
    return sigmoid_focal_loss(
        matched_logits, target, alpha=focal_alpha, gamma=focal_gamma, reduction="sum"
    )
