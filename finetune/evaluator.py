"""Validation-time metrics, DDP-correct by construction.

All helpers gather across ranks via ``accelerator.gather_for_metrics``
(for fixed-shape tensors) or ``accelerator.gather`` (for variable-shape
ones), then compute the metric on the gathered set on each rank. This
mirrors what tasks are expected to call from their ``evaluate(...)``
methods so the cross-rank aggregation logic lives in one place.

``gather_for_metrics`` is the cheap path: it trims the duplicate samples
that ``DistributedSampler`` inserts when ``len(val_set)`` isn't divisible
by ``world_size * batch_size``. Without that trim, accuracy is slightly
inflated. Without ``drop_last=True``, in-batch retrieval is *more* than
slightly inflated — the duplicates become ambiguous positives in the
similarity matrix.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader


@dataclass
class EvalResult:
    top1: float
    top5: float
    n: int


@torch.no_grad()
def gathered_accuracy(
    model: torch.nn.Module,
    head: torch.nn.Module,
    dataloader: DataLoader,
    accelerator: Accelerator,
) -> EvalResult:
    """Top-1 / top-5 accuracy gathered across DDP ranks.

    ``model`` maps ``pixel_values`` to features ``(B, D)``; ``head`` maps
    features to logits ``(B, C)``. Both are typically the objects returned
    by ``accelerator.prepare(...)``.

    Aggregation: gather ``(logits, labels)`` across ranks (which trims the
    duplicate-padded samples ``DistributedSampler`` may have added) and
    compute the metric on the trimmed set on each rank.
    """
    model.eval()
    head.eval()

    n_correct_top1 = torch.tensor(0, device=accelerator.device, dtype=torch.long)
    n_correct_top5 = torch.tensor(0, device=accelerator.device, dtype=torch.long)
    n_total = torch.tensor(0, device=accelerator.device, dtype=torch.long)

    for batch in dataloader:
        features = model(batch["pixel_values"])
        logits = head(features)
        labels = batch["label"]

        logits, labels = accelerator.gather_for_metrics((logits, labels))

        top5 = logits.topk(5, dim=-1).indices
        top1 = top5[:, :1]
        n_correct_top1 += (top1 == labels.unsqueeze(-1)).any(dim=-1).sum()
        n_correct_top5 += (top5 == labels.unsqueeze(-1)).any(dim=-1).sum()
        n_total += labels.numel()

    n = n_total.item()
    return EvalResult(
        top1=n_correct_top1.item() / max(1, n),
        top5=n_correct_top5.item() / max(1, n),
        n=n,
    )


@torch.no_grad()
def inbatch_retrieval(
    encode_image,
    encode_text,
    scaler: torch.nn.Module,
    loss_fn: torch.nn.Module,
    dataloader: DataLoader,
    accelerator: Accelerator,
    *,
    chunk_size: int = 1024,
    label_fn=None,
    return_features: bool = False,
    replicated: bool = False,
) -> dict[str, float]:
    """Gathered-global in-batch retrieval (image↔text) metrics.

    ``replicated=True`` is the DDP mode: the caller guarantees every rank
    iterates the **same, full** (unsharded) val loader, so all cross-rank
    collectives are skipped — no ``accelerator.gather`` (it would duplicate
    every embedding in the global matrix and corrupt ranks/recalls) and no
    loss reduce (the per-rank sums are already identical). Each rank computes
    the complete metric set redundantly; results are rank-identical by
    construction, which keeps the trainer's checkpoint decisions in sync.
    Variable per-batch feature counts and group-skipping are then safe — no
    NCCL collective ever sees them.

    Per Q3(a) in the refactor plan: rather than computing per-rank-batch
    retrieval (which is what the old bespoke `_evaluate` did and which gets
    corrupted under DDP padding), we gather all image/text features across
    ranks and the whole val set, then evaluate retrieval on one global
    similarity matrix. The diagonal is the only set of positives.

    The val loader **must** be constructed with ``drop_last=True``: any
    repeated samples (duplicated by ``DistributedSampler`` padding) would
    appear at off-diagonal positions in the global matrix and be falsely
    counted as negatives.

    Args:
        encode_image:  callable ``(batch) -> img_features (B, D)``. Receives
            the raw batch dict; typically the task's image-feature path.
        encode_text:   callable ``(batch) -> txt_features (B, D)``. Typically
            wraps ``adapter.frozen_text_features(batch['text_labels'])``.
        scaler:        ``ContrastiveScaler``-shaped module mapping
            ``(img, txt)`` to an ``(N, N)`` logit matrix; here we only use
            its ``logit_scale`` / ``logit_bias`` for the global matrix.
        loss_fn:       the same in-batch loss used at train time. **Called
            as ``loss_fn(logits)`` with no extra args** — soft_match
            ``text_keys`` are not threaded through; ``val/loss`` is
            therefore the diagonal-positives loss even when
            ``soft_match=True`` is configured for training. This makes
            train and val loss numerically incomparable but val_loss is
            still a stable monotonic monitor metric.
        dataloader:    val loader, drop_last=True.
        accelerator:   the Accelerator owning the run.
        chunk_size:    rows-per-chunk when computing the global retrieval
            matrix to bound peak memory. ``N × chunk_size`` is the working
            set; 1024 is a good default for ImageNet-val-sized N (≈50 k).
        label_fn:      optional ``(batch) -> list[str]``; when given, the
            per-batch labels are collected (rank-local, in loader order) and
            returned for downstream reuse (e.g. the hierarchy probe), so the
            crop images need not be re-encoded a second time.
        return_features: when True, also return the rank-local **raw**
            (pre-normalization) image features and the collected labels, as
            ``(metrics, img_features_local, labels)``. The features are the same
            tensor the loss/retrieval used — identical to a fresh
            ``adapter(pixel_values)`` pass — so a caller can score them directly
            instead of re-encoding.

    Returns:
        ``{val/loss, val/i2t_top1, val/i2t_top5, val/t2i_top1, val/n}``; or
        ``(metrics, img_features_local, labels)`` when ``return_features=True``.
    """
    sum_loss = torch.zeros((), device=accelerator.device)
    n_batches = torch.zeros((), device=accelerator.device, dtype=torch.long)

    gathered_img: list[torch.Tensor] = []
    gathered_txt: list[torch.Tensor] = []
    local_img: list[torch.Tensor] = []   # rank-local raw features (for reuse)
    labels: list = []

    for batch in dataloader:
        img_f = encode_image(batch).contiguous()
        txt_f = encode_text(batch).contiguous()

        # Per-batch loss (matches training-time semantics). Note: this is a
        # mean over batches; for crop/region eval the pair count varies per
        # batch, so batches with fewer pairs weigh slightly more than exact
        # per-sample weighting would give. Stable as a monitor; don't compare
        # absolute values across eval_batch_size settings.
        logits_local = scaler(img_f, txt_f)
        sum_loss = sum_loss + loss_fn(logits_local).detach()
        n_batches = n_batches + 1

        if return_features:
            local_img.append(img_f.detach())
            if label_fn is not None:
                labels.extend(label_fn(batch))

        # Gather features to every rank so each rank can build the global
        # matrix locally (avoids a single-rank bottleneck on the matmul).
        # In replicated mode every rank already holds the full set — gathering
        # would duplicate each embedding world_size times.
        if replicated:
            gathered_img.append(img_f)
            gathered_txt.append(txt_f)
        else:
            gathered_img.append(accelerator.gather(img_f))
            gathered_txt.append(accelerator.gather(txt_f))

    if not replicated:
        sum_loss = accelerator.reduce(sum_loss, reduction="sum")
        n_batches = accelerator.reduce(n_batches, reduction="sum")
    total_batches = max(1, int(n_batches.item()))
    val_loss = (sum_loss / total_batches).item()

    img_all = torch.cat(gathered_img, dim=0)
    txt_all = torch.cat(gathered_txt, dim=0)
    n = img_all.shape[0]

    img_n = torch.nn.functional.normalize(img_all, dim=-1)
    txt_n = torch.nn.functional.normalize(txt_all, dim=-1)

    n_i2t_top1 = n_i2t_top5 = n_t2i_top1 = 0
    k = min(5, n)
    # Image→text: chunk rows of the similarity matrix to bound memory.
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = img_n[start:end] @ txt_n.T          # (chunk, n)
        topk = sims.topk(k, dim=-1).indices         # (chunk, k)
        gt = torch.arange(start, end, device=sims.device).unsqueeze(-1)
        n_i2t_top1 += int((topk[:, :1] == gt).sum().item())
        n_i2t_top5 += int((topk == gt).any(dim=-1).sum().item())
    # Text→image: row-wise argmax of the transposed matrix == column-wise
    # argmax of the original matrix. Chunk the txt rows the same way.
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = txt_n[start:end] @ img_n.T
        top1 = sims.argmax(dim=-1)
        gt = torch.arange(start, end, device=sims.device)
        n_t2i_top1 += int((top1 == gt).sum().item())

    denom = max(1, n)
    metrics = {
        "val/loss": val_loss,
        "val/i2t_top1": n_i2t_top1 / denom,
        "val/i2t_top5": n_i2t_top5 / denom,
        "val/t2i_top1": n_t2i_top1 / denom,
        "val/n": float(n),
    }
    if return_features:
        img_local = torch.cat(local_img, dim=0) if local_img else None
        return metrics, img_local, labels
    return metrics


