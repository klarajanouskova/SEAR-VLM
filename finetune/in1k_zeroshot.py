"""Zero-shot ImageNet classification eval on a TRAIN-split subset.

Real validation signal for the crop fine-tune: encode the 1000 class prompts
with the frozen text tower, classify image embeddings, report top-1/top-5.
Built once and cached. ImageNet *val* (``split='test'``) is intentionally NOT
used here — it is reserved for final testing.
"""
from __future__ import annotations

import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Subset

from datasets.factory import get_dataset
from datasets.imagenet.imagenet_prompts import get_imagenet_classnames
from datasets.transforms import build_eval_transform_for_vlm, build_transform
from datasets.utils import collate_image_label, make_dataloader
from evaluation.scoring import format_prompts, subset_indices
from finetune.evaluator import gathered_accuracy
from finetune.heads import PromptContrastiveHead


def _build_in1k_eval(adapter, cfg: DictConfig, accelerator: Accelerator, cache: dict) -> None:
    in1k = cfg.eval.in1k
    sub_cfg = OmegaConf.create({"data": in1k.data, "path": cfg.path})
    if getattr(adapter.vlm, "processor", None) is not None:
        eval_tf = build_transform(adapter.vlm.processor, train=False)
    else:
        eval_tf = build_eval_transform_for_vlm(adapter.vlm, image_size=adapter.image_size)
    full = get_dataset(sub_cfg, split=str(in1k.get("split", "train")), transform=eval_tf)

    idx = subset_indices(
        len(full), int(in1k.get("num_images", 10000)), int(cfg.get("seed", 0))
    )
    loader = make_dataloader(
        Subset(full, idx),
        batch_size=int(in1k.get("eval_batch_size", 256)),
        shuffle=False,
        num_workers=int(cfg.data.get("num_workers", 4)),
        drop_last=False,
        collate_fn=collate_image_label,
    )
    # Lazy prepare is safe: the process group is already initialized by the
    # Trainer before evaluate() runs, and Accelerate's DataLoaderShard calls
    # sampler.set_epoch() automatically at iteration start.
    loader = accelerator.prepare(loader)

    template = str(in1k.get("prompt_template", "This is a photo of {c}."))
    classnames = get_imagenet_classnames(str(in1k.get("classnames", "openai")))
    prompts = format_prompts(classnames, template)
    # text_features inherit the model dtype (bf16 when preloaded bf16); the
    # img @ txt matmul runs under accelerator.autocast() in evaluate_in1k_zeroshot.
    text_features = adapter.encode_class_prompts(prompts)
    scale, bias = adapter.vlm.logit_calibration()
    head = PromptContrastiveHead(text_features, scale, bias).to(accelerator.device)

    cache["loader"] = loader
    cache["head"] = head


@torch.no_grad()
def evaluate_in1k_zeroshot(
    adapter, cfg: DictConfig, accelerator: Accelerator, *, cache: dict
) -> dict[str, float]:
    """Zero-shot ImageNet top-1/top-5 on the configured TRAIN-split subset.

    ``cache`` is a mutable dict owned by the caller (the task) so the loader and
    prompt classifier are built once and reused across epochs.
    """
    if "loader" not in cache:
        _build_in1k_eval(adapter, cfg, accelerator, cache)
    with accelerator.autocast():
        res = gathered_accuracy(adapter, cache["head"], cache["loader"], accelerator)
    return {
        "val/in1k_top1": res.top1,
        "val/in1k_top5": res.top5,
        "val/in1k_n": float(res.n),
    }
