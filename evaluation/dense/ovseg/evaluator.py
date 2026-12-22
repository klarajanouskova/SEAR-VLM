"""Reusable full-split evaluator for threshold-free joint COCO OVSeg."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from datasets.factory import get_dataset
from datasets.transforms import build_region_transform
from evaluation.dense.encoders import (
    build_base_encoder,
    build_finetuned_encoder,
    load_finetune_cfg,
)
from evaluation.dense.geometry import indices_to_bags
from evaluation.dense.ovseg.ground_truth import (
    CocoJointGroundTruth,
    joint_ground_truth_to_benchmark,
)
from evaluation.dense.ovseg.joint import (
    encode_prompt_ensemble,
    joint_class_scores,
    joint_to_benchmark,
    quality_weighted_max_fusion,
)
from evaluation.dense.ovseg.miou import ConfusionAccumulator
from evaluation.dense.ovseg.pooling import proposal_patch_bags
from evaluation.dense.ovseg.proposals import (
    SamAmgConfig,
    SamProposalStore,
    coco_proposal_key,
    filter_proposals,
)
from evaluation.dense.ovseg.vocab import load_vocab
from finetune.release import resolve_checkpoint

logger = logging.getLogger(__name__)

BENCHMARKS = ("cocostuff", "coco_object")


def validate_config(cfg: DictConfig) -> None:
    """Validate every required setting before loading SAM or SigLIP."""
    required = (
        "models.device",
        "encoders.base",
        "encoders.finetuned",
        "sam",
        "proposal_filter.min_mask_region_area",
        "proposal_filter.max_proposals",
        "mask_threshold",
        "quality_weight",
        "prompt_templates",
        "proposal_cache_dir",
        "ground_truth_cache_dir",
        "output_dir",
        "run_name",
        "limit",
        "seed",
        "progress_every",
        "shard.index",
        "shard.count",
    )
    missing = [key for key in required if OmegaConf.select(cfg, key) is None]
    if missing:
        raise ValueError(f"Joint OVSeg config is missing required keys: {missing}")
    if str(cfg.data.dataset) != "CocoSemantic":
        raise ValueError("Joint OVSeg requires data.dataset=CocoSemantic")
    if int(cfg.limit) == 0 or int(cfg.limit) < -1:
        raise ValueError("limit must be -1 or a positive integer")
    if int(cfg.progress_every) <= 0:
        raise ValueError("progress_every must be positive")
    shard_index, shard_count = int(cfg.shard.index), int(cfg.shard.count)
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError(
            f"shard.index must be in [0, shard.count); got {shard_index}/{shard_count}"
        )
    templates = tuple(str(template) for template in cfg.prompt_templates)
    if not templates or any(template.count("{}") != 1 for template in templates):
        raise ValueError("Every prompt template must contain exactly one '{}'")
    if not list(cfg.encoders.base) and not list(cfg.encoders.finetuned):
        raise ValueError("At least one base or finetuned encoder must be configured")
    SamAmgConfig(**OmegaConf.to_container(cfg.sam, resolve=True)).validate()


def selected_indices(length: int, limit: int, seed: int) -> list[int]:
    """Deterministically select an optional subset without changing full order."""
    if limit == -1 or limit >= length:
        return list(range(length))
    generator = np.random.default_rng(seed)
    return sorted(generator.choice(length, size=limit, replace=False).tolist())


def shard_indices(indices: list[int], shard_index: int, shard_count: int) -> list[int]:
    """Assign deterministic disjoint strided shards."""
    return indices[shard_index::shard_count]


def build_encoders(cfg: DictConfig, project_root: Path, device: torch.device) -> list:
    """Build configured base and finetuned columns; checkpoint failures are fatal."""
    encoders = []
    labels: set[str] = set()
    for entry in cfg.encoders.base:
        label = str(entry.label)
        if label in labels:
            raise ValueError(f"Duplicate encoder label: {label}")
        labels.add(label)
        logger.info("Building base encoder %s (%s)", label, entry.backbone)
        encoders.append(
            build_base_encoder(
                cfg, device, backbone=str(entry.backbone), label=label
            )
        )
    for entry in cfg.encoders.finetuned:
        label = str(entry.label)
        if label in labels:
            raise ValueError(f"Duplicate encoder label: {label}")
        labels.add(label)
        checkpoint = resolve_checkpoint(entry.ckpt_dir, str(entry.ckpt_subdir))
        overrides = [f"models.device={cfg.models.device}"] + [
            str(value) for value in entry.overrides
        ]
        logger.info("Building finetuned encoder %s from %s", label, checkpoint)
        finetune_cfg = load_finetune_cfg(
            project_root / "conf",
            str(entry.config_name),
            cfg.path,
            overrides=overrides,
        )
        encoders.append(
            build_finetuned_encoder(finetune_cfg, checkpoint, device, label=label)
        )
    return encoders


def proposal_store(cfg: DictConfig, device: torch.device) -> SamProposalStore:
    """Construct the proposal store from the fully explicit config."""
    sam_config = SamAmgConfig(**OmegaConf.to_container(cfg.sam, resolve=True))
    return SamProposalStore(sam_config, device, Path(str(cfg.proposal_cache_dir)))


def verify_proposal_cache(dataset, indices: list[int], store: SamProposalStore) -> None:
    """Fail before model loading when any selected image lacks cached proposals."""
    missing = []
    for index in indices:
        _label, meta = dataset.text_meta(index)
        image_id = str(meta["image_id"])
        if not store.is_cached(coco_proposal_key(image_id)):
            missing.append(image_id)
            if len(missing) == 10:
                break
    if missing:
        raise FileNotFoundError(
            "SAM proposal cache is incomplete. First missing image IDs: "
            f"{missing}. Run scripts/eval/precompute_ovseg_sam.py with the same config."
        )


def _predict_joint(
    encoder,
    image,
    proposals,
    query_features: torch.Tensor,
    joint_vocab,
    transform,
    *,
    mask_threshold: float,
    quality_weight: float,
) -> np.ndarray:
    pixel_values = transform(image).unsqueeze(0).to(encoder.device)
    tokens = encoder.patch_tokens(pixel_values)
    bags, kept = proposal_patch_bags(proposals, encoder.grid_size, mask_threshold)
    height, width = proposals[0].mask.shape if proposals else (image.height, image.width)
    if not bags:
        return np.full((height, width), -1, dtype=np.int32)
    padded, attention_mask, image_index = indices_to_bags(
        bags, [0] * len(bags), encoder.device
    )
    region_features = F.normalize(
        encoder.region_pool(tokens, padded, attention_mask, image_index).float(), dim=-1
    )
    scores = joint_class_scores(region_features, query_features, joint_vocab)
    quality = np.sqrt(
        np.asarray(
            [
                max(0.0, proposal.pred_iou) * max(0.0, proposal.stability)
                for proposal in kept
            ],
            dtype=np.float32,
        )
    )
    return quality_weighted_max_fusion(
        scores,
        [proposal.mask for proposal in kept],
        quality,
        (height, width),
        quality_weight=quality_weight,
    ).joint_map


def _serializable_metrics(accumulator: ConfusionAccumulator, class_names) -> dict:
    metrics = accumulator.compute()
    per_class = accumulator.per_class_iou()
    metrics["per_class_iou"] = {
        str(name): None if np.isnan(value) else float(value)
        for name, value in zip(class_names, per_class)
    }
    return metrics


def evaluate(cfg: DictConfig, project_root: Path) -> tuple[dict, Path]:
    """Run all configured encoders on one shared full COCO validation pass."""
    validate_config(cfg)
    dataset = get_dataset(cfg)
    indices = selected_indices(len(dataset), int(cfg.limit), int(cfg.seed))
    device = torch.device(str(cfg.models.device))
    store = proposal_store(cfg, device)
    verify_proposal_cache(dataset, indices, store)

    _label, first_meta = dataset.text_meta(indices[0])
    ground_truth = CocoJointGroundTruth(
        Path(str(first_meta["instances_path"])),
        Path(str(cfg.ground_truth_cache_dir)),
    )
    encoders = build_encoders(cfg, project_root, device)
    joint_vocab = load_vocab("cocostuff")
    templates = tuple(str(template) for template in cfg.prompt_templates)
    query_features = {
        encoder.name: encode_prompt_ensemble(encoder, joint_vocab, templates)
        for encoder in encoders
    }
    transforms = {
        encoder.name: build_region_transform(
            encoder.vlm.processor, image_size=encoder.image_size, letterbox=False
        )
        for encoder in encoders
    }
    accumulators = {
        (encoder.name, benchmark): ConfusionAccumulator(
            load_vocab(benchmark).num_classes
        )
        for encoder in encoders
        for benchmark in BENCHMARKS
    }
    proposal_counts = []
    proposal_coverages = []
    started = time.monotonic()
    for position, index in enumerate(indices, start=1):
        image, _unused_label, meta = dataset[index]
        image_id = str(meta["image_id"])
        raw_proposals = store.proposals(
            coco_proposal_key(image_id), None, generate_if_missing=False
        )
        proposals = filter_proposals(
            raw_proposals,
            min_mask_region_area=int(cfg.proposal_filter.min_mask_region_area),
            max_proposals=int(cfg.proposal_filter.max_proposals),
        )
        proposal_counts.append(len(proposals))
        if proposals:
            proposal_coverages.append(
                float(np.logical_or.reduce([proposal.mask for proposal in proposals]).mean())
            )
        else:
            proposal_coverages.append(0.0)
        joint_gt = ground_truth.decode_joint(image_id, Path(str(meta["stuff_map_path"])))
        for encoder in encoders:
            prediction = _predict_joint(
                encoder,
                image,
                proposals,
                query_features[encoder.name],
                joint_vocab,
                transforms[encoder.name],
                mask_threshold=float(cfg.mask_threshold),
                quality_weight=float(cfg.quality_weight),
            )
            if prediction.shape != joint_gt.shape:
                raise ValueError(
                    f"Prediction/GT shape mismatch for {image_id}: "
                    f"{prediction.shape} vs {joint_gt.shape}"
                )
            for benchmark in BENCHMARKS:
                accumulators[(encoder.name, benchmark)].update(
                    joint_to_benchmark(prediction, benchmark),
                    joint_ground_truth_to_benchmark(joint_gt, benchmark),
                )
        if position % int(cfg.progress_every) == 0 or position == len(indices):
            logger.info("Evaluated %d/%d images", position, len(indices))

    metrics = {}
    for encoder in encoders:
        metrics[encoder.name] = {}
        for benchmark in BENCHMARKS:
            names = list(load_vocab(benchmark).class_names)
            if benchmark == "coco_object":
                names[0] = "background"
            metrics[encoder.name][benchmark] = _serializable_metrics(
                accumulators[(encoder.name, benchmark)], names
            )
    result = {
        "run_name": str(cfg.run_name),
        "images": len(indices),
        "dataset_size": len(dataset),
        "proposal_cache_key": store.config.cache_key(),
        "mean_retained_proposals": float(np.mean(proposal_counts)),
        "mean_proposal_coverage": float(np.mean(proposal_coverages)),
        "elapsed_seconds": float(time.monotonic() - started),
        "metrics": metrics,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    output_dir = Path(str(cfg.output_dir)) / str(cfg.run_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "metrics.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, output_path
