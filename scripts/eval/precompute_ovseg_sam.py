"""Precompute class-agnostic SAM2 proposals for the COCO semantic split."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
import torch
from omegaconf import DictConfig

from datasets.factory import get_dataset
from evaluation.dense.ovseg.evaluator import (
    proposal_store,
    selected_indices,
    shard_indices,
    validate_config,
)
from evaluation.dense.ovseg.proposals import coco_proposal_key
from util.path_config import setup

logger = logging.getLogger(__name__)


@hydra.main(
    version_base=None,
    config_path=str(_PROJECT_ROOT / "conf"),
    config_name="eval/ovseg_joint",
)
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)
    validate_config(cfg)
    dataset = get_dataset(cfg)
    all_indices = selected_indices(len(dataset), int(cfg.limit), int(cfg.seed))
    indices = shard_indices(all_indices, int(cfg.shard.index), int(cfg.shard.count))
    store = proposal_store(cfg, torch.device(str(cfg.models.device)))

    generated = 0
    reused = 0
    proposal_counts = []
    for position, index in enumerate(indices, start=1):
        _label, text_meta = dataset.text_meta(index)
        image_id = str(text_meta["image_id"])
        proposal_key = coco_proposal_key(image_id)
        if store.is_cached(proposal_key):
            reused += 1
            proposals = store.proposals(proposal_key, None, generate_if_missing=False)
        else:
            image, _unused_label, meta = dataset[index]
            if str(meta["image_id"]) != image_id:
                raise RuntimeError(f"Dataset metadata changed for index {index}")
            proposals = store.proposals(proposal_key, image, generate_if_missing=True)
            generated += 1
        proposal_counts.append(len(proposals))
        if position % int(cfg.progress_every) == 0 or position == len(indices):
            logger.info(
                "Shard %d/%d: %d/%d images (generated=%d, reused=%d)",
                int(cfg.shard.index) + 1,
                int(cfg.shard.count),
                position,
                len(indices),
                generated,
                reused,
            )

    summary = {
        "cache_key": store.config.cache_key(),
        "cache_dir": str(store.cache_dir),
        "dataset_size": len(dataset),
        "selected_images": len(all_indices),
        "shard_index": int(cfg.shard.index),
        "shard_count": int(cfg.shard.count),
        "shard_images": len(indices),
        "generated": generated,
        "reused": reused,
        "mean_raw_proposals": (
            float(sum(proposal_counts) / len(proposal_counts)) if proposal_counts else 0.0
        ),
    }
    store.cache_dir.mkdir(parents=True, exist_ok=True)
    summary_path = store.cache_dir / (
        f"precompute_shard_{int(cfg.shard.index):03d}_of_{int(cfg.shard.count):03d}.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
