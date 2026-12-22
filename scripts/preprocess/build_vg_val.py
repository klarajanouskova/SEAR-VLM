"""Build a frozen Visual Genome evaluation shard (run once, then reuse).

Parses the raw VG annotation files (objects, attributes, region descriptions,
and image_data for the folder/size index), filters them into the eval-ready
form, samples the hard negatives, and writes ONE compact JSON that
``evaluation.dense.visual_genome.loader`` reads at every evaluation.

Why a build step: the raw files are ~2.3 GB of JSON and take minutes to parse,
which an in-training validation cannot pay. Freezing also pins the image subset,
the vocabulary and the sampled negatives, so two runs answer identical questions.

Built from **VG_100K only**; the builder refuses any other folder.

Peak memory is ~10-12 GB (the raw JSONs, read and freed one at a time).

The paper uses two disjoint shards. Build the development shard first, because
the test shard excludes its images:

    # development shard: 500 images, seed 0. Checkpoint selection (val/dev/mean)
    # reads it during training.
    python scripts/preprocess/build_vg_val.py

    # test shard: 5,000 images, seed 1, disjoint from the development shard.
    python scripts/preprocess/build_vg_val.py \\
        vg_val.num_images=5000 vg_val.seed=1 \\
        'vg_val.exclude_shard=${path.data}/vg_val/vg_val_VG_100K_500.json'

Config: ``conf/build_vg_val.yaml``. Output: ``<path.data>/vg_val/vg_val_VG_100K_<n>.json``.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from evaluation.dense.visual_genome.build import build_shard
from evaluation.dense.visual_genome.loader import shard_path
from util.path_config import setup

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="build_vg_val")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    setup(cfg, _PROJECT_ROOT)
    logger.info("config:\n%s", OmegaConf.to_yaml(cfg))

    data = Path(cfg.path.data)
    out_dir = Path(cfg.vg_val.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disjointness: when building the test shard, `exclude_shard` names the
    # development shard, whose images are dropped from the eligible pool before
    # sampling. `exclude_shard: null` (the development shard) means no exclusion.
    exclude_ids: set[int] = set()
    exclude_shard = cfg.vg_val.exclude_shard
    if exclude_shard is not None:
        ex_path = Path(str(exclude_shard))
        ex = json.loads(ex_path.read_text())
        exclude_ids = {int(im["image_id"]) for im in ex["images"]}
        logger.info("exclude_shard %s: reserving %d image_ids", ex_path, len(exclude_ids))

    shard = build_shard(
        vg_root=data / "visual_genome",
        attributes_path=data / "vg_attributes" / "attributes.json",
        regions_path=data / "vg_regions" / "region_descriptions.json",
        folder=str(cfg.vg_val.folder),
        num_images=int(cfg.vg_val.num_images),
        vocab_k=int(cfg.vg_val.vocab_k),
        min_area_frac=float(cfg.vg_val.min_area_frac),
        n_negatives=int(cfg.vg_val.n_negatives),
        max_caption_regions=int(cfg.vg_val.max_caption_regions),
        dedup_iou=float(cfg.vg_val.dedup_iou),
        seed=int(cfg.vg_val.seed),
        exclude_image_ids=exclude_ids,
    )

    # Name by the ACTUAL image count, not the request: with num_images=-1 (or a
    # request above the eligible pool) the two differ, and the filename is what
    # configs point at.
    out = shard_path(out_dir, str(cfg.vg_val.folder), shard["meta"]["num_images"])
    out.write_text(json.dumps(shard))
    m = shard["meta"]
    logger.info(
        "wrote %s (%.1f MB)\n"
        "  %d images | %d objects | %d attributed | %d caption regions | vocab %d",
        out, out.stat().st_size / 1e6, m["num_images"], m["n_objects"],
        m["n_attributed_objects"], m["n_caption_regions"], len(shard["vocab"]),
    )


if __name__ == "__main__":
    main()
