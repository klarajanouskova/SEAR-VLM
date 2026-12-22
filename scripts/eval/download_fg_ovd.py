"""Install the FG-OVD benchmark JSONs (8 tracks, ~46 MB total).

Fetches the eight benchmark annotation files from the FG-OVD repo into
``<path.data>/FG-OVD/benchmarks/``::

    FG-OVD/benchmarks/
      1_attributes.json  2_attributes.json  3_attributes.json  shuffle_negatives.json
      color.json  material.json  pattern.json  transparency.json

Images are NOT downloaded: every benchmark image is a PACO-LVIS = COCO 2017 image
already on disk, resolved through the split-prefixed ``file_name`` (see
``evaluation/dense/fg_ovd/loader.py``). Each JSON is validated after download
(top-level ``images``/``annotations``/``categories`` keys + non-empty
annotation-level ``neg_category_ids``) so a truncated fetch fails loudly rather
than surfacing as an empty benchmark later.

Run::

    python scripts/eval/download_fg_ovd.py
    python scripts/eval/download_fg_ovd.py tracks=[color,material] force=true
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.request
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

from evaluation.dense.fg_ovd.loader import TRACK_FILES

logger = logging.getLogger(__name__)


def _validate_json(path: Path) -> tuple[int, int]:
    """Fail-fast structural check of a downloaded benchmark; returns (imgs, anns)."""
    with open(path) as f:
        data = json.load(f)
    for key in ("images", "annotations", "categories"):
        if key not in data or not data[key]:
            raise ValueError(f"{path.name}: missing/empty top-level `{key}` — truncated download?")
    if not any(a.get("neg_category_ids") for a in data["annotations"]):
        raise ValueError(f"{path.name}: no annotation carries `neg_category_ids` — wrong file?")
    return len(data["images"]), len(data["annotations"])


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/fg_ovd_download")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)
    dest = Path(cfg.path.data) / str(cfg.dest_subdir) / "benchmarks"
    dest.mkdir(parents=True, exist_ok=True)
    force = bool(cfg.force)

    tracks = [str(t) for t in cfg.tracks] if cfg.get("tracks") else list(TRACK_FILES)
    unknown = [t for t in tracks if t not in TRACK_FILES]
    if unknown:
        raise ValueError(f"unknown track(s) {unknown}; known: {sorted(TRACK_FILES)}")

    total_imgs = total_anns = 0
    for track in tracks:
        stem = TRACK_FILES[track]
        out = dest / f"{stem}.json"
        if out.is_file() and not force:
            imgs, anns = _validate_json(out)
        else:
            url = f"{cfg.base_url}/{stem}.json"
            logger.info("Downloading %s (%s) → %s …", track, url, out)
            urllib.request.urlretrieve(url, out)
            imgs, anns = _validate_json(out)
        logger.info("  %-13s %-22s %5d images / %5d objects", track, stem + ".json", imgs, anns)
        total_imgs += imgs
        total_anns += anns

    logger.info("FG-OVD OK: %d tracks, %d images, %d objects at %s",
                len(tracks), total_imgs, total_anns, dest)


if __name__ == "__main__":
    main()
