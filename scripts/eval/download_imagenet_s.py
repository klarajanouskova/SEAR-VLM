"""Install the ImageNet-S919 VALIDATION annotations (masks + split lists).

Downloads the official LUSSeg annotation bundle (61 MB) and extracts ONLY the
``validation-segmentation/`` tree (12,419 mask PNGs) plus the three split-list
meta files into ``<path.data>/ImageNet-S``::

    ImageNet-S/
      ImageNetS919/validation-segmentation/<wnid>/<stem>.png
      meta/ImageNetS_categories_im919.txt
      meta/ImageNetS_im919_mapping_validation.txt
      meta/ImageNetS_im919_validation.txt

Images are NOT downloaded: every mask pairs with an existing ImageNet val
JPEG (``<path.data>/ImageNet/imagenet_pytorch/val``) through the mapping file
— see ``evaluation/dense/imagenet_s/samples.py``. The bundle also contains
``train-semi-segmentation/`` (9,190 training masks, ~34 MB compressed) which
is deliberately NOT extracted (eval-split-only policy).

Run::

    python scripts/eval/download_imagenet_s.py
"""

from __future__ import annotations

import logging
import sys
import urllib.request
import zipfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
from omegaconf import DictConfig

from util.path_config import setup

logger = logging.getLogger(__name__)

_META_FILES = (
    "categories/ImageNetS_categories_im919.txt",
    "mapping/ImageNetS_im919_mapping_validation.txt",
    "names/ImageNetS_im919_validation.txt",
)
_VAL_PREFIX = "ImageNetS919/validation-segmentation/"


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="eval/imagenet_s_download")
def main(cfg: DictConfig) -> None:
    setup(cfg, _PROJECT_ROOT)
    dest = Path(cfg.path.data) / str(cfg.dest_subdir)
    seg_dir = dest / "ImageNetS919" / "validation-segmentation"
    meta_dir = dest / "meta"
    force = bool(cfg.force)

    if seg_dir.is_dir() and not force:
        n = sum(1 for _ in seg_dir.rglob("*.png"))
        logger.info("Already installed: %s (%d masks). Use force=true to redo.", seg_dir, n)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = dest / "ImageNetS919_annotations.zip"
        logger.info("Downloading %s → %s …", cfg.annotation_zip_url, zip_path)
        urllib.request.urlretrieve(str(cfg.annotation_zip_url), zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.namelist() if m.startswith(_VAL_PREFIX)]
            if not members:
                raise ValueError(f"{zip_path}: no {_VAL_PREFIX!r} members — layout changed?")
            logger.info("Extracting %d validation members (train-semi masks skipped) …",
                        len(members))
            zf.extractall(dest, members=members)
        zip_path.unlink()  # the bundle also holds training masks — don't keep it

    meta_dir.mkdir(parents=True, exist_ok=True)
    for rel in _META_FILES:
        out = meta_dir / Path(rel).name
        if out.is_file() and not force:
            continue
        url = f"{cfg.meta_base_url}/{rel}"
        logger.info("Fetching %s …", url)
        urllib.request.urlretrieve(url, out)

    n = sum(1 for _ in seg_dir.rglob("*.png"))
    if n != 12419:
        raise RuntimeError(f"Expected 12419 validation masks under {seg_dir}, found {n}.")
    logger.info("ImageNet-S validation annotations OK: %d masks + %d meta files at %s",
                n, len(_META_FILES), dest)


if __name__ == "__main__":
    main()
