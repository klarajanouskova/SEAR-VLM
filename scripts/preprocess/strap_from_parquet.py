"""Convert the released STRAP Parquet files into the layout the training configs read.

The release (https://huggingface.co/datasets/vrg-prague/STRAP) has one row per image.
Its ``annotation_json`` column is the verbatim model output, which is what the parser in
``datasets/api_schema/objects_parts_structured`` reads. This script writes each one to
``<annotations_root>/object_parts/<shard>/<stem>.json`` and lists the keys in a frozen
index (sorted, one per line, the format of ``subsample_key_index.py``).

How a row finds its image:

``cc3m``
    ``cc3m_wds_key`` is the image's stem in the cc3m-wds shards and the shard is its
    first five digits. Images are not needed yet: extract them afterwards with
    ``extract_wds_annotated.py``, which reads the index written here.
``datacomp``
    ``uid`` is ``md5(caption + url)``. The image tree must exist first, with a
    ``<shard>/<stem>.json`` sidecar holding ``caption`` and ``url`` next to each image,
    as img2dataset and the Recap-DataComp shards provide. Any numbering of the images
    works. Rows whose image is not in the tree are left out of the index.

The index is compared with the one used in the paper. A rerun resumes: annotation files
that already exist are kept unless ``strap.overwrite=true``.

Run (from project root):
    python scripts/preprocess/strap_from_parquet.py strap.config=cc3m
    python scripts/preprocess/strap_from_parquet.py strap.config=datacomp
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import hydra
import pyarrow.parquet as pq
from omegaconf import DictConfig

from util.path_config import setup

_log = logging.getLogger(__name__)

#: Prompt name in the annotation keys (``data.prompt_name`` of the STRAP configs).
PROMPT_NAME = "object_parts"

#: The join column of each release config.
JOIN_COLUMN = {"cc3m": "cc3m_wds_key", "datacomp": "uid"}

#: SHA-256 of the two key indexes behind the paper (strap/README.md).
PAPER_INDEX_SHA256 = {
    "cc3m": "cca849372f04ba7bb1b8ad54332bc084f51c4521bb8e2eed3bc5815804ac9eb2",
    "datacomp": "f3505091f840830f3dab8e78850522f4546434e22d3d1d14a8fa168b4b54e421",
}


def index_images_by_uid(images_root: Path, workers: int) -> dict[str, deque[str]]:
    """Map ``md5(caption + url)`` to the annotation keys of the images that have it."""

    def read_shard(shard: Path) -> list[tuple[str, str]]:
        found = []
        for sidecar in sorted(shard.glob("*.json")):
            meta = json.loads(sidecar.read_text())
            caption, url = meta.get("caption"), meta.get("url")
            if caption is None or url is None:
                raise ValueError(f"{sidecar} has no caption or url, so it has no STRAP uid.")
            uid = hashlib.md5((caption + url).encode("utf-8")).hexdigest()
            found.append((uid, f"{PROMPT_NAME}/{shard.name}/{sidecar.stem}"))
        return found

    if not images_root.is_dir():
        raise FileNotFoundError(
            f"strap.images_root not found: {images_root}. Download the DataComp images "
            "first (strap/README.md)."
        )
    by_uid: dict[str, deque[str]] = {}
    shards = sorted(p for p in images_root.iterdir() if p.is_dir())
    with ThreadPoolExecutor(workers) as pool:
        for found in pool.map(read_shard, shards):
            for uid, key in found:
                by_uid.setdefault(uid, deque()).append(key)
    if not by_uid:
        raise FileNotFoundError(f"No <shard>/<stem>.json sidecars under {images_root}")
    return by_uid


def _write_annotation(path: Path, text: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    if not isinstance(json.loads(text), dict):
        raise ValueError(f"The annotation for {path} is not a JSON object.")
    # Rename into place, so an interrupted run leaves no truncated file behind.
    tmp = path.with_name(f"_{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def convert(
    config: str,
    parquet_dir: str | Path,
    annotations_root: str | Path,
    key_index: str | Path,
    images_root: str | Path | None = None,
    *,
    workers: int = 16,
    overwrite: bool = False,
) -> list[str]:
    """Write the annotation store and key index; return the sorted keys."""
    if config not in JOIN_COLUMN:
        raise ValueError(f"strap.config must be one of {sorted(JOIN_COLUMN)}, got {config!r}.")
    root, key_index = Path(annotations_root), Path(key_index)
    files = sorted(Path(parquet_dir).glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No train-*.parquet under {parquet_dir}")
    expected = {f.stem.rpartition("-of-")[2] for f in files}
    if expected != {f"{len(files):05d}"}:
        raise ValueError(f"{parquet_dir} is incomplete: {len(files)} file(s), named *-of-{expected}.")

    by_uid = index_images_by_uid(Path(images_root), workers) if config == "datacomp" else None

    keys: set[str] = set()
    made: set[Path] = set()
    unmatched = 0
    with ThreadPoolExecutor(workers) as pool:
        for file in files:
            columns = [JOIN_COLUMN[config], "annotation_json"]
            for batch in pq.ParquetFile(file).iter_batches(batch_size=2048, columns=columns):
                todo: list[tuple[Path, str]] = []
                for join, text in zip(*(batch.column(c).to_pylist() for c in columns)):
                    if by_uid is None:
                        key = f"{PROMPT_NAME}/{join[:5]}/{join}"
                    elif by_uid.get(join):
                        key = by_uid[join].popleft()
                    else:
                        unmatched += 1
                        continue
                    if key in keys:
                        raise ValueError(f"{file} repeats the image key {key}.")
                    keys.add(key)
                    path = root / f"{key}.json"
                    if path.parent not in made:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        made.add(path.parent)
                    todo.append((path, text))
                list(pool.map(lambda item: _write_annotation(*item, overwrite), todo))
            _log.info("%s done: %d annotations so far", file.name, len(keys))
    if not keys:
        raise ValueError(
            f"None of the {unmatched} STRAP rows match an image under {images_root}. "
            "The sidecars must hold the original DataComp caption and url."
        )

    ordered = sorted(keys)
    body = "\n".join(ordered) + "\n"
    if key_index.exists() and key_index.read_text() != body and not overwrite:
        raise FileExistsError(
            f"{key_index} exists and lists other keys. Pass strap.overwrite=true to replace "
            "it, or another strap.key_index."
        )
    key_index.parent.mkdir(parents=True, exist_ok=True)
    tmp = key_index.with_suffix(key_index.suffix + ".tmp")
    tmp.write_text(body)
    tmp.replace(key_index)

    _log.info("Wrote %d annotations under %s and the index %s", len(ordered), root, key_index)
    if unmatched:
        _log.warning("%d STRAP rows have no image under %s and were left out.",
                     unmatched, images_root)
    digest = hashlib.sha256(body.encode()).hexdigest()
    if digest == PAPER_INDEX_SHA256[config]:
        _log.info("The index is identical to the one used in the paper (sha256 %s).", digest)
    else:
        _log.warning(
            "The index differs from the one used in the paper (sha256 %s, paper %s). Training "
            "works, but on another set of images%s.", digest, PAPER_INDEX_SHA256[config],
            "" if config == "cc3m" else " or with other image numbers",
        )
    return ordered


@hydra.main(version_base=None, config_path=str(_PROJECT_ROOT / "conf"),
            config_name="strap_from_parquet")
def main(cfg: DictConfig) -> None:
    setup(cfg)
    s = cfg.strap
    convert(s.config, s.parquet_dir, s.annotations_root, s.key_index, s.images_root,
            workers=int(s.workers), overwrite=bool(s.overwrite))


if __name__ == "__main__":
    main()
