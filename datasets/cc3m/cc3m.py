"""CC3M (Conceptual Captions 3M) dataset loader.

Images are stored as extracted files in shard subdirectories::

    <root>/train/{shard}/{key}.jpg   # ~542k images, 115 shards
    <root>/val/{shard}/{key}.jpg     # ~10k images, 1 shard

Each image has two sidecar files in the same directory:
    {key}.txt  — plain-text caption
    {key}.json — per-image metadata (uid, caption, url, key, width, height, …)

``root`` should point to the ``images/`` directory so that ``root/train`` and
``root/val`` resolve directly.

Split handling
--------------
``split`` must be ``"train"`` or ``"val"``.  It selects the matching
subdirectory under ``root``.

Annotation key
--------------
API annotations follow the same convention as VisualGenome: the key encodes
the prompt name, shard directory, and image stem::

    <prompt_name>/<shard>/<stem>
    e.g. object_parts/00000/00000000001

This means annotation files should be placed at::

    <api_annotations_root>/<prompt_name>/<shard>/<stem>.json
    e.g. <data_root>/annots/cc3m/train/object_parts/00000/00000000001.json

The default ``prompt_name`` is ``"object_parts"``; the annotation schema
(``api_annotations_schema``) stays ``"objects_parts_structured"`` since the
two prompts share the same JSON structure.

__getitem__ returns
-------------------
``(img, label, meta)`` where:

* ``img``    — PIL Image (RGB), transform applied if supplied
* ``label``  — always ``None``; CC3M has no class taxonomy
* ``meta``   — dict with keys:
    image_path, image_name, class_name (always None),
    caption, uid, key, status
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from datasets.annotations import AnnotationSource
from datasets.base_dataset import BaseDataset

_VALID_SPLITS = ("train", "val")
_log = logging.getLogger(__name__)


class CC3M(BaseDataset):
    """CC3M filesystem loader.

    Args:
        root:            Directory containing the ``train/`` and ``val/``
                         split folders (typically ``<data_root>/cc3m/images``).
        split:           Which split to load: ``"train"`` or ``"val"``.
        transform:       Torchvision-style transform applied to each PIL image.
        prompt_name:     Prompt subdirectory embedded in the annotation key,
                         e.g. ``"object_parts"`` (default).  Must match the
                         directory name used when annotation files were
                         generated.
        api_annotations: Optional annotation source for per-image structured
                         annotations.
        only_annotated:  When True (with ``api_annotations``), drop samples
                         that have no annotation file.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        prompt_name: str = "object_parts",
        api_annotations: AnnotationSource | None = None,
        only_annotated: bool = False,
        refinement=None,
    ):
        if split not in _VALID_SPLITS:
            raise ValueError(
                f"Unknown CC3M split {split!r}. Expected one of {_VALID_SPLITS}."
            )
        self._prompt_name = prompt_name
        super().__init__(
            root=root,
            split=split,
            transform=transform,
            api_annotations=api_annotations,
            only_annotated=only_annotated,
            refinement=refinement,
        )

    # ------------------------------------------------------------------
    # BaseDataset contract
    # ------------------------------------------------------------------

    def _gather_samples(self) -> list[tuple[str, None]]:
        split_dir = Path(self.root) / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"CC3M split directory not found: {split_dir}"
            )
        samples: list[tuple[str, None]] = []
        for shard_dir in sorted(split_dir.iterdir()):
            if not shard_dir.is_dir():
                continue
            for img_path in sorted(shard_dir.glob("*.jpg")):
                samples.append((str(img_path), None))
        return samples

    def _get_metadata(self, img_path: str, img_size, label) -> dict:
        sidecar = self._load_sidecar(img_path)
        meta = super()._get_metadata(img_path, img_size, label)
        meta.update({
            "caption": sidecar.get("caption") or "",
            "uid": sidecar.get("uid"),
            "key": sidecar.get("key"),
            "status": sidecar.get("status"),
        })
        return meta

    def _text_only_extra(self, img_path: str) -> dict:
        """The CC3M caption, read image-free from the ``{key}.json`` sidecar, so
        map-style ``caption.source=sidecar`` concept extraction sees it."""
        return {"caption": self._load_sidecar(img_path).get("caption") or ""}

    def _annotation_key(self, img_path: str) -> str:
        """Key matching the parallel API-annotation tree.

        e.g. ``.../train/00000/00000000001.jpg``
             → ``objects_parts_structured/00000/00000000001``
        """
        p = Path(img_path)
        return f"{self._prompt_name}/{p.parent.name}/{p.stem}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_sidecar(self, img_path: str) -> dict:
        json_path = Path(img_path).with_suffix(".json")
        if not json_path.is_file():
            return {}
        try:
            with open(json_path) as fh:
                return json.load(fh)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed CC3M sidecar JSON at {json_path}: {exc.msg}",
                exc.doc,
                exc.pos,
            ) from exc
